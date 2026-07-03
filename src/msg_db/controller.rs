use eyre::Context;
use itertools::Itertools;
use turso::Connection;

use crate::msg_db::VectorStore;

pub struct MsgDb {
    pub(crate) conn: Connection,
    // Keep the Database alive; dropping it closes the file.
    _db: turso::sync::Database,
}

// ── Schema ────────────────────────────────────────────────────────────────────

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS guilds (
    id          INTEGER PRIMARY KEY NOT NULL,
    name        TEXT    NOT NULL,
    icon        TEXT,
    owner_id    INTEGER,
    description TEXT
);

CREATE TABLE IF NOT EXISTS channels (
    id                  INTEGER PRIMARY KEY NOT NULL,
    channel_type        INTEGER NOT NULL,
    name                TEXT,
    topic               TEXT,
    last_message_id     INTEGER,
    position            INTEGER,
    parent_id           INTEGER,
    nsfw                INTEGER,
    rate_limit_per_user INTEGER,
    guild_id            INTEGER REFERENCES guilds(id)
);
CREATE INDEX IF NOT EXISTS channels_guild_id ON channels(guild_id);

CREATE TABLE IF NOT EXISTS users (
    id             INTEGER PRIMARY KEY NOT NULL,
    username       TEXT    NOT NULL,
    discriminator  TEXT,
    global_name    TEXT,
    avatar         TEXT,
    bot            INTEGER NOT NULL DEFAULT 0,
    system         INTEGER NOT NULL DEFAULT 0,
    public_flags   INTEGER
);

CREATE TABLE IF NOT EXISTS messages (
    id                    INTEGER PRIMARY KEY NOT NULL,
    channel_id            INTEGER NOT NULL,
    guild_id              INTEGER,
    author_id             INTEGER NOT NULL REFERENCES users(id),
    content               TEXT    NOT NULL,
    timestamp_ms          INTEGER NOT NULL,
    edited_timestamp_ms   INTEGER,
    tts                   INTEGER NOT NULL DEFAULT 0,
    mention_everyone      INTEGER NOT NULL DEFAULT 0,
    pinned                INTEGER NOT NULL DEFAULT 0,
    webhook_id            INTEGER,
    kind                  INTEGER NOT NULL DEFAULT 0,
    kind_raw              INTEGER,
    application_id        INTEGER,
    flags                 INTEGER,
    referenced_message_id INTEGER,
    mention_role_ids      TEXT    NOT NULL DEFAULT '[]',
    embeds_json           TEXT,
    components_json       TEXT,
    poll_json             TEXT,
    nonce_json            TEXT
);
CREATE INDEX IF NOT EXISTS messages_channel_id ON messages(channel_id);
CREATE INDEX IF NOT EXISTS messages_author_id  ON messages(author_id);

CREATE TABLE IF NOT EXISTS attachments (
    id            INTEGER PRIMARY KEY NOT NULL,
    message_id    INTEGER NOT NULL REFERENCES messages(id),
    filename      TEXT    NOT NULL,
    description   TEXT,
    content_type  TEXT,
    size          INTEGER NOT NULL,
    url           TEXT    NOT NULL,
    proxy_url     TEXT    NOT NULL,
    height        INTEGER,
    width         INTEGER,
    ephemeral     INTEGER,
    duration_secs REAL,
    waveform      TEXT,
    flags         INTEGER
);
CREATE INDEX IF NOT EXISTS attachments_message_id ON attachments(message_id);

CREATE TABLE IF NOT EXISTS reactions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id     INTEGER NOT NULL REFERENCES messages(id),
    count          INTEGER NOT NULL,
    me             INTEGER NOT NULL DEFAULT 0,
    emoji_id       INTEGER,
    emoji_name     TEXT,
    emoji_animated INTEGER
);
CREATE INDEX IF NOT EXISTS reactions_message_id ON reactions(message_id);

CREATE TABLE IF NOT EXISTS message_mentions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL REFERENCES messages(id),
    user_id    INTEGER NOT NULL REFERENCES users(id)
);
CREATE INDEX IF NOT EXISTS mentions_message_id ON message_mentions(message_id);
CREATE INDEX IF NOT EXISTS mentions_user_id    ON message_mentions(user_id);

CREATE TABLE IF NOT EXISTS sticker_items (
    id          INTEGER PRIMARY KEY NOT NULL,
    message_id  INTEGER NOT NULL REFERENCES messages(id),
    name        TEXT    NOT NULL,
    format_type INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS sticker_items_message_id ON sticker_items(message_id);

CREATE TABLE IF NOT EXISTS message_embeddings (
    message_id INTEGER PRIMARY KEY NOT NULL,
    model_name TEXT    NOT NULL,
    vector     BLOB    NOT NULL,
    FOREIGN KEY(message_id) REFERENCES messages(id) ON DELETE CASCADE
);
";

// ── MsgDb ─────────────────────────────────────────────────────────────────────

pub fn get_turso_auths() -> Option<(String, String)> {
    if let (Ok(url), Ok(token)) = (
        std::env::var("TURSO_DATABASE_URL"),
        std::env::var("TURSO_AUTH_TOKEN"),
    ) {
        Some((url, token))
    } else {
        None
    }
}

#[allow(dead_code)]
impl MsgDb {
    /// Open (or create) the local SQLite database.
    ///
    /// Cloud sync is handled externally via `turso_sync_sdk_kit` — call
    /// `turso_pull` before `new()` and `turso_push` after `close()` if you
    /// want Turso Cloud replication.  The `turso` crate itself is local-only.
    pub async fn new() -> eyre::Result<Self> {
        let db_path = crate::APP_DIRECTORIES.data.join("app.db");
        tracing::debug!(?db_path, "Opening turso database");

        let db = if let Some((url, token)) = get_turso_auths() {
            turso::sync::Builder::new_remote(db_path.to_string_lossy().as_ref())
                .with_remote_url(url)
                .with_auth_token(token)
        } else {
            turso::sync::Builder::new_remote(db_path.to_string_lossy().as_ref())
        }
        .build()
        .await
        .wrap_err("Failed to open turso database")?;

        let conn = db
            .connect()
            .await
            .wrap_err("Failed to connect to database")?;

        // Apply schema — all statements are CREATE IF NOT EXISTS, so this is safe
        // to run on every startup.
        conn.execute_batch(SCHEMA)
            .await
            .wrap_err("Failed to apply schema")?;

        db.checkpoint().await?;

        let s = Self { conn, _db: db };
        s.sync_pull().await?;

        Ok(s)
    }

    pub async fn sync_push(&self) -> eyre::Result<()> {
        if get_turso_auths().is_none() {
            tracing::info!("Skipping syncing since Turso creds not specified");
            return Ok(());
        }

        tracing::info!("Syncing to cloud");
        self._db.push().await.wrap_err("Failed to push changes")?;
        self._db
            .checkpoint()
            .await
            .wrap_err("Failed to do checkpoint")
    }

    pub async fn sync_pull(&self) -> eyre::Result<()> {
        if get_turso_auths().is_none() {
            tracing::info!("Skipping syncing since Turso creds not specified");
            return Ok(());
        }

        tracing::info!("Syncing from cloud");
        if !self._db.pull().await.wrap_err("Failed to pull changes")? {
            tracing::info!("No changes were made from sync pull")
        };

        self._db
            .checkpoint()
            .await
            .wrap_err("Failed to do checkpoint")
    }

    // ── Public API ────────────────────────────────────────────────────────────\

    pub async fn add(&self, msg: ::discord::Message) -> eyre::Result<()> {
        tracing::trace!(msg_id = msg.id.0, "Saving message");
        super::msg_fns::save(&self.conn, msg).await?;
        tracing::trace!("Done!");
        Ok(())
    }

    pub async fn get(&self, msg_id: u64) -> eyre::Result<Option<::discord::Message>> {
        super::msg_fns::load_message(&self.conn, msg_id).await
    }

    pub async fn get_next(
        &self,
        channel_id: u64,
        msg_id: u64,
    ) -> eyre::Result<Option<::discord::Message>> {
        self.channel(channel_id).get_next(msg_id).await
    }

    pub async fn get_prev(
        &self,
        channel_id: u64,
        msg_id: u64,
    ) -> eyre::Result<Option<::discord::Message>> {
        self.channel(channel_id).get_prev(msg_id).await
    }

    pub async fn get_oldest(&self, channel_id: u64) -> eyre::Result<Option<::discord::Message>> {
        self.channel(channel_id).get_oldest().await
    }

    pub async fn get_newest(&self, channel_id: u64) -> eyre::Result<Option<::discord::Message>> {
        self.channel(channel_id).get_newest().await
    }

    pub async fn get_msg_chain(
        &self,
        msg: &::discord::Message,
    ) -> eyre::Result<Vec<super::msg_fns::RawMessage>> {
        super::msg_fns::get_msg_chain(&self.conn, msg.id.0 as i64).await
    }

    pub async fn get_context(
        &self,
        channel_id: u64,
        msg: &::discord::Message,
    ) -> eyre::Result<String> {
        tracing::trace!(channel_id, message_id = msg.id.0, "Starting get_context");
        let prev_msg = self.channel(channel_id).get_prev(msg.id.0).await?;
        tracing::trace!(
            channel_id,
            message_id = msg.id.0,
            previous_message_exists = prev_msg.is_some(),
            "Retrieved previous message"
        );
        let chain_msg = self.get_msg_chain(msg).await?;
        tracing::trace!(
            channel_id,
            message_id = msg.id.0,
            chain_length = chain_msg.len(),
            "Retrieved message chain"
        );
        let second_chain_msg = chain_msg.get(1);
        let chain_msg = if let Some(pm) = &prev_msg
            && let Some(sm) = second_chain_msg
            && pm.id.0 == sm.id as u64
        {
            tracing::trace!(
                channel_id,
                message_id = msg.id.0,
                "Using first message in chain"
            );
            &chain_msg[..1]
        } else {
            tracing::trace!(channel_id, message_id = msg.id.0, "Using full chain");
            &chain_msg[..]
        };
        let prev_msgstr = prev_msg.map(|p| format!("[prev] {}", p.get_string()));
        tracing::trace!(
            channel_id,
            message_id = msg.id.0,
            previous_message_content = prev_msgstr.as_ref().map(|s| s.as_str()).unwrap_or("None"),
            "Formatted previous message"
        );
        let chain_msgstr = chain_msg
            .iter()
            .enumerate()
            .map(|(i, x)| {
                tracing::trace!(
                    channel_id,
                    message_id = msg.id.0,
                    chain_index = i,
                    "Processing chain message"
                );
                let tag = if i == 0 {
                    "[current]".to_string()
                } else {
                    format!("[chain-{i}]")
                };
                let content = x.get_string();
                let lines = content
                    .lines()
                    .enumerate()
                    .map(|(line_i, line)| {
                        if line_i == 0 {
                            format!("{tag} {line}")
                        } else {
                            format!("{}{line}", " ".repeat(tag.len() + 1))
                        }
                    })
                    .join("\n");
                tracing::trace!(
                    channel_id,
                    message_id = msg.id.0,
                    chain_index = i,
                    "Formatted chain message"
                );
                lines
            })
            .rev();
        let result = prev_msgstr.into_iter().chain(chain_msgstr).join("\n");
        tracing::trace!(
            channel_id,
            message_id = msg.id.0,
            result_length = result.len(),
            "Finished get_context"
        );
        Ok(result)
    }

    pub async fn get_unembedded(&self, limit: u64) -> eyre::Result<Vec<::discord::Message>> {
        super::msg_fns::get_unembedded(&self.conn, limit).await
    }

    pub fn channel<'db>(&'db self, channel_id: u64) -> ChannelMsgDb<'db> {
        ChannelMsgDb {
            conn: &self.conn,
            channel_id,
        }
    }

    pub fn vectors<'db>(&'db self, model_name: impl ToString) -> VectorStore<'db> {
        VectorStore::new(&self.conn, model_name)
    }
}

pub struct ChannelMsgDb<'a> {
    pub(crate) conn: &'a Connection,
    pub(crate) channel_id: u64,
}

#[allow(dead_code)]
impl<'a> ChannelMsgDb<'a> {
    pub async fn get_oldest(&self) -> eyre::Result<Option<::discord::Message>> {
        let id = query_single_id(
            self.conn,
            "SELECT id FROM messages WHERE channel_id = ?1 ORDER BY id ASC LIMIT 1",
            turso::params![self.channel_id as i64],
        )
        .await?;
        match id {
            Some(id) => super::msg_fns::load_message(self.conn, id).await,
            None => Ok(None),
        }
    }

    pub async fn get_newest(&self) -> eyre::Result<Option<::discord::Message>> {
        let id = query_single_id(
            self.conn,
            "SELECT id FROM messages WHERE channel_id = ?1 ORDER BY id DESC LIMIT 1",
            turso::params![self.channel_id as i64],
        )
        .await?;
        match id {
            Some(id) => super::msg_fns::load_message(self.conn, id).await,
            None => Ok(None),
        }
    }

    pub async fn get_next(&self, msg_id: u64) -> eyre::Result<Option<::discord::Message>> {
        let id = query_single_id(
            self.conn,
            "SELECT id FROM messages WHERE channel_id = ?1 AND id > ?2 ORDER BY id ASC LIMIT 1",
            turso::params![self.channel_id as i64, msg_id as i64],
        )
        .await?;
        match id {
            Some(id) => super::msg_fns::load_message(self.conn, id).await,
            None => Ok(None),
        }
    }

    pub async fn get_prev(&self, msg_id: u64) -> eyre::Result<Option<::discord::Message>> {
        let id = query_single_id(
            self.conn,
            "SELECT id FROM messages WHERE channel_id = ?1 AND id < ?2 ORDER BY id DESC LIMIT 1",
            turso::params![self.channel_id as i64, msg_id as i64],
        )
        .await?;
        match id {
            Some(id) => super::msg_fns::load_message(self.conn, id).await,
            None => Ok(None),
        }
    }

    pub async fn get_messages(&self, limit: usize) -> eyre::Result<Vec<::discord::Message>> {
        super::msg_fns::load_messages_in_channel(self.conn, self.channel_id, limit).await
    }
}

impl MsgDb {
    pub fn close(self) -> eyre::Result<()> {
        // Drop conn first, then db — this flushes the WAL.
        drop(self.conn);
        drop(self._db);
        Ok(())
    }
}

// ── Helper: fetch a single id column ─────────────────────────────────────────

async fn query_single_id(
    conn: &Connection,
    sql: &str,
    params: impl turso::IntoParams,
) -> eyre::Result<Option<u64>> {
    let mut rows = conn.query(sql, params).await?;
    match rows.next().await? {
        Some(row) => Ok(Some(row.get::<i64>(0)? as u64)),
        None => Ok(None),
    }
}
