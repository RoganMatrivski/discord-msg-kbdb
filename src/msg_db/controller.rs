use eyre::Context;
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
    vector     BLOB    NOT NULL,
    FOREIGN KEY(message_id) REFERENCES messages(id) ON DELETE CASCADE
);
";

// ── MsgDb ─────────────────────────────────────────────────────────────────────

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

        let db = if let (Ok(url), Ok(token)) = (
            std::env::var("TURSO_DATABASE_URL"),
            std::env::var("TURSO_AUTH_TOKEN"),
        ) {
            turso::sync::Builder::new_remote(db_path.to_string_lossy().as_ref())
                .with_remote_url(url)
                .with_auth_token(token)
        } else {
            turso::sync::Builder::new_remote(db_path.to_string_lossy().as_ref())
        }
        .build()
        .await
        .wrap_err("Failed to open turso database")?;

        db.pull().await?;

        let conn = db
            .connect()
            .await
            .wrap_err("Failed to connect to database")?;

        // Apply schema — all statements are CREATE IF NOT EXISTS, so this is safe
        // to run on every startup.
        conn.execute_batch(SCHEMA)
            .await
            .wrap_err("Failed to apply schema")?;

        Ok(Self { conn, _db: db })
    }

    // ── Public API ────────────────────────────────────────────────────────────

    pub async fn add_nopush(&self, msg: ::discord::Message) -> eyre::Result<()> {
        tracing::trace!(msg_id = msg.id.0, "Saving message");
        super::msg_fns::save(&self.conn, msg).await?;
        tracing::trace!("Done!");
        Ok(())
    }

    pub async fn add(&self, msg: ::discord::Message) -> eyre::Result<()> {
        // tracing::trace!("Pulling for changes");
        // self._db.pull().await?;
        tracing::trace!(msg_id = msg.id.0, "Saving message");
        super::msg_fns::save(&self.conn, msg).await?;
        tracing::trace!("Pushing changes");
        self._db.push().await?;
        tracing::trace!("Done!");
        Ok(())
    }

    pub async fn get(&self, msg_id: u64) -> eyre::Result<Option<::discord::Message>> {
        self._db.pull().await?;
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

    pub fn channel<'db>(&'db self, channel_id: u64) -> ChannelMsgDb<'db> {
        ChannelMsgDb {
            conn: &self.conn,
            channel_id,
        }
    }

    pub async fn push(&self) -> eyre::Result<()> {
        self._db.push().await.wrap_err("Failed to push sync")
    }

    pub fn vectors<'db>(&'db self) -> VectorStore<'db> {
        VectorStore::new(&self.conn)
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
