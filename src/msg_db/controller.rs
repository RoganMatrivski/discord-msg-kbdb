use eyre::Context;
use itertools::Itertools;
use sqlx::{PgPool, Row};

use crate::msg_db::VectorStore;

pub struct MsgDb {
    pub(crate) pool: PgPool,
}

// ── Schema ────────────────────────────────────────────────────────────────────
//
// NOTE: Discord snowflakes, timestamps, flags, sizes, and counts are all
// stored as BIGINT. Postgres `INTEGER` is only 4 bytes and will overflow or
// silently truncate 64-bit snowflake IDs — that was a bug in the old schema.
//
// `reactions.id` / `message_mentions.id` use `GENERATED ALWAYS AS IDENTITY`
// (Postgres' equivalent of SQLite's `AUTOINCREMENT`) instead of the invalid
// `INTEGER PRIMARY KEY AUTOINCREMENT` syntax.

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS guilds (
    id          BIGINT PRIMARY KEY NOT NULL,
    name        TEXT   NOT NULL,
    icon        TEXT,
    owner_id    BIGINT,
    description TEXT
);

CREATE TABLE IF NOT EXISTS channels (
    id                  BIGINT PRIMARY KEY NOT NULL,
    channel_type        INTEGER NOT NULL,
    name                TEXT,
    topic               TEXT,
    last_message_id     BIGINT,
    position            INTEGER,
    parent_id           BIGINT,
    nsfw                BOOLEAN,
    rate_limit_per_user INTEGER,
    guild_id            BIGINT REFERENCES guilds(id)
);
CREATE INDEX IF NOT EXISTS channels_guild_id ON channels(guild_id);

CREATE TABLE IF NOT EXISTS users (
    id             BIGINT PRIMARY KEY NOT NULL,
    username       TEXT    NOT NULL,
    discriminator  TEXT,
    global_name    TEXT,
    avatar         TEXT,
    bot            BOOLEAN NOT NULL DEFAULT FALSE,
    system         BOOLEAN NOT NULL DEFAULT FALSE,
    public_flags   BIGINT
);

CREATE TABLE IF NOT EXISTS messages (
    id                    BIGINT PRIMARY KEY NOT NULL,
    channel_id            BIGINT NOT NULL,
    guild_id              BIGINT,
    author_id             BIGINT NOT NULL REFERENCES users(id),
    content               TEXT    NOT NULL,
    timestamp_ms          BIGINT NOT NULL,
    edited_timestamp_ms   BIGINT,
    tts                   BOOLEAN NOT NULL DEFAULT FALSE,
    mention_everyone      BOOLEAN NOT NULL DEFAULT FALSE,
    pinned                BOOLEAN NOT NULL DEFAULT FALSE,
    webhook_id            BIGINT,
    kind                  BIGINT NOT NULL DEFAULT 0,
    kind_raw              BIGINT,
    application_id        BIGINT,
    flags                 BIGINT,
    referenced_message_id BIGINT,
    mention_role_ids      TEXT    NOT NULL DEFAULT '[]',
    embeds_json           TEXT,
    components_json       TEXT,
    poll_json             TEXT,
    nonce_json            TEXT
);
CREATE INDEX IF NOT EXISTS messages_channel_id ON messages(channel_id);
CREATE INDEX IF NOT EXISTS messages_author_id  ON messages(author_id);

CREATE TABLE IF NOT EXISTS attachments (
    id            BIGINT PRIMARY KEY NOT NULL,
    message_id    BIGINT NOT NULL REFERENCES messages(id),
    filename      TEXT    NOT NULL,
    description   TEXT,
    content_type  TEXT,
    size          BIGINT  NOT NULL,
    url           TEXT    NOT NULL,
    proxy_url     TEXT    NOT NULL,
    height        INTEGER,
    width         INTEGER,
    ephemeral     BOOLEAN,
    duration_secs REAL,
    waveform      TEXT,
    flags         BIGINT
);
CREATE INDEX IF NOT EXISTS attachments_message_id ON attachments(message_id);

CREATE TABLE IF NOT EXISTS reactions (
    id             BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    message_id     BIGINT NOT NULL REFERENCES messages(id),
    count          INTEGER NOT NULL,
    me             BOOLEAN NOT NULL DEFAULT FALSE,
    emoji_id       BIGINT,
    emoji_name     TEXT,
    emoji_animated BOOLEAN
);
CREATE INDEX IF NOT EXISTS reactions_message_id ON reactions(message_id);

CREATE TABLE IF NOT EXISTS message_mentions (
    id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    message_id BIGINT NOT NULL REFERENCES messages(id),
    user_id    BIGINT NOT NULL REFERENCES users(id)
);
CREATE INDEX IF NOT EXISTS mentions_message_id ON message_mentions(message_id);
CREATE INDEX IF NOT EXISTS mentions_user_id    ON message_mentions(user_id);

CREATE TABLE IF NOT EXISTS sticker_items (
    id          BIGINT PRIMARY KEY NOT NULL,
    message_id  BIGINT NOT NULL REFERENCES messages(id),
    name        TEXT    NOT NULL,
    format_type INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS sticker_items_message_id ON sticker_items(message_id);

-- Embedding storage is per-model: `MsgDb::vectors(model_name, dim)` creates
-- (and registers, in `embedding_models`) a dedicated
-- `message_embeddings_<slug>` table sized to that model's dimension the
-- first time it's used. See msg_fns::ensure_embedding_table.
";

// ── MsgDb ─────────────────────────────────────────────────────────────────────

#[allow(dead_code)]
impl MsgDb {
    /// Open (or create) the Postgres-backed database and apply the schema.
    pub async fn new() -> eyre::Result<Self> {
        let database_url = std::env::var("DATABASE_URL")
            .wrap_err("DATABASE_URL must be set for Postgres connection")?;

        let pool = sqlx::postgres::PgPoolOptions::new()
            .max_connections(64)
            .min_connections(1)
            .acquire_slow_threshold(std::time::Duration::from_secs(5))
            .acquire_timeout(std::time::Duration::from_secs(10))
            .connect(&database_url)
            .await
            .wrap_err("Failed to connect to Postgres")?;

        sqlx::query("CREATE EXTENSION IF NOT EXISTS vector")
            .execute(&pool)
            .await
            .wrap_err("Failed to create pgvector extension")?;

        sqlx::raw_sql(SCHEMA)
            .execute(&pool)
            .await
            .wrap_err("Failed to apply schema")?;

        Ok(Self { pool })
    }

    /// Wrap an existing pool (useful for tests / sharing a pool across services).
    pub fn from_pool(pool: PgPool) -> Self {
        Self { pool }
    }

    /// Closes the underlying connection pool, waiting for in-flight
    /// connections to finish. Postgres has no WAL-flush step like SQLite, so
    /// this is just a clean pool shutdown.
    pub async fn close(self) -> eyre::Result<()> {
        self.pool.close().await;
        Ok(())
    }

    // ── Public API ────────────────────────────────────────────────────────────

    pub async fn add_batch(&self, msgs: Vec<::discord::Message>) -> eyre::Result<()> {
        tracing::trace!(count = msgs.len(), "Saving batch of messages");
        super::msg_fns::save_batch(&self.pool, msgs).await?;
        tracing::trace!("Batch saved!");
        Ok(())
    }

    pub async fn add(&self, msg: ::discord::Message) -> eyre::Result<()> {
        tracing::trace!(msg_id = msg.id.0, "Saving message");
        super::msg_fns::save_batch(&self.pool, vec![msg]).await?;
        tracing::trace!("Done!");
        Ok(())
    }

    pub async fn get(&self, msg_id: u64) -> eyre::Result<Option<::discord::Message>> {
        super::msg_fns::load_messages_batch(&self.pool, &[msg_id])
            .await
            .map(|x| x.into_iter().next())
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
        super::msg_fns::get_msg_chain(&self.pool, msg.channel_id.0 as i64, msg.id.0 as i64).await
    }

    pub async fn get_msg_chain_batch(
        &self,
        msgs: &[&::discord::Message],
    ) -> eyre::Result<std::collections::HashMap<i64, (Option<RawMessage>, Vec<RawMessage>)>> {
        let batch = msgs
            .iter()
            .map(|x| (x.channel_id.0 as i64, x.id.0 as i64))
            .collect::<Vec<_>>();
        super::msg_fns::get_msg_chain_batch(&self.pool, &batch, 100).await
    }

    pub async fn get_context(
        &self,
        channel_id: u64,
        msg: &::discord::Message,
    ) -> eyre::Result<String> {
        tracing::trace!(channel_id, message_id = msg.id.0, "Starting get_context");
        let channel = self.channel(channel_id);
        let (prev_msg, chain_msg) =
            tokio::try_join!(channel.get_prev(msg.id.0), self.get_msg_chain(msg))?;
        Ok(format_context(prev_msg, chain_msg))
    }

    pub async fn get_context_batch(
        &self,
        requests: &[(i64, i64)],
        max_depth: i64,
    ) -> eyre::Result<std::collections::HashMap<i64, String>> {
        let raw = super::msg_fns::get_msg_chain_batch(&self.pool, requests, max_depth).await?;
        Ok(raw
            .into_iter()
            .map(|(root_id, (prev, chain))| (root_id, format_context(prev, chain)))
            .collect())
    }

    pub fn channel<'db>(&'db self, channel_id: u64) -> ChannelMsgDb<'db> {
        ChannelMsgDb {
            pool: &self.pool,
            channel_id,
        }
    }

    /// `dim` is the embedding dimension the given model produces (e.g. 1536
    /// for OpenAI text-embedding-3-small). Only matters the first time a
    /// given `model_name` is used — see `VectorStore::connect`.
    pub async fn vectors(
        &self,
        model_name: impl ToString,
        dim: usize,
    ) -> eyre::Result<VectorStore> {
        VectorStore::connect(self.pool.clone(), model_name, dim).await
    }
}

pub struct ChannelMsgDb<'a> {
    pub(crate) pool: &'a PgPool,
    pub(crate) channel_id: u64,
}

#[allow(dead_code)]
impl<'a> ChannelMsgDb<'a> {
    pub async fn get_oldest(&self) -> eyre::Result<Option<::discord::Message>> {
        let id = query_single_id(
            self.pool,
            "SELECT id FROM messages WHERE channel_id = $1 ORDER BY id ASC LIMIT 1",
            self.channel_id as i64,
        )
        .await?;
        match id {
            Some(id) => super::msg_fns::load_messages_batch(self.pool, &[id])
                .await
                .map(|x| x.into_iter().next()),
            None => Ok(None),
        }
    }

    pub async fn get_newest(&self) -> eyre::Result<Option<::discord::Message>> {
        let id = query_single_id(
            self.pool,
            "SELECT id FROM messages WHERE channel_id = $1 ORDER BY id DESC LIMIT 1",
            self.channel_id as i64,
        )
        .await?;
        match id {
            Some(id) => super::msg_fns::load_messages_batch(self.pool, &[id])
                .await
                .map(|x| x.into_iter().next()),
            None => Ok(None),
        }
    }

    pub async fn get_next(&self, msg_id: u64) -> eyre::Result<Option<::discord::Message>> {
        let id = query_single_id_2(
            self.pool,
            "SELECT id FROM messages WHERE channel_id = $1 AND id > $2 ORDER BY id ASC LIMIT 1",
            self.channel_id as i64,
            msg_id as i64,
        )
        .await?;
        match id {
            Some(id) => super::msg_fns::load_messages_batch(self.pool, &[id])
                .await
                .map(|x| x.into_iter().next()),
            None => Ok(None),
        }
    }

    pub async fn get_prev(&self, msg_id: u64) -> eyre::Result<Option<::discord::Message>> {
        let id = query_single_id_2(
            self.pool,
            "SELECT id FROM messages WHERE channel_id = $1 AND id < $2 ORDER BY id DESC LIMIT 1",
            self.channel_id as i64,
            msg_id as i64,
        )
        .await?;
        match id {
            Some(id) => super::msg_fns::load_messages_batch(self.pool, &[id])
                .await
                .map(|x| x.into_iter().next()),
            None => Ok(None),
        }
    }

    pub async fn get_messages(&self, limit: usize) -> eyre::Result<Vec<::discord::Message>> {
        super::msg_fns::load_messages_in_channel(self.pool, self.channel_id, limit).await
    }

    pub async fn get_messages_batch(
        &self,
        message_ids: &[u64],
    ) -> eyre::Result<Vec<::discord::Message>> {
        super::msg_fns::load_messages_batch(self.pool, message_ids).await
    }
}

// ── Helper: fetch a single id column ─────────────────────────────────────────

async fn query_single_id(pool: &PgPool, sql: impl ToString, p1: i64) -> eyre::Result<Option<u64>> {
    // TODO: Check if this is safe
    let row = sqlx::query(sqlx::AssertSqlSafe(sql.to_string()))
        .bind(p1)
        .fetch_optional(pool)
        .await?;
    Ok(row.map(|r| r.get::<i64, _>(0) as u64))
}

async fn query_single_id_2(
    pool: &PgPool,
    sql: impl ToString,
    p1: i64,
    p2: i64,
) -> eyre::Result<Option<u64>> {
    // TODO: Check if this is safe
    let row = sqlx::query(sqlx::AssertSqlSafe(sql.to_string()))
        .bind(p1)
        .bind(p2)
        .fetch_optional(pool)
        .await?;
    Ok(row.map(|r| r.get::<i64, _>(0) as u64))
}

use super::msg_fns::RawMessage;
trait ContextMsg {
    fn msg_id(&self) -> u64;
    fn get_string(&self) -> String;
}

impl ContextMsg for ::discord::Message {
    fn msg_id(&self) -> u64 {
        self.id.0
    }
    fn get_string(&self) -> String {
        self.get_string()
    } // whatever it already does
}

impl ContextMsg for RawMessage {
    fn msg_id(&self) -> u64 {
        self.id as u64
    }
    fn get_string(&self) -> String {
        self.get_string()
    }
}

fn format_context<P: ContextMsg>(prev_msg: Option<P>, chain_msg: Vec<RawMessage>) -> String {
    // If the previous message is actually the same message as chain_msg[1]
    // (i.e. the reply chain already includes it), drop everything after
    // the first chain entry so we don't duplicate it via [prev].
    let second_chain_msg = chain_msg.get(1);
    let chain_msg: &[RawMessage] = if let Some(pm) = &prev_msg
        && let Some(sm) = second_chain_msg
        && pm.msg_id() == sm.msg_id()
    {
        &chain_msg[..1]
    } else {
        &chain_msg[..]
    };

    let prev_msgstr = prev_msg.map(|p| format!("[prev] {}", p.get_string()));

    let chain_msgstr = chain_msg
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let tag = if i == 0 {
                "[current]".to_string()
            } else {
                format!("[chain-{i}]")
            };
            let content = x.get_string();
            content
                .lines()
                .enumerate()
                .map(|(line_i, line)| {
                    if line_i == 0 {
                        format!("{tag} {line}")
                    } else {
                        format!("{}{line}", " ".repeat(tag.len() + 1))
                    }
                })
                .join("\n")
        })
        .rev();

    prev_msgstr.into_iter().chain(chain_msgstr).join("\n")
}
