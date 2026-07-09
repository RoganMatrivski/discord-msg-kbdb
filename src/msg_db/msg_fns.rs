use super::model;
use super::to_discord::IntoDiscordMessage;
use ::discord;
use eyre::Context;
use sqlx::{PgPool, Postgres, Row, Transaction};

// ── Embedding ────────────────────────────────────────────────────────────────
//
// Each embedding model gets its own table (`message_embeddings_<slug>`),
// since pgvector needs a *fixed* dimension on a column to build an
// ivfflat/hnsw index, and different models produce different-length vectors.
// `embedding_models` remembers the mapping from model_name -> table/dim so
// callers don't have to keep re-deriving it, and so a dimension mismatch
// against a model name you've already used gets caught immediately instead
// of surfacing as a confusing pgvector error later.

/// Table/index names built from a model name must be validated, not just
/// interpolated — sqlx can bind values but not identifiers, so this is the
/// only thing standing between a weird `model_name` and a SQL injection.
fn sanitize_model_name(model_name: &str) -> eyre::Result<String> {
    let slug: String = model_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();

    let starts_with_letter = slug.chars().next().is_some_and(|c| c.is_ascii_alphabetic());
    if slug.is_empty() || !starts_with_letter {
        return Err(eyre::eyre!(
            "model name '{model_name}' can't be turned into a safe table suffix — \
             sanitized form ('{slug}') must start with a letter"
        ));
    }
    // Postgres identifiers cap at 63 bytes; leave room for the
    // "message_embeddings_" prefix (20 chars) and "_hnsw_idx" suffix (9 chars).
    if slug.len() > 30 {
        return Err(eyre::eyre!(
            "model name '{model_name}' is too long once sanitized (max 30 chars)"
        ));
    }
    Ok(slug)
}

/// Ensures a per-model embedding table (and its vector index) exists, and
/// registers/verifies the (model_name, table_name, dim) mapping. Returns the
/// table name to use for subsequent embedding queries against this model.
///
/// Call this once per model when you construct a `VectorStore` — it's cheap
/// after the first call (single SELECT against `embedding_models`), but not
/// so cheap you want it in a hot loop.
pub async fn ensure_embedding_table(
    pool: &PgPool,
    model_name: &str,
    dim: i32,
) -> eyre::Result<String> {
    sqlx::query(
        "CREATE TABLE IF NOT EXISTS embedding_models (
            model_name TEXT PRIMARY KEY,
            table_name TEXT NOT NULL UNIQUE,
            dim        INTEGER NOT NULL
        )",
    )
    .execute(pool)
    .await
    .wrap_err("create embedding_models registry")?;

    if let Some(row) =
        sqlx::query("SELECT table_name, dim FROM embedding_models WHERE model_name = $1")
            .bind(model_name)
            .fetch_optional(pool)
            .await?
    {
        let existing_table: String = row.try_get("table_name")?;
        let existing_dim: i32 = row.try_get("dim")?;
        if existing_dim != dim {
            return Err(eyre::eyre!(
                "model '{model_name}' is already registered with dim {existing_dim}, \
                 but this call asked for dim {dim} — embeddings for the same model \
                 name can't change dimension"
            ));
        }
        return Ok(existing_table);
    }

    let slug = sanitize_model_name(model_name)?;
    let table = format!("message_embeddings_{slug}");

    let mut tx = pool
        .begin()
        .await
        .wrap_err("begin ensure_embedding_table tx")?;

    sqlx::query(
        "INSERT INTO embedding_models (model_name, table_name, dim)
         VALUES ($1, $2, $3)
         ON CONFLICT (model_name) DO NOTHING",
    )
    .bind(model_name)
    .bind(&table)
    .bind(dim)
    .execute(&mut *tx)
    .await
    .wrap_err("register embedding model")?;

    // Identifiers can't be bound as params — `table` is safe to interpolate
    // here because it was built entirely from `sanitize_model_name`.
    // TODO: Replace this with prepared statements
    let create_sql = sqlx::AssertSqlSafe(format!(
        "CREATE TABLE IF NOT EXISTS {table} (
            message_id BIGINT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
            vector     VECTOR({dim}) NOT NULL
        )"
    ));
    sqlx::query(create_sql)
        .execute(&mut *tx)
        .await
        .wrap_err("create embedding table")?;

    // TODO: Replace this with prepared statements
    let index_sql = sqlx::AssertSqlSafe(format!(
        "CREATE INDEX IF NOT EXISTS {table}_hnsw_idx ON {table} \
         USING hnsw (vector vector_cosine_ops)"
    ));
    sqlx::query(index_sql)
        .execute(&mut *tx)
        .await
        .wrap_err("create embedding index")?;

    tx.commit()
        .await
        .wrap_err("commit ensure_embedding_table tx")?;

    Ok(table)
}

#[tracing::instrument(skip(pool, vector))]
pub async fn save_message_embedding(
    pool: &PgPool,
    message_id: u64,
    table: &str,
    vector: Vec<f32>,
) -> eyre::Result<()> {
    let v = pgvector::Vector::from(vector);

    // TODO: Replace this with prepared statements
    let sql = sqlx::AssertSqlSafe(format!(
        "INSERT INTO {table} (message_id, vector)
         VALUES ($1, $2)
         ON CONFLICT (message_id) DO UPDATE SET vector = EXCLUDED.vector"
    ));
    sqlx::query(sql)
        .bind(message_id as i64)
        .bind(v)
        .execute(pool)
        .await
        .wrap_err("save_message_embedding")?;
    Ok(())
}

pub async fn load_message_embedding(
    pool: &PgPool,
    message_id: u64,
    table: &str,
) -> eyre::Result<Option<Vec<f32>>> {
    // TODO: Replace this with prepared statements
    let sql = sqlx::AssertSqlSafe(format!("SELECT vector FROM {table} WHERE message_id = $1"));
    let row = sqlx::query(sql)
        .bind(message_id as i64)
        .fetch_optional(pool)
        .await?;

    if let Some(row) = row {
        let v: pgvector::Vector = row.try_get("vector")?;
        Ok(Some(v.into()))
    } else {
        Ok(None)
    }
}

// ── Save ──────────────────────────────────────────────────────────────────────

pub async fn save(pool: &PgPool, msg: discord::Message) -> eyre::Result<()> {
    let message_id = msg.id.0;

    // Extract child data before consuming msg
    let author = model::User::from(msg.author.clone());
    let attachments: Vec<model::Attachment> = msg
        .attachments
        .iter()
        .cloned()
        .map(|a| model::Attachment::from_discord(a, message_id))
        .collect();
    let reactions: Vec<model::Reaction> = msg
        .reactions
        .iter()
        .cloned()
        .map(|r| model::Reaction::from_discord(r, message_id))
        .collect();
    let mention_user_ids: Vec<u64> = msg.mentions.iter().map(|u| u.id.0).collect();
    let mention_users: Vec<model::User> = msg
        .mentions
        .iter()
        .cloned()
        .map(model::User::from)
        .collect();
    let sticker_items: Vec<model::StickerItem> = msg
        .sticker_items
        .iter()
        .cloned()
        .map(|s| model::StickerItem::from_discord(s, message_id))
        .collect();

    let db_msg = model::Message::from(msg);

    let mut tx: Transaction<'_, Postgres> = pool.begin().await.wrap_err("begin transaction")?;

    // 1. Upsert author + mentioned users (FK must exist before message row)
    upsert_user(&mut tx, &author).await?;
    for u in &mention_users {
        upsert_user(&mut tx, u).await?;
    }

    // 2. Insert message (idempotent)
    let role_ids_json =
        serde_json::to_string(&db_msg.mention_role_ids).unwrap_or_else(|_| "[]".to_string());

    sqlx::query(
        "INSERT INTO messages (
            id, channel_id, guild_id, author_id, content,
            timestamp_ms, edited_timestamp_ms,
            tts, mention_everyone, pinned,
            webhook_id, kind, kind_raw, application_id, flags,
            referenced_message_id, mention_role_ids,
            embeds_json, components_json, poll_json, nonce_json
        ) VALUES (
            $1,  $2,  $3,  $4,  $5,
            $6,  $7,
            $8,  $9,  $10,
            $11, $12, $13, $14, $15,
            $16, $17,
            $18, $19, $20, $21
        )
        ON CONFLICT (id) DO NOTHING",
    )
    .bind(db_msg.id as i64)
    .bind(db_msg.channel_id as i64)
    .bind(db_msg.guild_id.map(|v| v as i64))
    .bind(db_msg.author_id as i64)
    .bind(db_msg.content.as_str())
    .bind(db_msg.timestamp_ms)
    .bind(db_msg.edited_timestamp_ms)
    .bind(db_msg.tts)
    .bind(db_msg.mention_everyone)
    .bind(db_msg.pinned)
    .bind(db_msg.webhook_id.map(|v| v as i64))
    .bind(db_msg.kind.to_discriminant())
    .bind(db_msg.kind_raw.map(|v| v as i64))
    .bind(db_msg.application_id.map(|v| v as i64))
    .bind(db_msg.flags.map(|v| v as i64))
    .bind(db_msg.referenced_message_id.map(|v| v as i64))
    .bind(role_ids_json.as_str())
    .bind(db_msg.embeds_json.as_deref())
    .bind(db_msg.components_json.as_deref())
    .bind(db_msg.poll_json.as_deref())
    .bind(db_msg.nonce_json.as_deref())
    .execute(&mut *tx)
    .await
    .wrap_err("insert message")?;

    // 3. Attachments
    for a in &attachments {
        sqlx::query(
            "INSERT INTO attachments (
                id, message_id, filename, description, content_type,
                size, url, proxy_url, height, width,
                ephemeral, duration_secs, waveform, flags
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
            ON CONFLICT (id) DO NOTHING",
        )
        .bind(a.id as i64)
        .bind(a.message_id as i64)
        .bind(a.filename.as_str())
        .bind(a.description.as_deref())
        .bind(a.content_type.as_deref())
        .bind(a.size as i64)
        .bind(a.url.as_str())
        .bind(a.proxy_url.as_str())
        .bind(a.height.map(|v| v as i32))
        .bind(a.width.map(|v| v as i32))
        .bind(a.ephemeral)
        .bind(a.duration_secs)
        .bind(a.waveform.as_deref())
        .bind(a.flags.map(|v| v as i64))
        .execute(&mut *tx)
        .await
        .wrap_err("insert attachment")?;
    }

    // 4. Reactions — deleted and reinserted wholesale on every save, since
    //    these are mutable facets of a message (counts change as people
    //    react/unreact) rather than append-only history. Re-saving the same
    //    message id twice must not double reaction counts or duplicate
    //    mentions, so this replaces the old row set instead of accumulating
    //    on top of it.
    sqlx::query("DELETE FROM reactions WHERE message_id = $1")
        .bind(message_id as i64)
        .execute(&mut *tx)
        .await
        .wrap_err("clear old reactions")?;

    for r in &reactions {
        sqlx::query(
            "INSERT INTO reactions (message_id, count, me, emoji_id, emoji_name, emoji_animated)
             VALUES ($1, $2, $3, $4, $5, $6)",
        )
        .bind(r.message_id as i64)
        .bind(r.count as i32)
        .bind(r.me)
        .bind(r.emoji.id.map(|v| v as i64))
        .bind(r.emoji.name.as_deref())
        .bind(r.emoji.animated)
        .execute(&mut *tx)
        .await
        .wrap_err("insert reaction")?;
    }

    // 5. Mention join rows — same story as reactions: replace, don't
    //    accumulate, so a message re-saved after an edit reflects its
    //    current mention list rather than the union of every save.
    sqlx::query("DELETE FROM message_mentions WHERE message_id = $1")
        .bind(message_id as i64)
        .execute(&mut *tx)
        .await
        .wrap_err("clear old mentions")?;

    for user_id in &mention_user_ids {
        sqlx::query("INSERT INTO message_mentions (message_id, user_id) VALUES ($1, $2)")
            .bind(message_id as i64)
            .bind(*user_id as i64)
            .execute(&mut *tx)
            .await
            .wrap_err("insert mention")?;
    }

    // 6. Sticker items
    for s in &sticker_items {
        sqlx::query(
            "INSERT INTO sticker_items (id, message_id, name, format_type)
             VALUES ($1, $2, $3, $4)
             ON CONFLICT (id) DO NOTHING",
        )
        .bind(s.id as i64)
        .bind(s.message_id as i64)
        .bind(s.name.as_str())
        .bind(s.format_type as i32)
        .execute(&mut *tx)
        .await
        .wrap_err("insert sticker_item")?;
    }

    tx.commit().await.wrap_err("commit transaction")?;

    Ok(())
}

async fn upsert_user(tx: &mut Transaction<'_, Postgres>, u: &model::User) -> eyre::Result<()> {
    sqlx::query(
        "INSERT INTO users
         (id, username, discriminator, global_name, avatar, bot, system, public_flags)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
         ON CONFLICT (id) DO NOTHING",
    )
    .bind(u.id as i64)
    .bind(u.username.as_str())
    .bind(u.discriminator.as_deref())
    .bind(u.global_name.as_deref())
    .bind(u.avatar.as_deref())
    .bind(u.bot)
    .bind(u.system)
    .bind(u.public_flags.map(|v| v as i64))
    .execute(&mut **tx)
    .await
    .wrap_err("upsert user")?;
    Ok(())
}

// ── Load ──────────────────────────────────────────────────────────────────────

pub async fn load_message(
    pool: &PgPool,
    message_id: u64,
) -> eyre::Result<Option<discord::Message>> {
    // 1. Message row
    let msg = {
        let row = sqlx::query(
            "SELECT id, channel_id, guild_id, author_id, content,
                    timestamp_ms, edited_timestamp_ms,
                    tts, mention_everyone, pinned,
                    webhook_id, kind, kind_raw, application_id, flags,
                    referenced_message_id, mention_role_ids,
                    embeds_json, components_json, poll_json, nonce_json
             FROM messages WHERE id = $1 LIMIT 1",
        )
        .bind(message_id as i64)
        .fetch_optional(pool)
        .await?;
        match row {
            Some(row) => row_to_message(&row)?,
            None => return Ok(None),
        }
    };

    // 2. Author
    let author = load_user(pool, msg.author_id)
        .await?
        .ok_or_else(|| eyre::eyre!("author {} not found for message {}", msg.author_id, msg.id))?;

    // 3. Attachments
    let attachments = {
        let rows = sqlx::query(
            "SELECT id, message_id, filename, description, content_type,
                    size, url, proxy_url, height, width,
                    ephemeral, duration_secs, waveform, flags
             FROM attachments WHERE message_id = $1",
        )
        .bind(message_id as i64)
        .fetch_all(pool)
        .await?;
        rows.iter()
            .map(row_to_attachment)
            .collect::<eyre::Result<Vec<_>>>()?
    };

    // 4. Reactions
    let reactions = {
        let rows = sqlx::query(
            "SELECT id, message_id, count, me, emoji_id, emoji_name, emoji_animated
             FROM reactions WHERE message_id = $1",
        )
        .bind(message_id as i64)
        .fetch_all(pool)
        .await?;
        rows.iter()
            .map(row_to_reaction)
            .collect::<eyre::Result<Vec<_>>>()?
    };

    // 5. Mentioned users (via join table)
    let mention_users = {
        let rows = sqlx::query(
            "SELECT u.id, u.username, u.discriminator, u.global_name, u.avatar,
                    u.bot, u.system, u.public_flags
             FROM users u
             JOIN message_mentions mm ON mm.user_id = u.id
             WHERE mm.message_id = $1",
        )
        .bind(message_id as i64)
        .fetch_all(pool)
        .await?;
        rows.iter()
            .map(row_to_user)
            .collect::<eyre::Result<Vec<_>>>()?
    };

    // 6. Sticker items
    let sticker_items = {
        let rows = sqlx::query(
            "SELECT id, message_id, name, format_type
             FROM sticker_items WHERE message_id = $1",
        )
        .bind(message_id as i64)
        .fetch_all(pool)
        .await?;
        rows.iter()
            .map(row_to_sticker)
            .collect::<eyre::Result<Vec<_>>>()?
    };

    // 7. Referenced message (recursive, boxed to avoid infinite size)
    let referenced_message = if let Some(ref_id) = msg.referenced_message_id {
        Box::pin(load_message(pool, ref_id)).await?.map(Box::new)
    } else {
        None
    };

    let discord_msg = discord::Message::from(IntoDiscordMessage {
        message: msg,
        author,
        attachments,
        reactions,
        mention_users,
        sticker_items,
        referenced_message,
    });

    Ok(Some(discord_msg))
}

pub async fn load_messages_in_channel(
    pool: &PgPool,
    channel_id: u64,
    limit: usize,
) -> eyre::Result<Vec<discord::Message>> {
    let rows =
        sqlx::query("SELECT id FROM messages WHERE channel_id = $1 ORDER BY id DESC LIMIT $2")
            .bind(channel_id as i64)
            .bind(limit as i64)
            .fetch_all(pool)
            .await?;

    let ids: Vec<u64> = rows
        .iter()
        .map(|row| row.try_get::<i64, _>(0).map(|v| v as u64))
        .collect::<Result<_, _>>()?;

    let mut result = Vec::with_capacity(ids.len());
    for id in ids {
        if let Some(msg) = load_message(pool, id).await? {
            result.push(msg);
        }
    }
    Ok(result)
}

// ── Row mappers ───────────────────────────────────────────────────────────────
//
// Column types must line up exactly with the schema in `controller.rs`:
// BIGINT -> i64, INTEGER -> i32, BOOLEAN -> bool, TEXT -> String, REAL -> f32.

fn row_to_message(row: &sqlx::postgres::PgRow) -> eyre::Result<model::Message> {
    let role_ids_json: Option<String> = row.try_get("mention_role_ids")?;
    let mention_role_ids: Vec<u64> = role_ids_json
        .as_deref()
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_default();

    Ok(model::Message {
        id: row.try_get::<i64, _>("id")? as u64,
        channel_id: row.try_get::<i64, _>("channel_id")? as u64,
        guild_id: row.try_get::<Option<i64>, _>("guild_id")?.map(|v| v as u64),
        author_id: row.try_get::<i64, _>("author_id")? as u64,
        content: row.try_get("content")?,
        timestamp_ms: row.try_get("timestamp_ms")?,
        edited_timestamp_ms: row.try_get("edited_timestamp_ms")?,
        tts: row.try_get("tts")?,
        mention_everyone: row.try_get("mention_everyone")?,
        pinned: row.try_get("pinned")?,
        webhook_id: row
            .try_get::<Option<i64>, _>("webhook_id")?
            .map(|v| v as u64),
        kind: model::MessageKind::from_discriminant(row.try_get("kind")?),
        kind_raw: row.try_get::<Option<i64>, _>("kind_raw")?.map(|v| v as u8),
        application_id: row
            .try_get::<Option<i64>, _>("application_id")?
            .map(|v| v as u64),
        flags: row.try_get::<Option<i64>, _>("flags")?.map(|v| v as u64),
        referenced_message_id: row
            .try_get::<Option<i64>, _>("referenced_message_id")?
            .map(|v| v as u64),
        mention_role_ids,
        embeds_json: row.try_get("embeds_json")?,
        components_json: row.try_get("components_json")?,
        poll_json: row.try_get("poll_json")?,
        nonce_json: row.try_get("nonce_json")?,
    })
}

fn row_to_user(row: &sqlx::postgres::PgRow) -> eyre::Result<model::User> {
    Ok(model::User {
        id: row.try_get::<i64, _>("id")? as u64,
        username: row.try_get("username")?,
        discriminator: row.try_get("discriminator")?,
        global_name: row.try_get("global_name")?,
        avatar: row.try_get("avatar")?,
        bot: row.try_get("bot")?,
        system: row.try_get("system")?,
        public_flags: row
            .try_get::<Option<i64>, _>("public_flags")?
            .map(|v| v as u64),
    })
}

fn row_to_attachment(row: &sqlx::postgres::PgRow) -> eyre::Result<model::Attachment> {
    Ok(model::Attachment {
        id: row.try_get::<i64, _>("id")? as u64,
        message_id: row.try_get::<i64, _>("message_id")? as u64,
        filename: row.try_get("filename")?,
        description: row.try_get("description")?,
        content_type: row.try_get("content_type")?,
        size: row.try_get::<i64, _>("size")? as u64,
        url: row.try_get("url")?,
        proxy_url: row.try_get("proxy_url")?,
        height: row.try_get::<Option<i32>, _>("height")?.map(|v| v as u32),
        width: row.try_get::<Option<i32>, _>("width")?.map(|v| v as u32),
        ephemeral: row.try_get("ephemeral")?,
        duration_secs: row.try_get("duration_secs")?,
        waveform: row.try_get("waveform")?,
        flags: row.try_get::<Option<i64>, _>("flags")?.map(|v| v as u64),
    })
}

fn row_to_reaction(row: &sqlx::postgres::PgRow) -> eyre::Result<model::Reaction> {
    Ok(model::Reaction {
        id: Some(row.try_get::<i64, _>("id")? as u64),
        message_id: row.try_get::<i64, _>("message_id")? as u64,
        count: row.try_get::<i32, _>("count")? as u32,
        me: row.try_get("me")?,
        emoji: model::PartialEmoji {
            id: row.try_get::<Option<i64>, _>("emoji_id")?.map(|v| v as u64),
            name: row.try_get("emoji_name")?,
            animated: row.try_get("emoji_animated")?,
        },
    })
}

fn row_to_sticker(row: &sqlx::postgres::PgRow) -> eyre::Result<model::StickerItem> {
    Ok(model::StickerItem {
        id: row.try_get::<i64, _>("id")? as u64,
        message_id: row.try_get::<i64, _>("message_id")? as u64,
        name: row.try_get("name")?,
        format_type: row.try_get::<i32, _>("format_type")? as u8,
    })
}

async fn load_user(pool: &PgPool, user_id: u64) -> eyre::Result<Option<model::User>> {
    let row = sqlx::query(
        "SELECT id, username, discriminator, global_name, avatar, bot, system, public_flags
         FROM users WHERE id = $1 LIMIT 1",
    )
    .bind(user_id as i64)
    .fetch_optional(pool)
    .await?;
    match row {
        Some(row) => Ok(Some(row_to_user(&row)?)),
        None => Ok(None),
    }
}

/// Direct 1:1 mapping of the `messages` table — no joins to attachments,
/// reactions, mentions, or stickers. Sufficient for reply-chain/context
/// building, which never needs those.
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct RawMessage {
    pub id: i64,
    pub channel_id: i64,
    pub guild_id: Option<i64>,
    pub author_id: i64,
    pub content: String,
    pub timestamp_ms: i64,
    pub edited_timestamp_ms: Option<i64>,
    pub tts: bool,
    pub mention_everyone: bool,
    pub pinned: bool,
    pub webhook_id: Option<i64>,
    pub kind: i64,
    pub kind_raw: Option<i64>,
    pub application_id: Option<i64>,
    pub flags: Option<i64>,
    pub referenced_message_id: Option<i64>,
    pub mention_role_ids: String,
    pub embeds_json: Option<String>,
    pub components_json: Option<String>,
    pub poll_json: Option<String>,
    pub nonce_json: Option<String>,
}

impl RawMessage {
    pub fn to_context_string(&self) -> String {
        format!("[{}] {}", self.author_id, self.content)
    }
    pub fn get_string(&self) -> String {
        self.content.clone()
    }
}

const MSG_COLS: &str = "id, channel_id, guild_id, author_id, content, timestamp_ms, \
    edited_timestamp_ms, tts, mention_everyone, pinned, webhook_id, kind, kind_raw, \
    application_id, flags, referenced_message_id, mention_role_ids, embeds_json, \
    components_json, poll_json, nonce_json";

pub async fn get_msg_chain(pool: &PgPool, msg_id: i64) -> eyre::Result<Vec<RawMessage>> {
    let mut chain = Vec::new();
    let mut current_id = Some(msg_id);

    while let Some(id) = current_id {
        // TODO: Replace this with prepared statements
        let sql = sqlx::AssertSqlSafe(format!("SELECT {MSG_COLS} FROM messages WHERE id = $1"));

        let row: Option<RawMessage> = sqlx::query_as(sql).bind(id).fetch_optional(pool).await?;
        match row {
            Some(msg) => {
                current_id = msg.referenced_message_id;
                chain.push(msg);
            }
            None => break,
        }
    }

    Ok(chain)
}

pub async fn get_unembedded(
    pool: &PgPool,
    table: &str,
    limit: u64,
) -> eyre::Result<Vec<::discord::Message>> {
    // TODO: Replace this with prepared statements
    let sql = sqlx::AssertSqlSafe(format!(
        "SELECT m.id
         FROM messages m
         WHERE NOT EXISTS (
           SELECT 1 FROM {table} me WHERE me.message_id = m.id
         ) LIMIT $1"
    ));

    let rows = sqlx::query(sql).bind(limit as i64).fetch_all(pool).await?;

    let mut msgs = vec![];
    for row in rows {
        let msg_id = row.try_get::<i64, _>(0)? as u64;
        if let Some(msg) = load_message(pool, msg_id).await? {
            msgs.push(msg);
        }
    }

    Ok(msgs)
}

pub async fn get_unembedded_total(pool: &PgPool, table: &str) -> eyre::Result<u64> {
    // TODO: Replace this with prepared statements
    let sql = sqlx::AssertSqlSafe(format!(
        "SELECT COUNT(*)
         FROM messages m
         WHERE NOT EXISTS (
           SELECT 1 FROM {table} me WHERE me.message_id = m.id
         )"
    ));

    let count: i64 = sqlx::query_scalar(sql).fetch_one(pool).await?;
    Ok(count as u64)
}
