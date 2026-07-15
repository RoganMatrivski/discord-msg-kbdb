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

        // Don't trust the registry blindly — it only records that a table
        // was *supposed* to exist, not that it still does. If the table's
        // gone (dropped manually, rolled-back migration, stale row from an
        // older version of this code, etc.), a bare "trust the cache"
        // return here surfaces later as a confusing `relation "..." does
        // not exist` error deep inside some unrelated query, instead of a
        // clear failure right where the mismatch actually is.
        let table_exists: bool = sqlx::query_scalar("SELECT to_regclass($1) IS NOT NULL")
            .bind(&existing_table)
            .fetch_one(pool)
            .await
            .wrap_err("check existing embedding table exists")?;

        if table_exists {
            return Ok(existing_table);
        }

        tracing::warn!(
            model_name,
            table = existing_table.as_str(),
            "embedding_models registry pointed at a table that no longer exists — recreating it"
        );
        // Fall through to the creation path below, reusing the registered
        // table name rather than deriving a fresh one, so anything that
        // already stored `existing_table` elsewhere doesn't go stale too.
        let mut tx = pool
            .begin()
            .await
            .wrap_err("begin recreate-missing-table tx")?;

        // TODO: Replace this with prepared statements
        let create_sql = sqlx::AssertSqlSafe(format!(
            "CREATE TABLE IF NOT EXISTS {existing_table} (
                message_id BIGINT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
                vector     VECTOR({dim}) NOT NULL
            )"
        ));
        sqlx::query(create_sql)
            .execute(&mut *tx)
            .await
            .wrap_err("recreate missing embedding table")?;

        tx.commit()
            .await
            .wrap_err("commit recreate-missing-table tx")?;

        ensure_embedding_index(pool, &existing_table).await?;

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

    tx.commit()
        .await
        .wrap_err("commit ensure_embedding_table tx")?;

    // Index creation is deliberately NOT part of the transaction above.
    // `CREATE INDEX CONCURRENTLY` is required here (a plain `CREATE INDEX`
    // would lock the table against writes for the whole build, which is
    // rough once this table has real row counts) — and Postgres flatly
    // refuses to run `CONCURRENTLY` inside a transaction block, so it has
    // to be its own statement against the plain pool, after commit.
    ensure_embedding_index(pool, &table).await?;

    Ok(table)
}

/// Builds the HNSW index for an embedding table if it doesn't already exist.
/// Uses `CONCURRENTLY` so it doesn't block writes/reads against the table
/// while building — which does mean it can't run inside a transaction, and
/// takes longer than a plain `CREATE INDEX` would.
///
/// Call this once per model at app startup (after `ensure_embedding_table`),
/// not on a hot path — a concurrent HNSW build on a large table is not
/// instant, even though it doesn't block other queries while it runs.
pub async fn ensure_embedding_index(pool: &PgPool, table: &str) -> eyre::Result<()> {
    // TODO: Replace this with prepared statements
    let index_sql = sqlx::AssertSqlSafe(format!(
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS {table}_hnsw_idx ON {table} \
         USING hnsw (vector vector_cosine_ops)"
    ));
    sqlx::query(index_sql)
        .execute(pool)
        .await
        .wrap_err("create embedding index")?;
    Ok(())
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

/// Batched equivalent of calling `save_message_embedding` once per item —
/// one `INSERT ... UNNEST` round trip instead of N. Same upsert semantics
/// as the single-row version (last write wins on conflict).
#[tracing::instrument(skip(pool, items))]
pub async fn save_message_embeddings_batch(
    pool: &PgPool,
    table: &str,
    items: Vec<(u64, Vec<f32>)>,
) -> eyre::Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    let ids: Vec<i64> = items.iter().map(|(id, _)| *id as i64).collect();
    let vectors: Vec<pgvector::Vector> = items
        .into_iter()
        .map(|(_, v)| pgvector::Vector::from(v))
        .collect();

    // TODO: Replace this with prepared statements
    let sql = sqlx::AssertSqlSafe(format!(
        "INSERT INTO {table} (message_id, vector)
         SELECT * FROM UNNEST($1::bigint[], $2::vector[])
         ON CONFLICT (message_id) DO UPDATE SET vector = EXCLUDED.vector"
    ));
    sqlx::query(sql)
        .bind(&ids)
        .bind(&vectors)
        .execute(pool)
        .await
        .wrap_err("save_message_embeddings_batch")?;
    Ok(())
}

/// Batched equivalent of calling `load_message_embedding` once per id — one
/// `WHERE message_id = ANY($1)` round trip instead of N. Ids with no stored
/// embedding are simply absent from the returned map.
pub async fn load_message_embeddings_batch(
    pool: &PgPool,
    table: &str,
    message_ids: &[u64],
) -> eyre::Result<std::collections::HashMap<u64, Vec<f32>>> {
    if message_ids.is_empty() {
        return Ok(std::collections::HashMap::new());
    }
    let ids: Vec<i64> = message_ids.iter().map(|&id| id as i64).collect();

    // TODO: Replace this with prepared statements
    let sql = sqlx::AssertSqlSafe(format!(
        "SELECT message_id, vector FROM {table} WHERE message_id = ANY($1)"
    ));
    let rows = sqlx::query(sql)
        .bind(&ids)
        .fetch_all(pool)
        .await
        .wrap_err("load_message_embeddings_batch")?;

    let mut out = std::collections::HashMap::with_capacity(rows.len());
    for row in &rows {
        let message_id = row.try_get::<i64, _>("message_id")? as u64;
        let v: pgvector::Vector = row.try_get("vector")?;
        out.insert(message_id, v.into());
    }
    Ok(out)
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

/// Batched equivalent of calling `save` once per message. Same semantics
/// (idempotent message/attachment/user/sticker inserts, reactions/mentions
/// replaced wholesale per message) but each table gets one multi-row insert
/// via `UNNEST` instead of one insert per row, and everything runs in a
/// single transaction instead of one transaction per message.
///
/// Note on reactions/mentions: unlike `save`'s per-message DELETE-then-
/// INSERT, here all old rows for every message in the batch are cleared with
/// a single `WHERE message_id = ANY($1)` before the batch insert — same net
/// effect, one query instead of N.
pub async fn save_batch(pool: &PgPool, msgs: Vec<discord::Message>) -> eyre::Result<()> {
    if msgs.is_empty() {
        return Ok(());
    }

    // Extract child data before consuming each msg, same as `save`.
    struct Parts {
        db_msg: model::Message,
        author: model::User,
        attachments: Vec<model::Attachment>,
        reactions: Vec<model::Reaction>,
        mention_user_ids: Vec<u64>,
        mention_users: Vec<model::User>,
        sticker_items: Vec<model::StickerItem>,
    }

    let parts: Vec<Parts> = msgs
        .into_iter()
        .map(|msg| {
            let message_id = msg.id.0;
            let author = model::User::from(msg.author.clone());
            let attachments = msg
                .attachments
                .iter()
                .cloned()
                .map(|a| model::Attachment::from_discord(a, message_id))
                .collect();
            let reactions = msg
                .reactions
                .iter()
                .cloned()
                .map(|r| model::Reaction::from_discord(r, message_id))
                .collect();
            let mention_user_ids = msg.mentions.iter().map(|u| u.id.0).collect();
            let mention_users = msg
                .mentions
                .iter()
                .cloned()
                .map(model::User::from)
                .collect();
            let sticker_items = msg
                .sticker_items
                .iter()
                .cloned()
                .map(|s| model::StickerItem::from_discord(s, message_id))
                .collect();
            let db_msg = model::Message::from(msg);
            Parts {
                db_msg,
                author,
                attachments,
                reactions,
                mention_user_ids,
                mention_users,
                sticker_items,
            }
        })
        .collect();

    let mut tx: Transaction<'_, Postgres> =
        pool.begin().await.wrap_err("begin batch transaction")?;

    // 1. Upsert all authors + all mentioned users, deduped, in one insert.
    let mut all_users: std::collections::HashMap<u64, model::User> =
        std::collections::HashMap::new();
    for p in &parts {
        all_users
            .entry(p.author.id)
            .or_insert_with(|| p.author.clone());
        for u in &p.mention_users {
            all_users.entry(u.id).or_insert_with(|| u.clone());
        }
    }
    if !all_users.is_empty() {
        let users: Vec<&model::User> = all_users.values().collect();
        let ids: Vec<i64> = users.iter().map(|u| u.id as i64).collect();
        let usernames: Vec<&str> = users.iter().map(|u| u.username.as_str()).collect();
        let discriminators: Vec<Option<&str>> =
            users.iter().map(|u| u.discriminator.as_deref()).collect();
        let global_names: Vec<Option<&str>> =
            users.iter().map(|u| u.global_name.as_deref()).collect();
        let avatars: Vec<Option<&str>> = users.iter().map(|u| u.avatar.as_deref()).collect();
        let bots: Vec<bool> = users.iter().map(|u| u.bot).collect();
        let systems: Vec<bool> = users.iter().map(|u| u.system).collect();
        let public_flags: Vec<Option<i64>> = users
            .iter()
            .map(|u| u.public_flags.map(|v| v as i64))
            .collect();

        sqlx::query(
            "INSERT INTO users (id, username, discriminator, global_name, avatar, bot, system, public_flags)
             SELECT * FROM UNNEST($1::bigint[], $2::text[], $3::text[], $4::text[], $5::text[], $6::bool[], $7::bool[], $8::bigint[])
             ON CONFLICT (id) DO NOTHING",
        )
        .bind(&ids)
        .bind(&usernames)
        .bind(&discriminators)
        .bind(&global_names)
        .bind(&avatars)
        .bind(&bots)
        .bind(&systems)
        .bind(&public_flags)
        .execute(&mut *tx)
        .await
        .wrap_err("batch upsert users")?;
    }

    // 2. Insert all messages in one multi-row insert.
    {
        let ids: Vec<i64> = parts.iter().map(|p| p.db_msg.id as i64).collect();
        let channel_ids: Vec<i64> = parts.iter().map(|p| p.db_msg.channel_id as i64).collect();
        let guild_ids: Vec<Option<i64>> = parts
            .iter()
            .map(|p| p.db_msg.guild_id.map(|v| v as i64))
            .collect();
        let author_ids: Vec<i64> = parts.iter().map(|p| p.db_msg.author_id as i64).collect();
        let contents: Vec<&str> = parts.iter().map(|p| p.db_msg.content.as_str()).collect();
        let timestamps: Vec<i64> = parts.iter().map(|p| p.db_msg.timestamp_ms).collect();
        let edited_timestamps: Vec<Option<i64>> =
            parts.iter().map(|p| p.db_msg.edited_timestamp_ms).collect();
        let ttses: Vec<bool> = parts.iter().map(|p| p.db_msg.tts).collect();
        let mention_everyones: Vec<bool> =
            parts.iter().map(|p| p.db_msg.mention_everyone).collect();
        let pinneds: Vec<bool> = parts.iter().map(|p| p.db_msg.pinned).collect();
        let webhook_ids: Vec<Option<i64>> = parts
            .iter()
            .map(|p| p.db_msg.webhook_id.map(|v| v as i64))
            .collect();
        let kinds: Vec<i64> = parts
            .iter()
            .map(|p| p.db_msg.kind.to_discriminant())
            .collect();
        let kind_raws: Vec<Option<i64>> = parts
            .iter()
            .map(|p| p.db_msg.kind_raw.map(|v| v as i64))
            .collect();
        let application_ids: Vec<Option<i64>> = parts
            .iter()
            .map(|p| p.db_msg.application_id.map(|v| v as i64))
            .collect();
        let flagses: Vec<Option<i64>> = parts
            .iter()
            .map(|p| p.db_msg.flags.map(|v| v as i64))
            .collect();
        let referenced_ids: Vec<Option<i64>> = parts
            .iter()
            .map(|p| p.db_msg.referenced_message_id.map(|v| v as i64))
            .collect();
        let role_ids_jsons: Vec<String> = parts
            .iter()
            .map(|p| {
                serde_json::to_string(&p.db_msg.mention_role_ids)
                    .unwrap_or_else(|_| "[]".to_string())
            })
            .collect();
        let embeds_jsons: Vec<Option<&str>> = parts
            .iter()
            .map(|p| p.db_msg.embeds_json.as_deref())
            .collect();
        let components_jsons: Vec<Option<&str>> = parts
            .iter()
            .map(|p| p.db_msg.components_json.as_deref())
            .collect();
        let poll_jsons: Vec<Option<&str>> = parts
            .iter()
            .map(|p| p.db_msg.poll_json.as_deref())
            .collect();
        let nonce_jsons: Vec<Option<&str>> = parts
            .iter()
            .map(|p| p.db_msg.nonce_json.as_deref())
            .collect();

        sqlx::query(
            "INSERT INTO messages (
                id, channel_id, guild_id, author_id, content,
                timestamp_ms, edited_timestamp_ms,
                tts, mention_everyone, pinned,
                webhook_id, kind, kind_raw, application_id, flags,
                referenced_message_id, mention_role_ids,
                embeds_json, components_json, poll_json, nonce_json
            )
            SELECT * FROM UNNEST(
                $1::bigint[], $2::bigint[], $3::bigint[], $4::bigint[], $5::text[],
                $6::bigint[], $7::bigint[],
                $8::bool[], $9::bool[], $10::bool[],
                $11::bigint[], $12::int[], $13::bigint[], $14::bigint[], $15::bigint[],
                $16::bigint[], $17::text[],
                $18::text[], $19::text[], $20::text[], $21::text[]
            )
            ON CONFLICT (id) DO NOTHING",
        )
        .bind(&ids)
        .bind(&channel_ids)
        .bind(&guild_ids)
        .bind(&author_ids)
        .bind(&contents)
        .bind(&timestamps)
        .bind(&edited_timestamps)
        .bind(&ttses)
        .bind(&mention_everyones)
        .bind(&pinneds)
        .bind(&webhook_ids)
        .bind(&kinds)
        .bind(&kind_raws)
        .bind(&application_ids)
        .bind(&flagses)
        .bind(&referenced_ids)
        .bind(&role_ids_jsons)
        .bind(&embeds_jsons)
        .bind(&components_jsons)
        .bind(&poll_jsons)
        .bind(&nonce_jsons)
        .execute(&mut *tx)
        .await
        .wrap_err("batch insert messages")?;
    }

    // 3. Attachments — one multi-row insert across all messages.
    let all_attachments: Vec<&model::Attachment> =
        parts.iter().flat_map(|p| p.attachments.iter()).collect();
    if !all_attachments.is_empty() {
        let ids: Vec<i64> = all_attachments.iter().map(|a| a.id as i64).collect();
        let message_ids: Vec<i64> = all_attachments
            .iter()
            .map(|a| a.message_id as i64)
            .collect();
        let filenames: Vec<&str> = all_attachments
            .iter()
            .map(|a| a.filename.as_str())
            .collect();
        let descriptions: Vec<Option<&str>> = all_attachments
            .iter()
            .map(|a| a.description.as_deref())
            .collect();
        let content_types: Vec<Option<&str>> = all_attachments
            .iter()
            .map(|a| a.content_type.as_deref())
            .collect();
        let sizes: Vec<i64> = all_attachments.iter().map(|a| a.size as i64).collect();
        let urls: Vec<&str> = all_attachments.iter().map(|a| a.url.as_str()).collect();
        let proxy_urls: Vec<&str> = all_attachments
            .iter()
            .map(|a| a.proxy_url.as_str())
            .collect();
        let heights: Vec<Option<i32>> = all_attachments
            .iter()
            .map(|a| a.height.map(|v| v as i32))
            .collect();
        let widths: Vec<Option<i32>> = all_attachments
            .iter()
            .map(|a| a.width.map(|v| v as i32))
            .collect();
        let ephemerals: Vec<Option<bool>> = all_attachments.iter().map(|a| a.ephemeral).collect();
        let duration_secs: Vec<Option<f32>> =
            all_attachments.iter().map(|a| a.duration_secs).collect();
        let waveforms: Vec<Option<&str>> = all_attachments
            .iter()
            .map(|a| a.waveform.as_deref())
            .collect();
        let flagses: Vec<Option<i64>> = all_attachments
            .iter()
            .map(|a| a.flags.map(|v| v as i64))
            .collect();

        sqlx::query(
            "INSERT INTO attachments (
                id, message_id, filename, description, content_type,
                size, url, proxy_url, height, width,
                ephemeral, duration_secs, waveform, flags
            )
            SELECT * FROM UNNEST(
                $1::bigint[], $2::bigint[], $3::text[], $4::text[], $5::text[],
                $6::bigint[], $7::text[], $8::text[], $9::int[], $10::int[],
                $11::bool[], $12::float4[], $13::text[], $14::bigint[]
            )
            ON CONFLICT (id) DO NOTHING",
        )
        .bind(&ids)
        .bind(&message_ids)
        .bind(&filenames)
        .bind(&descriptions)
        .bind(&content_types)
        .bind(&sizes)
        .bind(&urls)
        .bind(&proxy_urls)
        .bind(&heights)
        .bind(&widths)
        .bind(&ephemerals)
        .bind(&duration_secs)
        .bind(&waveforms)
        .bind(&flagses)
        .execute(&mut *tx)
        .await
        .wrap_err("batch insert attachments")?;
    }

    // 4. Reactions — clear old rows for every message in the batch, then
    //    bulk-insert current ones. Same replace-not-accumulate semantics as
    //    `save`, just batched.
    let message_ids: Vec<i64> = parts.iter().map(|p| p.db_msg.id as i64).collect();
    sqlx::query("DELETE FROM reactions WHERE message_id = ANY($1)")
        .bind(&message_ids)
        .execute(&mut *tx)
        .await
        .wrap_err("batch clear old reactions")?;

    let all_reactions: Vec<&model::Reaction> =
        parts.iter().flat_map(|p| p.reactions.iter()).collect();
    if !all_reactions.is_empty() {
        let r_message_ids: Vec<i64> = all_reactions.iter().map(|r| r.message_id as i64).collect();
        let counts: Vec<i32> = all_reactions.iter().map(|r| r.count as i32).collect();
        let mes: Vec<bool> = all_reactions.iter().map(|r| r.me).collect();
        let emoji_ids: Vec<Option<i64>> = all_reactions
            .iter()
            .map(|r| r.emoji.id.map(|v| v as i64))
            .collect();
        let emoji_names: Vec<Option<&str>> = all_reactions
            .iter()
            .map(|r| r.emoji.name.as_deref())
            .collect();
        let emoji_animateds: Vec<Option<bool>> =
            all_reactions.iter().map(|r| r.emoji.animated).collect();

        sqlx::query(
            "INSERT INTO reactions (message_id, count, me, emoji_id, emoji_name, emoji_animated)
             SELECT * FROM UNNEST($1::bigint[], $2::int[], $3::bool[], $4::bigint[], $5::text[], $6::bool[])",
        )
        .bind(&r_message_ids)
        .bind(&counts)
        .bind(&mes)
        .bind(&emoji_ids)
        .bind(&emoji_names)
        .bind(&emoji_animateds)
        .execute(&mut *tx)
        .await
        .wrap_err("batch insert reactions")?;
    }

    // 5. Mentions — same clear-then-bulk-insert pattern.
    sqlx::query("DELETE FROM message_mentions WHERE message_id = ANY($1)")
        .bind(&message_ids)
        .execute(&mut *tx)
        .await
        .wrap_err("batch clear old mentions")?;

    let mention_pairs: Vec<(i64, i64)> = parts
        .iter()
        .flat_map(|p| {
            p.mention_user_ids
                .iter()
                .map(move |uid| (p.db_msg.id as i64, *uid as i64))
        })
        .collect();
    if !mention_pairs.is_empty() {
        let m_message_ids: Vec<i64> = mention_pairs.iter().map(|(m, _)| *m).collect();
        let user_ids: Vec<i64> = mention_pairs.iter().map(|(_, u)| *u).collect();

        sqlx::query(
            "INSERT INTO message_mentions (message_id, user_id)
             SELECT * FROM UNNEST($1::bigint[], $2::bigint[])",
        )
        .bind(&m_message_ids)
        .bind(&user_ids)
        .execute(&mut *tx)
        .await
        .wrap_err("batch insert mentions")?;
    }

    // 6. Sticker items.
    let all_stickers: Vec<&model::StickerItem> =
        parts.iter().flat_map(|p| p.sticker_items.iter()).collect();
    if !all_stickers.is_empty() {
        let ids: Vec<i64> = all_stickers.iter().map(|s| s.id as i64).collect();
        let s_message_ids: Vec<i64> = all_stickers.iter().map(|s| s.message_id as i64).collect();
        let names: Vec<&str> = all_stickers.iter().map(|s| s.name.as_str()).collect();
        let format_types: Vec<i32> = all_stickers.iter().map(|s| s.format_type as i32).collect();

        sqlx::query(
            "INSERT INTO sticker_items (id, message_id, name, format_type)
             SELECT * FROM UNNEST($1::bigint[], $2::bigint[], $3::text[], $4::int[])
             ON CONFLICT (id) DO NOTHING",
        )
        .bind(&ids)
        .bind(&s_message_ids)
        .bind(&names)
        .bind(&format_types)
        .execute(&mut *tx)
        .await
        .wrap_err("batch insert sticker_items")?;
    }

    tx.commit().await.wrap_err("commit batch transaction")?;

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

/// Batched equivalent of calling `load_message` once per id. Instead of N
/// round trips per child table (attachments/reactions/mentions/stickers/
/// authors), each child table is fetched once with `WHERE message_id =
/// ANY($1)` and grouped in memory. Referenced messages (replies) are also
/// batch-loaded one level deep rather than recursed into individually.
///
/// Total round trips: 1 (messages) + 1 (authors, incl. referenced-msg
/// authors) + 4 (attachments/reactions/mentions/stickers) + 1 (referenced
/// messages' own rows) + up to 4 more for the referenced messages' own
/// children = ~11 fixed queries, regardless of how many message ids are
/// passed in. Compare to `6 * N` (or more, with reply chains) for calling
/// `load_message` in a loop.
pub async fn load_messages_batch(
    pool: &PgPool,
    message_ids: &[u64],
) -> eyre::Result<Vec<discord::Message>> {
    if message_ids.is_empty() {
        return Ok(Vec::new());
    }
    let ids: Vec<i64> = message_ids.iter().map(|&id| id as i64).collect();

    // 1. Message rows
    let msg_rows = sqlx::query(
        "SELECT id, channel_id, guild_id, author_id, content,
                timestamp_ms, edited_timestamp_ms,
                tts, mention_everyone, pinned,
                webhook_id, kind, kind_raw, application_id, flags,
                referenced_message_id, mention_role_ids,
                embeds_json, components_json, poll_json, nonce_json
         FROM messages WHERE id = ANY($1)",
    )
    .bind(&ids)
    .fetch_all(pool)
    .await
    .wrap_err("batch load messages")?;

    let messages: Vec<model::Message> = msg_rows
        .iter()
        .map(row_to_message)
        .collect::<eyre::Result<_>>()?;

    if messages.is_empty() {
        return Ok(Vec::new());
    }

    // Referenced message ids (one level of replies), loaded as their own
    // batch rather than recursing message-by-message.
    let ref_ids: Vec<i64> = messages
        .iter()
        .filter_map(|m| m.referenced_message_id)
        .map(|v| v as i64)
        .collect();

    let ref_rows = if ref_ids.is_empty() {
        Vec::new()
    } else {
        sqlx::query(
            "SELECT id, channel_id, guild_id, author_id, content,
                    timestamp_ms, edited_timestamp_ms,
                    tts, mention_everyone, pinned,
                    webhook_id, kind, kind_raw, application_id, flags,
                    referenced_message_id, mention_role_ids,
                    embeds_json, components_json, poll_json, nonce_json
             FROM messages WHERE id = ANY($1)",
        )
        .bind(&ref_ids)
        .fetch_all(pool)
        .await
        .wrap_err("batch load referenced messages")?
    };
    let ref_messages: Vec<model::Message> = ref_rows
        .iter()
        .map(row_to_message)
        .collect::<eyre::Result<_>>()?;

    // All ids we need children/authors for: primary set + referenced set.
    let mut all_ids = ids.clone();
    all_ids.extend(ref_messages.iter().map(|m| m.id as i64));

    // 2. Authors (primary authors + referenced-message authors), one query.
    let mut author_ids: Vec<i64> = messages
        .iter()
        .chain(ref_messages.iter())
        .map(|m| m.author_id as i64)
        .collect();
    author_ids.sort_unstable();
    author_ids.dedup();

    // 3. Attachments, reactions, mentions, stickers, and authors —
    //    run these in parallel as they only depend on message/ref IDs.
    let authors_fut = sqlx::query(
        "SELECT id, username, discriminator, global_name, avatar, bot, system, public_flags
         FROM users WHERE id = ANY($1)",
    )
    .bind(&author_ids)
    .fetch_all(pool);

    let attach_fut = sqlx::query(
        "SELECT id, message_id, filename, description, content_type,
                size, url, proxy_url, height, width,
                ephemeral, duration_secs, waveform, flags
         FROM attachments WHERE message_id = ANY($1)",
    )
    .bind(&all_ids)
    .fetch_all(pool);

    let reaction_fut = sqlx::query(
        "SELECT id, message_id, count, me, emoji_id, emoji_name, emoji_animated
         FROM reactions WHERE message_id = ANY($1)",
    )
    .bind(&all_ids)
    .fetch_all(pool);

    let mention_fut = sqlx::query(
        "SELECT mm.message_id, u.id, u.username, u.discriminator, u.global_name,
                u.avatar, u.bot, u.system, u.public_flags
         FROM message_mentions mm
         JOIN users u ON u.id = mm.user_id
         WHERE mm.message_id = ANY($1)",
    )
    .bind(&all_ids)
    .fetch_all(pool);

    let sticker_fut = sqlx::query(
        "SELECT id, message_id, name, format_type
         FROM sticker_items WHERE message_id = ANY($1)",
    )
    .bind(&all_ids)
    .fetch_all(pool);

    let (author_rows, attach_rows, reaction_rows, mention_rows, sticker_rows) = futures::try_join!(
        authors_fut,
        attach_fut,
        reaction_fut,
        mention_fut,
        sticker_fut
    )
    .wrap_err("batch load related data")?;

    let authors: std::collections::HashMap<u64, model::User> = author_rows
        .iter()
        .map(row_to_user)
        .collect::<eyre::Result<Vec<_>>>()?
        .into_iter()
        .map(|u| (u.id, u))
        .collect();

    let mut attachments_by_msg: std::collections::HashMap<u64, Vec<model::Attachment>> =
        std::collections::HashMap::new();
    for row in &attach_rows {
        let a = row_to_attachment(row)?;
        attachments_by_msg.entry(a.message_id).or_default().push(a);
    }

    let mut reactions_by_msg: std::collections::HashMap<u64, Vec<model::Reaction>> =
        std::collections::HashMap::new();
    for row in &reaction_rows {
        let r = row_to_reaction(row)?;
        reactions_by_msg.entry(r.message_id).or_default().push(r);
    }

    let mut mentions_by_msg: std::collections::HashMap<u64, Vec<model::User>> =
        std::collections::HashMap::new();
    for row in &mention_rows {
        let msg_id = row.try_get::<i64, _>("message_id")? as u64;
        let u = row_to_user(row)?;
        mentions_by_msg.entry(msg_id).or_default().push(u);
    }

    let mut stickers_by_msg: std::collections::HashMap<u64, Vec<model::StickerItem>> =
        std::collections::HashMap::new();
    for row in &sticker_rows {
        let s = row_to_sticker(row)?;
        stickers_by_msg.entry(s.message_id).or_default().push(s);
    }

    // Assemble referenced messages first (only one level deep — a reply's
    // reply-of-a-reply is not expanded further, same tradeoff you'd want to
    // make explicitly rather than let recursion runaway across a big batch).
    let ref_by_id: std::collections::HashMap<u64, discord::Message> = ref_messages
        .into_iter()
        .map(|m| {
            let author = authors.get(&m.author_id).cloned().ok_or_else(|| {
                eyre::eyre!("author {} not found for message {}", m.author_id, m.id)
            })?;
            let id = m.id;
            let discord_msg = discord::Message::from(IntoDiscordMessage {
                message: m,
                author,
                attachments: attachments_by_msg.remove(&id).unwrap_or_default(),
                reactions: reactions_by_msg.remove(&id).unwrap_or_default(),
                mention_users: mentions_by_msg.remove(&id).unwrap_or_default(),
                sticker_items: stickers_by_msg.remove(&id).unwrap_or_default(),
                referenced_message: None,
            });
            Ok((id, discord_msg))
        })
        .collect::<eyre::Result<_>>()?;

    let mut result = Vec::with_capacity(messages.len());
    for m in messages {
        let author = authors
            .get(&m.author_id)
            .cloned()
            .ok_or_else(|| eyre::eyre!("author {} not found for message {}", m.author_id, m.id))?;
        let id = m.id;
        let referenced_message = m
            .referenced_message_id
            .and_then(|rid| ref_by_id.get(&rid).cloned())
            .map(Box::new);

        result.push(discord::Message::from(IntoDiscordMessage {
            message: m,
            author,
            attachments: attachments_by_msg.remove(&id).unwrap_or_default(),
            reactions: reactions_by_msg.remove(&id).unwrap_or_default(),
            mention_users: mentions_by_msg.remove(&id).unwrap_or_default(),
            sticker_items: stickers_by_msg.remove(&id).unwrap_or_default(),
            referenced_message,
        }));
    }

    Ok(result)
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

    let by_id = load_messages_batch(pool, &ids).await?;

    // load_messages_batch doesn't guarantee result order matches input
    // order (it's grouped via a HashMap-free single pass over the `messages`
    // rows, whose order isn't guaranteed by `id = ANY($1)` either) — so
    // rebuild the DESC-by-id order the query above asked for.
    let mut ordered: std::collections::HashMap<u64, discord::Message> =
        by_id.into_iter().map(|m| (m.id.0, m)).collect();
    let result = ids
        .into_iter()
        .filter_map(|id| ordered.remove(&id))
        .collect();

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

/// Walks the reply chain starting at `msg_id` in a single round trip using a
/// recursive CTE, instead of one query per hop. `depth` tracks hop distance
/// from the starting message so the final `ORDER BY` can restore the same
/// root-to-leaf... actually starting-message-outward order the old
/// query-per-hop loop produced (starting message first, then each
/// successively older ancestor).
///
/// A `LIMIT` on `max_depth` guards against pathological/cyclic reference data
/// turning this into a runaway query — the old loop had no such bound either,
/// but a single unbounded recursive query is a worse failure mode than an
/// unbounded loop of round trips, so this adds one.
pub async fn get_msg_chain(pool: &PgPool, msg_id: i64) -> eyre::Result<Vec<RawMessage>> {
    get_msg_chain_bounded(pool, msg_id, 1000).await
}

pub async fn get_msg_chain_bounded(
    pool: &PgPool,
    msg_id: i64,
    max_depth: i64,
) -> eyre::Result<Vec<RawMessage>> {
    let sql = format!(
        "WITH RECURSIVE chain AS (
            SELECT {MSG_COLS}, 0 AS depth
            FROM messages
            WHERE id = $1

            UNION ALL

            SELECT m.id, m.channel_id, m.guild_id, m.author_id, m.content,
                   m.timestamp_ms, m.edited_timestamp_ms, m.tts, m.mention_everyone,
                   m.pinned, m.webhook_id, m.kind, m.kind_raw, m.application_id,
                   m.flags, m.referenced_message_id, m.mention_role_ids,
                   m.embeds_json, m.components_json, m.poll_json, m.nonce_json,
                   chain.depth + 1
            FROM messages m
            JOIN chain ON m.id = chain.referenced_message_id
            WHERE chain.depth < $2
        )
        SELECT {MSG_COLS} FROM chain ORDER BY depth ASC"
    );

    let chain: Vec<RawMessage> = sqlx::query_as(sqlx::AssertSqlSafe(sql))
        .bind(msg_id)
        .bind(max_depth)
        .fetch_all(pool)
        .await
        .wrap_err("get_msg_chain recursive query")?;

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
         ) AND m.content IS NOT NULL
           AND m.content <> '' LIMIT $1"
    ));

    let rows = sqlx::query(sql).bind(limit as i64).fetch_all(pool).await?;

    let ids: Vec<u64> = rows
        .iter()
        .map(|row| row.try_get::<i64, _>(0).map(|v| v as u64))
        .collect::<Result<_, _>>()?;

    load_messages_batch(pool, &ids).await
}

pub async fn get_unembedded_total(pool: &PgPool, table: &str) -> eyre::Result<u64> {
    // TODO: Replace this with prepared statements
    tracing::trace!("getting unembedded total from table {table}");
    let sql = sqlx::AssertSqlSafe(format!(
        "SELECT COUNT(*)
         FROM messages m
         WHERE NOT EXISTS (
           SELECT 1 FROM {table} me WHERE me.message_id = m.id
         ) AND m.content IS NOT NULL
           AND m.content <> ''"
    ));

    let count: i64 = sqlx::query_scalar(sql).fetch_one(pool).await?;
    Ok(count as u64)
}

#[derive(Debug, Clone, sqlx::FromRow)]
pub struct ChainRow {
    #[sqlx(flatten)]
    pub msg: RawMessage,
    pub root_id: i64,
    pub depth: i32,
}

pub async fn get_msg_chain_batch(
    pool: &PgPool,
    requests: &[(i64, i64)], // (channel_id, msg_id)
    max_depth: i64,
) -> eyre::Result<std::collections::HashMap<i64, (Option<RawMessage>, Vec<RawMessage>)>> {
    let msg_ids: Vec<i64> = requests.iter().map(|(_, id)| *id).collect();
    let channel_ids: Vec<i64> = requests.iter().map(|(c, _)| *c).collect();

    let sql = format!(
        "WITH RECURSIVE chain AS (
            SELECT {MSG_COLS}, id AS root_id, 0 AS depth
            FROM messages
            WHERE id = ANY($1::bigint[])
            UNION ALL
            SELECT m.id, m.channel_id, m.guild_id, m.author_id, m.content,
                   m.timestamp_ms, m.edited_timestamp_ms, m.tts, m.mention_everyone,
                   m.pinned, m.webhook_id, m.kind, m.kind_raw, m.application_id,
                   m.flags, m.referenced_message_id, m.mention_role_ids,
                   m.embeds_json, m.components_json, m.poll_json, m.nonce_json,
                   chain.root_id, chain.depth + 1
            FROM messages m
            JOIN chain ON m.id = chain.referenced_message_id
            WHERE chain.depth < $2
        ),
        prevs AS (
            SELECT v.root_id, p.*
            FROM UNNEST($1::bigint[], $3::bigint[]) AS v(root_id, channel_id)
            JOIN LATERAL (
                SELECT {MSG_COLS}
                FROM messages
                WHERE channel_id = v.channel_id AND id < v.root_id
                ORDER BY id DESC
                LIMIT 1
            ) p ON true
        )
        SELECT {MSG_COLS}, root_id, depth FROM chain
        UNION ALL
        SELECT {MSG_COLS}, root_id, -1 AS depth FROM prevs
        ORDER BY root_id, depth ASC"
    );

    let rows: Vec<ChainRow> = sqlx::query_as(sqlx::AssertSqlSafe(sql))
        .bind(&msg_ids)
        .bind(max_depth)
        .bind(&channel_ids)
        .fetch_all(pool)
        .await
        .wrap_err("get_msg_chain_batch recursive query")?;

    let mut out: std::collections::HashMap<i64, (Option<RawMessage>, Vec<RawMessage>)> =
        std::collections::HashMap::new();
    for row in rows {
        let entry = out.entry(row.root_id).or_default();
        if row.depth == -1 {
            entry.0 = Some(row.msg);
        } else {
            entry.1.push(row.msg);
        }
    }
    Ok(out)
}
