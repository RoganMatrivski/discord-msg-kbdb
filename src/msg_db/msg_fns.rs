use eyre::Context;
use sqlx::{PgPool, Row};

use crate::msg_db::{model, to_discord::IntoDiscordMessage};

/// Saves multiple Discord messages, and all their child rows, in a single
/// round trip to Postgres.
///
/// ## Shape change from the single-message version
/// Every message-level column (content, timestamp, etc.) becomes a
/// per-message array instead of a scalar. Every child table's rows
/// (attachments, reactions, mentions, stickers) are flattened across *all*
/// input messages into one set of arrays — there's no way to "group" child
/// rows by parent within a single UNNEST, so each child row carries its own
/// `message_id` alongside its other columns, same as before, just now
/// spanning multiple parents instead of one.
///
/// ## Reactions / mentions delete step
/// Previously `WHERE message_id = $1` (one message). Now
/// `WHERE message_id = ANY($1::bigint[])` (delete old rows for every
/// message in this batch, then reinsert the current set for all of them).
/// This is still correct for re-saves: only messages present in this batch
/// have their reactions/mentions touched.
///
/// ## Empty batch
/// If `messages` is empty, every array is empty and the whole statement is
/// a no-op — still fine to call, just wasteful; consider an early return if
/// that's a realistic case in the hot loop.
pub async fn save_batch(pool: &PgPool, messages: Vec<discord::Message>) -> eyre::Result<()> {
    let n = messages.len();

    // Flattened child collections, each row tagged with its parent message_id.
    let mut all_users: std::collections::HashMap<u64, model::User> =
        std::collections::HashMap::new();
    let mut attachments: Vec<model::Attachment> = Vec::new();
    let mut reactions: Vec<model::Reaction> = Vec::new();
    let mut mentions: Vec<(u64, u64)> = Vec::new(); // (message_id, user_id)
    let mut sticker_items: Vec<model::StickerItem> = Vec::new();

    // Per-message column vectors, built up as we consume each message.
    let mut msg_ids: Vec<i64> = Vec::with_capacity(n);
    let mut channel_ids: Vec<i64> = Vec::with_capacity(n);
    let mut guild_ids: Vec<Option<i64>> = Vec::with_capacity(n);
    let mut author_ids: Vec<i64> = Vec::with_capacity(n);
    let mut contents: Vec<String> = Vec::with_capacity(n);
    let mut timestamps: Vec<i64> = Vec::with_capacity(n);
    let mut edited_timestamps: Vec<Option<i64>> = Vec::with_capacity(n);
    let mut ttses: Vec<bool> = Vec::with_capacity(n);
    let mut mention_everyones: Vec<bool> = Vec::with_capacity(n);
    let mut pinneds: Vec<bool> = Vec::with_capacity(n);
    let mut webhook_ids: Vec<Option<i64>> = Vec::with_capacity(n);
    let mut kinds: Vec<i64> = Vec::with_capacity(n);
    let mut kind_raws: Vec<Option<i64>> = Vec::with_capacity(n);
    let mut application_ids: Vec<Option<i64>> = Vec::with_capacity(n);
    let mut flagses: Vec<Option<i64>> = Vec::with_capacity(n);
    let mut referenced_ids: Vec<Option<i64>> = Vec::with_capacity(n);
    let mut role_ids_jsons: Vec<String> = Vec::with_capacity(n);
    let mut embeds_jsons: Vec<Option<String>> = Vec::with_capacity(n);
    let mut components_jsons: Vec<Option<String>> = Vec::with_capacity(n);
    let mut poll_jsons: Vec<Option<String>> = Vec::with_capacity(n);
    let mut nonce_jsons: Vec<Option<String>> = Vec::with_capacity(n);

    for msg in messages {
        let message_id = msg.id.0;

        all_users.insert(msg.author.id.0, model::User::from(msg.author.clone()));
        for u in &msg.mentions {
            all_users.insert(u.id.0, model::User::from(u.clone()));
        }

        attachments.extend(
            msg.attachments
                .iter()
                .cloned()
                .map(|a| model::Attachment::from_discord(a, message_id)),
        );
        reactions.extend(
            msg.reactions
                .iter()
                .cloned()
                .map(|r| model::Reaction::from_discord(r, message_id)),
        );
        mentions.extend(msg.mentions.iter().map(|u| (message_id, u.id.0)));
        sticker_items.extend(
            msg.sticker_items
                .iter()
                .cloned()
                .map(|s| model::StickerItem::from_discord(s, message_id)),
        );

        let role_ids_json =
            serde_json::to_string(&msg.mention_roles).unwrap_or_else(|_| "[]".into());
        let db_msg = model::Message::from(msg);

        msg_ids.push(db_msg.id as i64);
        channel_ids.push(db_msg.channel_id as i64);
        guild_ids.push(db_msg.guild_id.map(|v| v as i64));
        author_ids.push(db_msg.author_id as i64);
        contents.push(db_msg.content);
        timestamps.push(db_msg.timestamp_ms);
        edited_timestamps.push(db_msg.edited_timestamp_ms);
        ttses.push(db_msg.tts);
        mention_everyones.push(db_msg.mention_everyone);
        pinneds.push(db_msg.pinned);
        webhook_ids.push(db_msg.webhook_id.map(|v| v as i64));
        kinds.push(db_msg.kind.to_discriminant());
        kind_raws.push(db_msg.kind_raw.map(|v| v as i64));
        application_ids.push(db_msg.application_id.map(|v| v as i64));
        flagses.push(db_msg.flags.map(|v| v as i64));
        referenced_ids.push(db_msg.referenced_message_id.map(|v| v as i64));
        role_ids_jsons.push(role_ids_json);
        embeds_jsons.push(db_msg.embeds_json);
        components_jsons.push(db_msg.components_json);
        poll_jsons.push(db_msg.poll_json);
        nonce_jsons.push(db_msg.nonce_json);
    }

    // ---- users (deduped across the whole batch) ----
    let users: Vec<_> = all_users.into_values().collect();
    let u_ids: Vec<i64> = users.iter().map(|u| u.id as i64).collect();
    let u_names: Vec<&str> = users.iter().map(|u| u.username.as_str()).collect();
    let u_avatars: Vec<Option<&str>> = users.iter().map(|u| u.avatar.as_deref()).collect();
    let u_bots: Vec<bool> = users.iter().map(|u| u.bot).collect();

    // ---- attachments (flattened) ----
    let a_ids: Vec<i64> = attachments.iter().map(|a| a.id as i64).collect();
    let a_msg_ids: Vec<i64> = attachments.iter().map(|a| a.message_id as i64).collect();
    let a_filenames: Vec<&str> = attachments.iter().map(|a| a.filename.as_str()).collect();
    let a_descriptions: Vec<Option<&str>> = attachments
        .iter()
        .map(|a| a.description.as_deref())
        .collect();
    let a_content_types: Vec<Option<&str>> = attachments
        .iter()
        .map(|a| a.content_type.as_deref())
        .collect();
    let a_sizes: Vec<i64> = attachments.iter().map(|a| a.size as i64).collect();
    let a_urls: Vec<&str> = attachments.iter().map(|a| a.url.as_str()).collect();
    let a_proxy_urls: Vec<&str> = attachments.iter().map(|a| a.proxy_url.as_str()).collect();
    let a_heights: Vec<Option<i32>> = attachments
        .iter()
        .map(|a| a.height.map(|v| v as i32))
        .collect();
    let a_widths: Vec<Option<i32>> = attachments
        .iter()
        .map(|a| a.width.map(|v| v as i32))
        .collect();
    let a_ephemeral: Vec<Option<bool>> = attachments.iter().map(|a| a.ephemeral).collect();
    let a_durations: Vec<Option<f32>> = attachments.iter().map(|a| a.duration_secs).collect();
    let a_waveforms: Vec<Option<&str>> =
        attachments.iter().map(|a| a.waveform.as_deref()).collect();
    let a_flags: Vec<Option<i64>> = attachments
        .iter()
        .map(|a| a.flags.map(|v| v as i64))
        .collect();

    // ---- reactions (flattened) ----
    let r_msg_ids: Vec<i64> = reactions.iter().map(|r| r.message_id as i64).collect();
    let r_counts: Vec<i32> = reactions.iter().map(|r| r.count as i32).collect();
    let r_mes: Vec<bool> = reactions.iter().map(|r| r.me).collect();
    let r_emoji_ids: Vec<Option<i64>> = reactions
        .iter()
        .map(|r| r.emoji.id.map(|v| v as i64))
        .collect();
    let r_emoji_names: Vec<Option<&str>> =
        reactions.iter().map(|r| r.emoji.name.as_deref()).collect();
    let r_emoji_animated: Vec<Option<bool>> = reactions.iter().map(|r| r.emoji.animated).collect();

    // ---- mentions (flattened) ----
    let m_msg_ids: Vec<i64> = mentions.iter().map(|(mid, _)| *mid as i64).collect();
    let m_user_ids: Vec<i64> = mentions.iter().map(|(_, uid)| *uid as i64).collect();

    // ---- sticker items (flattened) ----
    let s_ids: Vec<i64> = sticker_items.iter().map(|s| s.id as i64).collect();
    let s_msg_ids: Vec<i64> = sticker_items.iter().map(|s| s.message_id as i64).collect();
    let s_names: Vec<&str> = sticker_items.iter().map(|s| s.name.as_str()).collect();
    let s_format_types: Vec<i32> = sticker_items.iter().map(|s| s.format_type as i32).collect();

    sqlx::query(SAVE_MESSAGES_BATCH_SQL)
        // users
        .bind(u_ids)
        .bind(u_names)
        .bind(u_avatars)
        .bind(u_bots)
        // messages (all arrays, length n)
        .bind(msg_ids.clone())
        .bind(channel_ids)
        .bind(guild_ids)
        .bind(author_ids)
        .bind(contents)
        .bind(timestamps)
        .bind(edited_timestamps)
        .bind(ttses)
        .bind(mention_everyones)
        .bind(pinneds)
        .bind(webhook_ids)
        .bind(kinds)
        .bind(kind_raws)
        .bind(application_ids)
        .bind(flagses)
        .bind(referenced_ids)
        .bind(role_ids_jsons)
        .bind(embeds_jsons)
        .bind(components_jsons)
        .bind(poll_jsons)
        .bind(nonce_jsons)
        // attachments
        .bind(a_ids)
        .bind(a_msg_ids)
        .bind(a_filenames)
        .bind(a_descriptions)
        .bind(a_content_types)
        .bind(a_sizes)
        .bind(a_urls)
        .bind(a_proxy_urls)
        .bind(a_heights)
        .bind(a_widths)
        .bind(a_ephemeral)
        .bind(a_durations)
        .bind(a_waveforms)
        .bind(a_flags)
        // reactions: delete-key array (all message ids in batch) + reinsert values
        .bind(msg_ids.clone())
        .bind(r_msg_ids)
        .bind(r_counts)
        .bind(r_mes)
        .bind(r_emoji_ids)
        .bind(r_emoji_names)
        .bind(r_emoji_animated)
        // mentions: delete-key array + reinsert values
        .bind(msg_ids.clone())
        .bind(m_msg_ids)
        .bind(m_user_ids)
        // sticker items
        .bind(s_ids)
        .bind(s_msg_ids)
        .bind(s_names)
        .bind(s_format_types)
        .execute(pool)
        .await
        .wrap_err("save messages batch")?;

    Ok(())
}

const SAVE_MESSAGES_BATCH_SQL: &str = r#"
WITH
  -- 1. Upsert every author + mentioned user across the whole batch, deduped
  --    in Rust before binding (same "cannot affect row a second time" issue
  --    as the single-message version, just across more messages now).
  users_upsert AS (
    INSERT INTO users (id, username, avatar, bot)
    SELECT * FROM UNNEST($1::bigint[], $2::text[], $3::text[], $4::bool[])
    ON CONFLICT (id) DO UPDATE SET
      username = EXCLUDED.username,
      avatar   = EXCLUDED.avatar,
      bot      = EXCLUDED.bot
    RETURNING id
  ),

  -- 2. Insert all messages in the batch, idempotent per id.
  msgs_insert AS (
    INSERT INTO messages (
      id, channel_id, guild_id, author_id, content,
      timestamp_ms, edited_timestamp_ms, tts, mention_everyone, pinned,
      webhook_id, kind, kind_raw, application_id, flags,
      referenced_message_id, mention_role_ids,
      embeds_json, components_json, poll_json, nonce_json
    )
    SELECT * FROM UNNEST(
      $5::bigint[], $6::bigint[], $7::bigint[], $8::bigint[], $9::text[],
      $10::bigint[], $11::bigint[], $12::bool[], $13::bool[], $14::bool[],
      $15::bigint[], $16::int[], $17::bigint[], $18::bigint[], $19::bigint[],
      $20::bigint[], $21::text[],
      $22::text[], $23::text[], $24::text[], $25::text[]
    )
    WHERE (SELECT count(*) FROM users_upsert) >= 0
    ON CONFLICT (id) DO NOTHING
    RETURNING id
  ),

  -- 3. Attachments, flattened across all messages in the batch.
  attachments_insert AS (
    INSERT INTO attachments (
      id, message_id, filename, description, content_type,
      size, url, proxy_url, height, width,
      ephemeral, duration_secs, waveform, flags
    )
    SELECT * FROM UNNEST(
      $26::bigint[], $27::bigint[], $28::text[], $29::text[], $30::text[],
      $31::bigint[], $32::text[], $33::text[], $34::int[], $35::int[],
      $36::bool[], $37::float8[], $38::text[], $39::bigint[]
    )
    WHERE (SELECT count(*) FROM msgs_insert) >= 0
    ON CONFLICT (id) DO NOTHING
    RETURNING id
  ),

  -- 4. Reactions — replace-wholesale, but now per batch: clear old rows for
  --    every message_id in this batch, then reinsert the current set for
  --    all of them. `= ANY(array)` instead of the single-message `= $x`.
  reactions_delete AS (
    DELETE FROM reactions
    WHERE message_id = ANY($40::bigint[])
      AND (SELECT count(*) FROM msgs_insert) >= 0
    RETURNING id
  ),
  reactions_insert AS (
    INSERT INTO reactions (message_id, count, me, emoji_id, emoji_name, emoji_animated)
    SELECT * FROM UNNEST($41::bigint[], $42::int[], $43::bool[], $44::bigint[], $45::text[], $46::bool[])
    WHERE (SELECT count(*) FROM reactions_delete) >= 0
    RETURNING id
  ),

  -- 5. Mentions — same replace-wholesale-per-batch reasoning.
  mentions_delete AS (
    DELETE FROM message_mentions
    WHERE message_id = ANY($47::bigint[])
      AND (SELECT count(*) FROM msgs_insert) >= 0
    RETURNING id
  ),
  mentions_insert AS (
    INSERT INTO message_mentions (message_id, user_id)
    SELECT * FROM UNNEST($48::bigint[], $49::bigint[])
    WHERE (SELECT count(*) FROM mentions_delete) >= 0
    RETURNING id
  )

-- 6. Sticker items, flattened across the batch.
INSERT INTO sticker_items (id, message_id, name, format_type)
SELECT * FROM UNNEST($50::bigint[], $51::bigint[], $52::text[], $53::int[])
WHERE (SELECT count(*) FROM mentions_insert) >= 0
ON CONFLICT (id) DO NOTHING
RETURNING id
"#;

/// Loads multiple Discord messages, with all their child data, in a single
/// round trip.
///
/// Same JSON-bundling idea as `load_message`, but keyed off an array of ids
/// instead of one id, so it returns N rows instead of 1 — one row per
/// message, each row still carrying that message's attachments/reactions/
/// mentions/stickers/author as JSON blobs alongside it.
///
/// Order of the returned Vec is NOT guaranteed to match the input id order
/// (see note below) — if you need to preserve input order, build the
/// output by looking up each id in the returned map/list, not by assuming
/// row i corresponds to message_ids[i].
///
/// Referenced messages (replies) are NOT recursively loaded here, unlike
/// `load_message` — see note below on why that's a deliberate cut, not an
/// oversight.
pub async fn load_messages_batch(
    pool: &PgPool,
    message_ids: &[u64],
) -> eyre::Result<Vec<discord::Message>> {
    if message_ids.is_empty() {
        return Ok(Vec::new());
    }

    let ids: Vec<i64> = message_ids.iter().map(|&id| id as i64).collect();

    let rows = sqlx::query(LOAD_MESSAGES_BATCH_SQL)
        .bind(ids)
        .fetch_all(pool)
        .await
        .wrap_err("load messages batch")?;

    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        // message itself — guaranteed non-null here since this row only
        // exists because messages.id matched the WHERE clause
        let message_json: serde_json::Value = row.try_get("message")?;
        let msg: model::Message =
            serde_json::from_value(message_json).wrap_err("parse message json")?;

        let author_json: Option<serde_json::Value> = row.try_get("author")?;
        let author: model::User = match author_json {
            Some(v) => serde_json::from_value(v).wrap_err("parse author json")?,
            None => eyre::bail!("author {} not found for message {}", msg.author_id, msg.id),
        };

        let attachments: Vec<model::Attachment> = row
            .try_get::<Option<serde_json::Value>, _>("attachments")?
            .map(serde_json::from_value)
            .transpose()
            .wrap_err("parse attachments json")?
            .unwrap_or_default();

        let reactions: Vec<model::Reaction> = row
            .try_get::<Option<serde_json::Value>, _>("reactions")?
            .map(serde_json::from_value)
            .transpose()
            .wrap_err("parse reactions json")?
            .unwrap_or_default();

        let mention_users: Vec<model::User> = row
            .try_get::<Option<serde_json::Value>, _>("mention_users")?
            .map(serde_json::from_value)
            .transpose()
            .wrap_err("parse mention_users json")?
            .unwrap_or_default();

        let sticker_items: Vec<model::StickerItem> = row
            .try_get::<Option<serde_json::Value>, _>("sticker_items")?
            .map(serde_json::from_value)
            .transpose()
            .wrap_err("parse sticker_items json")?
            .unwrap_or_default();

        out.push(discord::Message::from(IntoDiscordMessage {
            message: msg,
            author,
            attachments,
            reactions,
            mention_users,
            sticker_items,
            // batch load intentionally doesn't recurse into replies —
            // see doc comment / note below
            referenced_message: None,
        }));
    }

    Ok(out)
}

const LOAD_MESSAGES_BATCH_SQL: &str = r#"
-- One row per matching message id. Each row's "message" column is that
-- message's own data as a JSON object; the other columns are that same
-- message's children (attachments/reactions/mentions/stickers/author),
-- each correlated by matching message_id back to the outer `messages` row
-- via `m.id` — that's what makes this "batched" rather than N separate
-- single-message queries: one JOIN/subquery pass over all ids at once,
-- Postgres does the correlation, not our Rust loop.
SELECT
  row_to_json(m) AS message,

  (SELECT json_agg(row_to_json(a)) FROM (
    SELECT id, message_id, filename, description, content_type,
           size, url, proxy_url, height, width,
           ephemeral, duration_secs, waveform, flags
    FROM attachments WHERE message_id = m.id
  ) a) AS attachments,

  (SELECT json_agg(row_to_json(r)) FROM (
      SELECT id, message_id, count, me,
             json_build_object('id', emoji_id, 'name', emoji_name, 'animated', emoji_animated) AS emoji
      FROM reactions WHERE message_id = m.id
  ) r) AS reactions,

  (SELECT json_agg(row_to_json(u)) FROM (
    SELECT usr.id, usr.username, usr.discriminator, usr.global_name, usr.avatar,
           usr.bot, usr.system, usr.public_flags
    FROM users usr
    JOIN message_mentions mm ON mm.user_id = usr.id
    WHERE mm.message_id = m.id
  ) u) AS mention_users,

  (SELECT json_agg(row_to_json(s)) FROM (
    SELECT id, message_id, name, format_type
    FROM sticker_items WHERE message_id = m.id
  ) s) AS sticker_items,

  (SELECT row_to_json(au) FROM (
    SELECT usr.id, usr.username, usr.discriminator, usr.global_name, usr.avatar,
           usr.bot, usr.system, usr.public_flags
    FROM users usr
    WHERE usr.id = m.author_id
  ) au) AS author

FROM messages m
WHERE m.id = ANY($1::bigint[])
"#;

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
pub async fn get_msg_chain(
    pool: &PgPool,
    channel_id: i64,
    msg_id: i64,
) -> eyre::Result<Vec<RawMessage>> {
    get_msg_chain_bounded(pool, channel_id, msg_id, 1000).await
}

pub async fn get_msg_chain_bounded(
    pool: &PgPool,
    channel_id: i64,
    msg_id: i64,
    max_depth: i64,
) -> eyre::Result<Vec<RawMessage>> {
    let result = get_msg_chain_batch(pool, &[(channel_id, msg_id)], max_depth).await?;
    Ok(result
        .into_values()
        .next()
        .map(|(_, chain)| chain)
        .unwrap_or_default())
}

pub async fn get_unembedded(
    pool: &PgPool,
    table: &str,
    limit: u64,
) -> eyre::Result<Vec<discord::Message>> {
    let sql = sqlx::AssertSqlSafe(format!(
        "WITH unembedded_ids AS (
            SELECT m.id
            FROM messages m
            WHERE NOT EXISTS (
              SELECT 1 FROM {table} me WHERE me.message_id = m.id
            ) AND m.content IS NOT NULL
              AND m.content <> ''
            LIMIT $1
        )
        SELECT
          row_to_json(m) AS message,
          (SELECT json_agg(row_to_json(a)) FROM (
            SELECT id, message_id, filename, description, content_type,
                   size, url, proxy_url, height, width,
                   ephemeral, duration_secs, waveform, flags
            FROM attachments WHERE message_id = m.id
          ) a) AS attachments,
          (SELECT json_agg(row_to_json(r)) FROM (
              SELECT id, message_id, count, me,
                     json_build_object('id', emoji_id, 'name', emoji_name, 'animated', emoji_animated) AS emoji
              FROM reactions WHERE message_id = m.id
          ) r) AS reactions,
          (SELECT json_agg(row_to_json(u)) FROM (
            SELECT usr.id, usr.username, usr.discriminator, usr.global_name, usr.avatar,
                   usr.bot, usr.system, usr.public_flags
            FROM users usr
            JOIN message_mentions mm ON mm.user_id = usr.id
            WHERE mm.message_id = m.id
          ) u) AS mention_users,
          (SELECT json_agg(row_to_json(s)) FROM (
            SELECT id, message_id, name, format_type
            FROM sticker_items WHERE message_id = m.id
          ) s) AS sticker_items,
          (SELECT row_to_json(au) FROM (
            SELECT usr.id, usr.username, usr.discriminator, usr.global_name, usr.avatar,
                   usr.bot, usr.system, usr.public_flags
            FROM users usr
            WHERE usr.id = m.author_id
          ) au) AS author
        FROM messages m
        WHERE m.id IN (SELECT id FROM unembedded_ids)"
    ));

    let rows = sqlx::query(sql).bind(limit as i64).fetch_all(pool).await?;

    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let message_json: serde_json::Value = row.try_get("message")?;
        let msg: model::Message =
            serde_json::from_value(message_json).wrap_err("parse message json")?;

        let author_json: Option<serde_json::Value> = row.try_get("author")?;
        let author: model::User = match author_json {
            Some(v) => serde_json::from_value(v).wrap_err("parse author json")?,
            None => eyre::bail!("author {} not found for message {}", msg.author_id, msg.id),
        };

        let attachments = row
            .try_get::<Option<serde_json::Value>, _>("attachments")?
            .map(serde_json::from_value)
            .transpose()
            .wrap_err("parse attachments json")?
            .unwrap_or_default();
        let reactions = row
            .try_get::<Option<serde_json::Value>, _>("reactions")?
            .map(serde_json::from_value)
            .transpose()
            .wrap_err("parse reactions json")?
            .unwrap_or_default();
        let mention_users = row
            .try_get::<Option<serde_json::Value>, _>("mention_users")?
            .map(serde_json::from_value)
            .transpose()
            .wrap_err("parse mention_users json")?
            .unwrap_or_default();
        let sticker_items = row
            .try_get::<Option<serde_json::Value>, _>("sticker_items")?
            .map(serde_json::from_value)
            .transpose()
            .wrap_err("parse sticker_items json")?
            .unwrap_or_default();

        out.push(discord::Message::from(IntoDiscordMessage {
            message: msg,
            author,
            attachments,
            reactions,
            mention_users,
            sticker_items,
            referenced_message: None,
        }));
    }
    Ok(out)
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
            SELECT v.target_msg_id AS root_id, p.*
            FROM UNNEST($1::bigint[], $3::bigint[]) AS v(target_msg_id, channel_id)
            JOIN LATERAL (
                SELECT {MSG_COLS}
                FROM messages
                WHERE channel_id = v.channel_id AND id < v.target_msg_id
                ORDER BY id DESC
                LIMIT 1
            ) p ON true
            WHERE EXISTS (SELECT 1 FROM messages WHERE id = v.target_msg_id)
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

pub async fn load_messages_in_channel(
    pool: &PgPool,
    channel_id: u64,
    limit: usize,
) -> eyre::Result<Vec<discord::Message>> {
    let rows = sqlx::query(LOAD_MESSAGES_IN_CHANNEL_SQL)
        .bind(channel_id as i64)
        .bind(limit as i64)
        .fetch_all(pool)
        .await
        .wrap_err("load messages in channel")?;

    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let message_json: serde_json::Value = row.try_get("message")?;
        let msg: model::Message =
            serde_json::from_value(message_json).wrap_err("parse message json")?;

        let author_json: Option<serde_json::Value> = row.try_get("author")?;
        let author: model::User = match author_json {
            Some(v) => serde_json::from_value(v).wrap_err("parse author json")?,
            None => eyre::bail!("author {} not found for message {}", msg.author_id, msg.id),
        };

        let attachments = row
            .try_get::<Option<serde_json::Value>, _>("attachments")?
            .map(serde_json::from_value)
            .transpose()
            .wrap_err("parse attachments json")?
            .unwrap_or_default();
        let reactions = row
            .try_get::<Option<serde_json::Value>, _>("reactions")?
            .map(serde_json::from_value)
            .transpose()
            .wrap_err("parse reactions json")?
            .unwrap_or_default();
        let mention_users = row
            .try_get::<Option<serde_json::Value>, _>("mention_users")?
            .map(serde_json::from_value)
            .transpose()
            .wrap_err("parse mention_users json")?
            .unwrap_or_default();
        let sticker_items = row
            .try_get::<Option<serde_json::Value>, _>("sticker_items")?
            .map(serde_json::from_value)
            .transpose()
            .wrap_err("parse sticker_items json")?
            .unwrap_or_default();

        out.push(discord::Message::from(IntoDiscordMessage {
            message: msg,
            author,
            attachments,
            reactions,
            mention_users,
            sticker_items,
            referenced_message: None,
        }));
    }
    Ok(out)
}

const LOAD_MESSAGES_IN_CHANNEL_SQL: &str = r#"
WITH recent_ids AS (
    SELECT id FROM messages
    WHERE channel_id = $1
    ORDER BY id DESC
    LIMIT $2
)
SELECT
  row_to_json(m) AS message,
  (SELECT json_agg(row_to_json(a)) FROM (
    SELECT id, message_id, filename, description, content_type,
           size, url, proxy_url, height, width,
           ephemeral, duration_secs, waveform, flags
    FROM attachments WHERE message_id = m.id
  ) a) AS attachments,
  (SELECT json_agg(row_to_json(r)) FROM (
      SELECT id, message_id, count, me,
             json_build_object('id', emoji_id, 'name', emoji_name, 'animated', emoji_animated) AS emoji
      FROM reactions WHERE message_id = m.id
  ) r) AS reactions,
  (SELECT json_agg(row_to_json(u)) FROM (
    SELECT usr.id, usr.username, usr.discriminator, usr.global_name, usr.avatar,
           usr.bot, usr.system, usr.public_flags
    FROM users usr
    JOIN message_mentions mm ON mm.user_id = usr.id
    WHERE mm.message_id = m.id
  ) u) AS mention_users,
  (SELECT json_agg(row_to_json(s)) FROM (
    SELECT id, message_id, name, format_type
    FROM sticker_items WHERE message_id = m.id
  ) s) AS sticker_items,
  (SELECT row_to_json(au) FROM (
    SELECT usr.id, usr.username, usr.discriminator, usr.global_name, usr.avatar,
           usr.bot, usr.system, usr.public_flags
    FROM users usr
    WHERE usr.id = m.author_id
  ) au) AS author
FROM messages m
JOIN recent_ids r ON r.id = m.id
ORDER BY m.id DESC
"#;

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
