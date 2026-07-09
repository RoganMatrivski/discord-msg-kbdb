use super::model;
use super::to_discord::IntoDiscordMessage;
use ::discord;
use eyre::Context;
use turso::Connection;

// ── Embedding ────────────────────────────────────────────────────────────────

#[tracing::instrument(skip(conn, vector))]
pub async fn save_message_embedding(
    conn: &Connection,
    message_id: u64,
    model_name: &str,
    vector: Vec<f32>,
) -> eyre::Result<()> {
    let mut bytes = Vec::with_capacity(vector.len() * 4);
    for f in vector {
        bytes.extend_from_slice(&f.to_le_bytes());
    }

    conn.execute(
        "INSERT OR REPLACE INTO message_embeddings (message_id, model_name, vector) VALUES (?1, ?2, ?3)",
        turso::params![message_id as i64, model_name, bytes],
    )
    .await
    .wrap_err("save_message_embedding")?;
    Ok(())
}

pub async fn load_message_embedding(
    conn: &Connection,
    message_id: u64,
) -> eyre::Result<Option<Vec<f32>>> {
    let mut rows = conn
        .query(
            "SELECT vector FROM message_embeddings WHERE message_id = ?1",
            turso::params![message_id as i64],
        )
        .await?;

    if let Some(row) = rows.next().await? {
        let bytes: Vec<u8> = row.get(0)?;
        let vector: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        Ok(Some(vector))
    } else {
        Ok(None)
    }
}

// ── Save ──────────────────────────────────────────────────────────────────────

pub async fn save(conn: &Connection, msg: discord::Message) -> eyre::Result<()> {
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

    // 1. Upsert author + mentioned users (FK must exist before message row)
    upsert_user(conn, &author).await?;
    for u in &mention_users {
        upsert_user(conn, u).await?;
    }

    // 2. Insert message (INSERT OR IGNORE — idempotent)
    let role_ids_json =
        serde_json::to_string(&db_msg.mention_role_ids).unwrap_or_else(|_| "[]".to_string());

    conn.execute(
        "INSERT OR IGNORE INTO messages (
            id, channel_id, guild_id, author_id, content,
            timestamp_ms, edited_timestamp_ms,
            tts, mention_everyone, pinned,
            webhook_id, kind, kind_raw, application_id, flags,
            referenced_message_id, mention_role_ids,
            embeds_json, components_json, poll_json, nonce_json
        ) VALUES (
            ?1,  ?2,  ?3,  ?4,  ?5,
            ?6,  ?7,
            ?8,  ?9,  ?10,
            ?11, ?12, ?13, ?14, ?15,
            ?16, ?17,
            ?18, ?19, ?20, ?21
        )",
        turso::params![
            db_msg.id as i64,
            db_msg.channel_id as i64,
            db_msg.guild_id.map(|v| v as i64),
            db_msg.author_id as i64,
            db_msg.content.as_str(),
            db_msg.timestamp_ms,
            db_msg.edited_timestamp_ms,
            db_msg.tts as i64,
            db_msg.mention_everyone as i64,
            db_msg.pinned as i64,
            db_msg.webhook_id.map(|v| v as i64),
            db_msg.kind.to_discriminant(),
            db_msg.kind_raw.map(|v| v as i64),
            db_msg.application_id.map(|v| v as i64),
            db_msg.flags.map(|v| v as i64),
            db_msg.referenced_message_id.map(|v| v as i64),
            role_ids_json.as_str(),
            db_msg.embeds_json.as_deref(),
            db_msg.components_json.as_deref(),
            db_msg.poll_json.as_deref(),
            db_msg.nonce_json.as_deref(),
        ],
    )
    .await
    .wrap_err("insert message")?;

    // 3. Attachments
    for a in &attachments {
        conn.execute(
            "INSERT OR IGNORE INTO attachments (
                id, message_id, filename, description, content_type,
                size, url, proxy_url, height, width,
                ephemeral, duration_secs, waveform, flags
            ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
            turso::params![
                a.id as i64,
                a.message_id as i64,
                a.filename.as_str(),
                a.description.as_deref(),
                a.content_type.as_deref(),
                a.size as i64,
                a.url.as_str(),
                a.proxy_url.as_str(),
                a.height.map(|v| v as i64),
                a.width.map(|v| v as i64),
                a.ephemeral.map(|v| v as i64),
                a.duration_secs.map(|v| v as f64),
                a.waveform.as_deref(),
                a.flags.map(|v| v as i64),
            ],
        )
        .await
        .wrap_err("insert attachment")?;
    }

    // 4. Reactions
    for r in &reactions {
        conn.execute(
            "INSERT INTO reactions (message_id, count, me, emoji_id, emoji_name, emoji_animated)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            turso::params![
                r.message_id as i64,
                r.count as i64,
                r.me as i64,
                r.emoji.id.map(|v| v as i64),
                r.emoji.name.as_deref(),
                r.emoji.animated.map(|v| v as i64),
            ],
        )
        .await
        .wrap_err("insert reaction")?;
    }

    // 5. Mention join rows
    for user_id in &mention_user_ids {
        conn.execute(
            "INSERT OR IGNORE INTO message_mentions (message_id, user_id) VALUES (?1, ?2)",
            turso::params![message_id as i64, *user_id as i64],
        )
        .await
        .wrap_err("insert mention")?;
    }

    // 6. Sticker items
    for s in &sticker_items {
        conn.execute(
            "INSERT OR IGNORE INTO sticker_items (id, message_id, name, format_type)
             VALUES (?1, ?2, ?3, ?4)",
            turso::params![
                s.id as i64,
                s.message_id as i64,
                s.name.as_str(),
                s.format_type as i64,
            ],
        )
        .await
        .wrap_err("insert sticker_item")?;
    }

    Ok(())
}

async fn upsert_user(conn: &Connection, u: &model::User) -> eyre::Result<()> {
    conn.execute(
        "INSERT OR IGNORE INTO users
         (id, username, discriminator, global_name, avatar, bot, system, public_flags)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        turso::params![
            u.id as i64,
            u.username.as_str(),
            u.discriminator.as_deref(),
            u.global_name.as_deref(),
            u.avatar.as_deref(),
            u.bot as i64,
            u.system as i64,
            u.public_flags.map(|v| v as i64),
        ],
    )
    .await
    .wrap_err("upsert user")?;
    Ok(())
}

// ── Load ──────────────────────────────────────────────────────────────────────

pub async fn load_message(
    conn: &Connection,
    message_id: u64,
) -> eyre::Result<Option<discord::Message>> {
    // 1. Message row
    let msg = {
        let mut rows = conn
            .query(
                "SELECT id, channel_id, guild_id, author_id, content,
                        timestamp_ms, edited_timestamp_ms,
                        tts, mention_everyone, pinned,
                        webhook_id, kind, kind_raw, application_id, flags,
                        referenced_message_id, mention_role_ids,
                        embeds_json, components_json, poll_json, nonce_json
                 FROM messages WHERE id = ?1 LIMIT 1",
                turso::params![message_id as i64],
            )
            .await?;
        match rows.next().await? {
            Some(row) => row_to_message(&row)?,
            None => return Ok(None),
        }
    };

    // 2. Author
    let author = load_user(conn, msg.author_id)
        .await?
        .ok_or_else(|| eyre::eyre!("author {} not found for message {}", msg.author_id, msg.id))?;

    // 3. Attachments
    let attachments = {
        let mut rows = conn
            .query(
                "SELECT id, message_id, filename, description, content_type,
                        size, url, proxy_url, height, width,
                        ephemeral, duration_secs, waveform, flags
                 FROM attachments WHERE message_id = ?1",
                turso::params![message_id as i64],
            )
            .await?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().await? {
            out.push(row_to_attachment(&row)?);
        }
        out
    };

    // 4. Reactions
    let reactions = {
        let mut rows = conn
            .query(
                "SELECT id, message_id, count, me, emoji_id, emoji_name, emoji_animated
                 FROM reactions WHERE message_id = ?1",
                turso::params![message_id as i64],
            )
            .await?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().await? {
            out.push(row_to_reaction(&row)?);
        }
        out
    };

    // 5. Mentioned users (via join table)
    let mention_users = {
        let mut rows = conn
            .query(
                "SELECT u.id, u.username, u.discriminator, u.global_name, u.avatar,
                        u.bot, u.system, u.public_flags
                 FROM users u
                 JOIN message_mentions mm ON mm.user_id = u.id
                 WHERE mm.message_id = ?1",
                turso::params![message_id as i64],
            )
            .await?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().await? {
            out.push(row_to_user(&row)?);
        }
        out
    };

    // 6. Sticker items
    let sticker_items = {
        let mut rows = conn
            .query(
                "SELECT id, message_id, name, format_type
                 FROM sticker_items WHERE message_id = ?1",
                turso::params![message_id as i64],
            )
            .await?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().await? {
            out.push(row_to_sticker(&row)?);
        }
        out
    };

    // 7. Referenced message (recursive, boxed to avoid infinite size)
    let referenced_message = if let Some(ref_id) = msg.referenced_message_id {
        Box::pin(load_message(conn, ref_id)).await?.map(Box::new)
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
    conn: &Connection,
    channel_id: u64,
    limit: usize,
) -> eyre::Result<Vec<discord::Message>> {
    let mut rows = conn
        .query(
            "SELECT id FROM messages WHERE channel_id = ?1 ORDER BY id DESC LIMIT ?2",
            turso::params![channel_id as i64, limit as i64],
        )
        .await?;

    let mut ids = Vec::new();
    while let Some(row) = rows.next().await? {
        ids.push(row.get::<i64>(0)? as u64);
    }

    let mut result = Vec::with_capacity(ids.len());
    for id in ids {
        if let Some(msg) = load_message(conn, id).await? {
            result.push(msg);
        }
    }
    Ok(result)
}

// ── Row mappers ───────────────────────────────────────────────────────────────
//
// turso::Row::get::<T>(idx) — T must implement turso_core::types::FromValue.
// Supported: i64, f64, String, Option<i64>, Option<f64>, Option<String>.
// bool and u64 are not native; cast via i64.

fn row_to_message(row: &turso::Row) -> eyre::Result<model::Message> {
    let role_ids_json: Option<String> = row.get(16)?;
    let mention_role_ids: Vec<u64> = role_ids_json
        .as_deref()
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_default();

    Ok(model::Message {
        id: row.get::<i64>(0)? as u64,
        channel_id: row.get::<i64>(1)? as u64,
        guild_id: row.get::<Option<i64>>(2)?.map(|v| v as u64),
        author_id: row.get::<i64>(3)? as u64,
        content: row.get(4)?,
        timestamp_ms: row.get(5)?,
        edited_timestamp_ms: row.get(6)?,
        tts: row.get::<i64>(7)? != 0,
        mention_everyone: row.get::<i64>(8)? != 0,
        pinned: row.get::<i64>(9)? != 0,
        webhook_id: row.get::<Option<i64>>(10)?.map(|v| v as u64),
        kind: model::MessageKind::from_discriminant(row.get(11)?),
        kind_raw: row.get::<Option<i64>>(12)?.map(|v| v as u8),
        application_id: row.get::<Option<i64>>(13)?.map(|v| v as u64),
        flags: row.get::<Option<i64>>(14)?.map(|v| v as u64),
        referenced_message_id: row.get::<Option<i64>>(15)?.map(|v| v as u64),
        mention_role_ids,
        embeds_json: row.get(17)?,
        components_json: row.get(18)?,
        poll_json: row.get(19)?,
        nonce_json: row.get(20)?,
    })
}

fn row_to_user(row: &turso::Row) -> eyre::Result<model::User> {
    Ok(model::User {
        id: row.get::<i64>(0)? as u64,
        username: row.get(1)?,
        discriminator: row.get(2)?,
        global_name: row.get(3)?,
        avatar: row.get(4)?,
        bot: row.get::<i64>(5)? != 0,
        system: row.get::<i64>(6)? != 0,
        public_flags: row.get::<Option<i64>>(7)?.map(|v| v as u64),
    })
}

fn row_to_attachment(row: &turso::Row) -> eyre::Result<model::Attachment> {
    Ok(model::Attachment {
        id: row.get::<i64>(0)? as u64,
        message_id: row.get::<i64>(1)? as u64,
        filename: row.get(2)?,
        description: row.get(3)?,
        content_type: row.get(4)?,
        size: row.get::<i64>(5)? as u64,
        url: row.get(6)?,
        proxy_url: row.get(7)?,
        height: row.get::<Option<i64>>(8)?.map(|v| v as u32),
        width: row.get::<Option<i64>>(9)?.map(|v| v as u32),
        ephemeral: row.get::<Option<i64>>(10)?.map(|v| v != 0),
        duration_secs: row.get::<Option<f64>>(11)?.map(|v| v as f32),
        waveform: row.get(12)?,
        flags: row.get::<Option<i64>>(13)?.map(|v| v as u64),
    })
}

fn row_to_reaction(row: &turso::Row) -> eyre::Result<model::Reaction> {
    Ok(model::Reaction {
        id: Some(row.get::<i64>(0)? as u64),
        message_id: row.get::<i64>(1)? as u64,
        count: row.get::<i64>(2)? as u32,
        me: row.get::<i64>(3)? != 0,
        emoji: model::PartialEmoji {
            id: row.get::<Option<i64>>(4)?.map(|v| v as u64),
            name: row.get(5)?,
            animated: row.get::<Option<i64>>(6)?.map(|v| v != 0),
        },
    })
}

fn row_to_sticker(row: &turso::Row) -> eyre::Result<model::StickerItem> {
    Ok(model::StickerItem {
        id: row.get::<i64>(0)? as u64,
        message_id: row.get::<i64>(1)? as u64,
        name: row.get(2)?,
        format_type: row.get::<i64>(3)? as u8,
    })
}

async fn load_user(conn: &Connection, user_id: u64) -> eyre::Result<Option<model::User>> {
    let mut rows = conn
        .query(
            "SELECT id, username, discriminator, global_name, avatar, bot, system, public_flags
             FROM users WHERE id = ?1 LIMIT 1",
            turso::params![user_id as i64],
        )
        .await?;
    match rows.next().await? {
        Some(row) => Ok(Some(row_to_user(&row)?)),
        None => Ok(None),
    }
}

use turso::{Builder, Row};

/// Direct 1:1 mapping of the `messages` table — no joins to attachments,
/// reactions, mentions, or stickers. Sufficient for reply-chain/context
/// building, which never needs those.
#[derive(Debug, Clone)]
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

impl TryFrom<&Row> for RawMessage {
    type Error = turso::Error;

    fn try_from(row: &Row) -> Result<Self, Self::Error> {
        Ok(Self {
            id: row.get(0)?,
            channel_id: row.get(1)?,
            guild_id: row.get(2)?,
            author_id: row.get(3)?,
            content: row.get(4)?,
            timestamp_ms: row.get(5)?,
            edited_timestamp_ms: row.get(6)?,
            tts: row.get::<i64>(7)? != 0,
            mention_everyone: row.get::<i64>(8)? != 0,
            pinned: row.get::<i64>(9)? != 0,
            webhook_id: row.get(10)?,
            kind: row.get(11)?,
            kind_raw: row.get(12)?,
            application_id: row.get(13)?,
            flags: row.get(14)?,
            referenced_message_id: row.get(15)?,
            mention_role_ids: row.get(16)?,
            embeds_json: row.get(17)?,
            components_json: row.get(18)?,
            poll_json: row.get(19)?,
            nonce_json: row.get(20)?,
        })
    }
}

impl RawMessage {
    pub fn to_context_string(&self) -> String {
        format!("[{}] {}", self.author_id, self.content)
    }
    pub fn get_string(&self) -> String {
        format!("{}", self.content)
    }
}

const MSG_COLS: &str = "id, channel_id, guild_id, author_id, content, timestamp_ms, \
    edited_timestamp_ms, tts, mention_everyone, pinned, webhook_id, kind, kind_raw, \
    application_id, flags, referenced_message_id, mention_role_ids, embeds_json, \
    components_json, poll_json, nonce_json";

pub async fn get_msg_chain(conn: &Connection, msg_id: i64) -> eyre::Result<Vec<RawMessage>> {
    let sql = format!("SELECT {MSG_COLS} FROM messages WHERE id = ?1");

    let mut chain = Vec::new();
    let mut current_id = Some(msg_id);

    while let Some(id) = current_id {
        let mut rows = conn.query(&sql, [id]).await?;
        match rows.next().await? {
            Some(row) => {
                let msg = RawMessage::try_from(&row)?;
                current_id = msg.referenced_message_id;
                chain.push(msg);
            }
            None => break,
        }
    }

    Ok(chain)
}

pub async fn get_unembedded(
    conn: &Connection,
    model: impl AsRef<str>,
    limit: u64,
) -> eyre::Result<Vec<::discord::Message>> {
    let sql = "
        SELECT m.id
        FROM messages m
        WHERE NOT EXISTS (
          SELECT 1
          FROM message_embeddings me
          WHERE me.message_id = m.id
            AND me.model_name = ?1
        ) LIMIT ?2;
    ";

    let mut rows = conn
        .query(sql, [model.as_ref(), &limit.to_string()])
        .await?;
    let mut msgs = vec![];

    while let Some(row) = rows.next().await? {
        let msg_id = row.get::<u64>(0)?;
        let msg = load_message(conn, msg_id).await?;
        if let Some(msg) = msg {
            msgs.push(msg);
        }
    }

    Ok(msgs)
}

pub async fn get_unembedded_total(conn: &Connection, model: impl AsRef<str>) -> eyre::Result<u64> {
    let sql = "
        SELECT COUNT(*)
        FROM messages m
        WHERE NOT EXISTS (
          SELECT 1
          FROM message_embeddings me
          WHERE me.message_id = m.id
            AND me.model_name = ?
        );
    ";

    let mut rows = conn.query(sql, [model.as_ref()]).await?;
    let count = if let Some(row) = rows.next().await? {
        row.get::<u64>(0)?
    } else {
        0
    };

    Ok(count)
}
