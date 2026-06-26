use super::model;
use super::to_discord::IntoDiscordMessage;
use ::discord;

// ── Cleaner save ──────────────────────────────────────────────────────────────

pub async fn save(db: &mut toasty::Db, msg: discord::Message) -> toasty::Result<()> {
    let message_id = msg.id.0;

    // Extract child data before consuming msg
    let author: model::User = msg.author.clone().into();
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

    // Convert the message itself
    let db_msg: model::Message = msg.into();

    // 1. Upsert author (and any mentioned users) — must exist before message FK
    upsert_user(db, author).await?;
    for user in mention_users {
        upsert_user(db, user).await?;
    }

    // 2. Insert message
    toasty::create!(model::Message {
        id: db_msg.id,
        channel_id: db_msg.channel_id,
        guild_id: db_msg.guild_id,
        author_id: db_msg.author_id,
        content: &db_msg.content,
        timestamp_ms: db_msg.timestamp_ms,
        edited_timestamp_ms: db_msg.edited_timestamp_ms,
        tts: db_msg.tts,
        mention_everyone: db_msg.mention_everyone,
        pinned: db_msg.pinned,
        webhook_id: db_msg.webhook_id,
        kind: db_msg.kind,
        kind_raw: db_msg.kind_raw,
        application_id: db_msg.application_id,
        flags: db_msg.flags,
        referenced_message_id: db_msg.referenced_message_id,
        mention_role_ids: db_msg.mention_role_ids,
        embeds_json: db_msg.embeds_json,
        components_json: db_msg.components_json,
        poll_json: db_msg.poll_json,
        nonce_json: db_msg.nonce_json,
    })
    .exec(db)
    .await?;

    // 3. Insert attachments
    for a in attachments {
        toasty::create!(model::Attachment {
            id: a.id,
            message_id: a.message_id,
            filename: &a.filename,
            description: a.description,
            content_type: a.content_type,
            size: a.size,
            url: &a.url,
            proxy_url: &a.proxy_url,
            height: a.height,
            width: a.width,
            ephemeral: a.ephemeral,
            duration_secs: a.duration_secs,
            waveform: a.waveform,
            flags: a.flags,
        })
        .exec(db)
        .await?;
    }

    // 4. Insert reactions
    for r in reactions {
        toasty::create!(model::Reaction {
            message_id: r.message_id,
            count: r.count,
            me: r.me,
            emoji: r.emoji,
        })
        .exec(db)
        .await?;
    }

    // 5. Insert mention join rows
    for user_id in mention_user_ids {
        toasty::create!(model::MessageMention {
            message_id,
            user_id,
        })
        .exec(db)
        .await?;
    }

    // 6. Insert sticker items
    for s in sticker_items {
        toasty::create!(model::StickerItem {
            id: s.id,
            message_id: s.message_id,
            name: &s.name,
            format_type: s.format_type,
        })
        .exec(db)
        .await?;
    }

    Ok(())
}

/// Insert a user, ignoring duplicate key errors (simple upsert stand-in).
async fn upsert_user(db: &mut toasty::Db, u: model::User) -> toasty::Result<()> {
    let res = toasty::create!(model::User {
        id: u.id,
        username: &u.username,
        discriminator: u.discriminator,
        global_name: u.global_name,
        avatar: u.avatar,
        bot: u.bot,
        system: u.system,
        public_flags: u.public_flags,
    })
    .exec(db)
    .await;

    match res {
        Ok(_) => Ok(()),
        Err(e) if is_duplicate(&e) => Ok(()), // already exists, that's fine
        Err(e) => Err(e),
    }
}

fn is_duplicate(e: &toasty::Error) -> bool {
    // Toasty surfaces constraint violations as Error::DriverOperationFailed;
    // check the message until Toasty exposes a typed variant for this.
    e.to_string().contains("UNIQUE constraint failed") || e.to_string().contains("duplicate key")
}

// ── Load ──────────────────────────────────────────────────────────────────────
pub async fn load_message(
    db: &mut toasty::Db,
    message_id: u64,
) -> toasty::Result<Option<discord::Message>> {
    // 1. Load the message row — None if not found
    let Some(msg) = model::Message::filter_by_id(message_id)
        .first()
        .exec(db)
        .await?
    else {
        return Ok(None);
    };

    // 2. Load the author
    let author = model::User::get_by_id(db, &msg.author_id).await?;

    // 3. Load child collections
    let attachments = msg.attachments().exec(db).await?;
    let reactions = msg.reactions().exec(db).await?;
    let stickers = msg.sticker_items().exec(db).await?;

    // 4. Load mentioned users via the join table
    let mention_rows = msg.mentions().exec(db).await?;
    let mut mention_users = Vec::with_capacity(mention_rows.len());
    for row in mention_rows {
        mention_users.push(model::User::get_by_id(db, &row.user_id).await?);
    }

    // 5. Optionally load the referenced message — None if it was deleted
    let referenced_message = if let Some(ref_id) = msg.referenced_message_id {
        Box::pin(load_message(db, ref_id)).await?.map(Box::new)
    } else {
        None
    };

    // 6. Assemble and convert
    let discord_msg = discord::Message::from(IntoDiscordMessage {
        message: msg,
        author,
        attachments,
        reactions,
        mention_users,
        sticker_items: stickers,
        referenced_message,
    });

    Ok(Some(discord_msg))
}

// ── Load a batch ──────────────────────────────────────────────────────────────

pub async fn load_messages_in_channel(
    db: &mut toasty::Db,
    channel_id: u64,
    limit: usize,
) -> toasty::Result<Vec<discord::Message>> {
    let rows = model::Message::filter(model::Message::fields().channel_id().eq(channel_id))
        .order_by(model::Message::fields().id().desc())
        .limit(limit)
        .exec(db)
        .await?;

    let mut result = Vec::with_capacity(rows.len());
    for row in rows {
        if let Some(msg) = load_message(db, row.id).await? {
            result.push(msg);
        }
    }
    Ok(result)
}
