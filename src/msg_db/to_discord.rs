use super::model;
use ::discord;

// ── MessageKind → MessageType ─────────────────────────────────────────────────

impl From<model::MessageKind> for discord::MessageType {
    fn from(k: model::MessageKind) -> Self {
        match k {
            model::MessageKind::Default => Self::Default,
            model::MessageKind::RecipientAdd => Self::RecipientAdd,
            model::MessageKind::RecipientRemove => Self::RecipientRemove,
            model::MessageKind::Call => Self::Call,
            model::MessageKind::ChannelNameChange => Self::ChannelNameChange,
            model::MessageKind::ChannelIconChange => Self::ChannelIconChange,
            model::MessageKind::ChannelPinnedMessage => Self::ChannelPinnedMessage,
            model::MessageKind::UserJoin => Self::UserJoin,
            model::MessageKind::GuildBoost => Self::GuildBoost,
            model::MessageKind::GuildBoostTier1 => Self::GuildBoostTier1,
            model::MessageKind::GuildBoostTier2 => Self::GuildBoostTier2,
            model::MessageKind::GuildBoostTier3 => Self::GuildBoostTier3,
            model::MessageKind::ChannelFollowAdd => Self::ChannelFollowAdd,
            model::MessageKind::GuildDiscoveryDisqualified => Self::GuildDiscoveryDisqualified,
            model::MessageKind::GuildDiscoveryRequalified => Self::GuildDiscoveryRequalified,
            model::MessageKind::GuildDiscoveryGracePeriodInitialWarning => {
                Self::GuildDiscoveryGracePeriodInitialWarning
            }
            model::MessageKind::GuildDiscoveryGracePeriodFinalWarning => {
                Self::GuildDiscoveryGracePeriodFinalWarning
            }
            model::MessageKind::ThreadCreated => Self::ThreadCreated,
            model::MessageKind::Reply => Self::Reply,
            model::MessageKind::ChatInputCommand => Self::ChatInputCommand,
            model::MessageKind::ThreadStarterMessage => Self::ThreadStarterMessage,
            model::MessageKind::GuildInviteReminder => Self::GuildInviteReminder,
            model::MessageKind::ContextMenuCommand => Self::ContextMenuCommand,
            model::MessageKind::AutoModerationAction => Self::AutoModerationAction,
        }
    }
}

/// Resolves `kind` + `kind_raw` back into a `MessageType`, recovering `Unknown(n)`.
fn resolve_message_type(kind: model::MessageKind, kind_raw: Option<u8>) -> discord::MessageType {
    if let Some(n) = kind_raw {
        discord::MessageType::Unknown(n)
    } else {
        kind.into()
    }
}

// ── PartialEmoji ──────────────────────────────────────────────────────────────

impl From<model::PartialEmoji> for discord::PartialEmoji {
    fn from(e: model::PartialEmoji) -> Self {
        Self {
            id: e.id.map(discord::Snowflake),
            name: e.name,
            animated: e.animated,
        }
    }
}

// ── User ──────────────────────────────────────────────────────────────────────

impl From<model::User> for discord::User {
    fn from(u: model::User) -> Self {
        Self {
            id: discord::Snowflake(u.id),
            username: u.username,
            discriminator: u.discriminator,
            global_name: u.global_name,
            avatar: u.avatar,
            bot: u.bot,
            system: u.system,
            public_flags: u.public_flags,
        }
    }
}

// ── Guild ─────────────────────────────────────────────────────────────────────

impl From<model::Guild> for discord::Guild {
    fn from(g: model::Guild) -> Self {
        Self {
            id: discord::Snowflake(g.id),
            name: g.name,
            icon: g.icon,
            owner_id: g.owner_id.map(discord::Snowflake),
            description: g.description,
        }
    }
}

// ── Channel ───────────────────────────────────────────────────────────────────

impl From<model::Channel> for discord::Channel {
    fn from(c: model::Channel) -> Self {
        Self {
            id: discord::Snowflake(c.id),
            channel_type: c.channel_type,
            name: c.name,
            guild_id: c.guild_id.map(discord::Snowflake),
            topic: c.topic,
            last_message_id: c.last_message_id.map(discord::Snowflake),
            position: c.position,
            parent_id: c.parent_id.map(discord::Snowflake),
            nsfw: c.nsfw,
            rate_limit_per_user: c.rate_limit_per_user,
        }
    }
}

// ── Attachment ────────────────────────────────────────────────────────────────

impl From<model::Attachment> for discord::Attachment {
    fn from(a: model::Attachment) -> Self {
        Self {
            id: discord::Snowflake(a.id),
            filename: a.filename,
            description: a.description,
            content_type: a.content_type,
            size: a.size,
            url: a.url,
            proxy_url: a.proxy_url,
            height: a.height,
            width: a.width,
            ephemeral: a.ephemeral,
            duration_secs: a.duration_secs,
            waveform: a.waveform,
            flags: a.flags,
        }
    }
}

// ── Reaction ──────────────────────────────────────────────────────────────────

impl From<model::Reaction> for discord::Reaction {
    fn from(r: model::Reaction) -> Self {
        Self {
            count: r.count,
            me: r.me,
            emoji: r.emoji.into(),
        }
    }
}

// ── StickerItem ───────────────────────────────────────────────────────────────

impl From<model::StickerItem> for discord::StickerItem {
    fn from(s: model::StickerItem) -> Self {
        Self {
            id: discord::Snowflake(s.id),
            name: s.name,
            format_type: s.format_type,
        }
    }
}

// ── Message ───────────────────────────────────────────────────────────────────
//
// The model splits child collections (attachments, reactions, mentions,
// sticker_items) into separate tables, so they aren't available on the
// `model::Message` itself without DB queries. `IntoDiscordMessage` lets callers
// supply those resolved collections explicitly when they have them.

pub struct IntoDiscordMessage {
    pub message: model::Message,
    /// Loaded from DB; maps to `discord::Message::author`
    pub author: model::User,
    /// Loaded from DB via `message.attachments()`
    pub attachments: Vec<model::Attachment>,
    /// Loaded from DB via `message.reactions()`
    pub reactions: Vec<model::Reaction>,
    /// Loaded from DB via `message.mentions()` → user join
    pub mention_users: Vec<model::User>,
    /// Loaded from DB via `message.sticker_items()`
    pub sticker_items: Vec<model::StickerItem>,
    /// Optionally loaded — the replied-to message, boxed to avoid recursion
    pub referenced_message: Option<Box<discord::Message>>,
}

impl From<IntoDiscordMessage> for discord::Message {
    fn from(row: IntoDiscordMessage) -> Self {
        let m = row.message;

        let timestamp = time::OffsetDateTime::from_unix_timestamp(m.timestamp_ms / 1000)
            .expect("timestamp_ms stored in DB should always be valid");

        let edited_timestamp = m.edited_timestamp_ms.map(|ms| {
            time::OffsetDateTime::from_unix_timestamp(ms / 1000)
                .expect("edited_timestamp_ms stored in DB should always be valid")
        });

        let kind = resolve_message_type(m.kind, m.kind_raw);

        let embeds: Vec<discord::Embed> = m
            .embeds_json
            .as_deref()
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or_default();

        let components: Vec<serde_json::Value> = m
            .components_json
            .as_deref()
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or_default();

        let poll: Option<serde_json::Value> = m
            .poll_json
            .as_deref()
            .and_then(|s| serde_json::from_str(s).ok());

        let nonce: Option<serde_json::Value> = m
            .nonce_json
            .as_deref()
            .and_then(|s| serde_json::from_str(s).ok());

        discord::Message {
            id: discord::Snowflake(m.id),
            channel_id: discord::Snowflake(m.channel_id),
            guild_id: m.guild_id.map(discord::Snowflake),
            author: row.author.into(),
            content: m.content,
            timestamp,
            edited_timestamp,
            tts: m.tts,
            mention_everyone: m.mention_everyone,
            mentions: row.mention_users.into_iter().map(Into::into).collect(),
            mention_roles: m
                .mention_role_ids
                .into_iter()
                .map(discord::Snowflake)
                .collect(),
            mention_channels: vec![], // not stored — Discord only sends these on crossposted messages
            attachments: row.attachments.into_iter().map(Into::into).collect(),
            embeds,
            reactions: row.reactions.into_iter().map(Into::into).collect(),
            nonce,
            pinned: m.pinned,
            webhook_id: m.webhook_id.map(discord::Snowflake),
            kind,
            activity: None,    // not stored
            application: None, // not stored
            application_id: m.application_id.map(discord::Snowflake),
            flags: m.flags,
            message_reference: None, // not stored — only the FK is; reconstruct if needed
            message_snapshots: vec![], // not stored
            referenced_message: row.referenced_message,
            interaction_metadata: None, // not stored
            thread: None,               // not stored
            components,
            sticker_items: row.sticker_items.into_iter().map(Into::into).collect(),
            position: None, // not stored
            poll,
        }
    }
}
