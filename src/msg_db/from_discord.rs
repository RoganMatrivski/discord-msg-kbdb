use super::model;
use ::discord;

// ── MessageKind ───────────────────────────────────────────────────────────────

impl From<discord::MessageType> for model::MessageKind {
    fn from(t: discord::MessageType) -> Self {
        match t {
            discord::MessageType::Default => Self::Default,
            discord::MessageType::RecipientAdd => Self::RecipientAdd,
            discord::MessageType::RecipientRemove => Self::RecipientRemove,
            discord::MessageType::Call => Self::Call,
            discord::MessageType::ChannelNameChange => Self::ChannelNameChange,
            discord::MessageType::ChannelIconChange => Self::ChannelIconChange,
            discord::MessageType::ChannelPinnedMessage => Self::ChannelPinnedMessage,
            discord::MessageType::UserJoin => Self::UserJoin,
            discord::MessageType::GuildBoost => Self::GuildBoost,
            discord::MessageType::GuildBoostTier1 => Self::GuildBoostTier1,
            discord::MessageType::GuildBoostTier2 => Self::GuildBoostTier2,
            discord::MessageType::GuildBoostTier3 => Self::GuildBoostTier3,
            discord::MessageType::ChannelFollowAdd => Self::ChannelFollowAdd,
            discord::MessageType::GuildDiscoveryDisqualified => Self::GuildDiscoveryDisqualified,
            discord::MessageType::GuildDiscoveryRequalified => Self::GuildDiscoveryRequalified,
            discord::MessageType::GuildDiscoveryGracePeriodInitialWarning => {
                Self::GuildDiscoveryGracePeriodInitialWarning
            }
            discord::MessageType::GuildDiscoveryGracePeriodFinalWarning => {
                Self::GuildDiscoveryGracePeriodFinalWarning
            }
            discord::MessageType::ThreadCreated => Self::ThreadCreated,
            discord::MessageType::Reply => Self::Reply,
            discord::MessageType::ChatInputCommand => Self::ChatInputCommand,
            discord::MessageType::ThreadStarterMessage => Self::ThreadStarterMessage,
            discord::MessageType::GuildInviteReminder => Self::GuildInviteReminder,
            discord::MessageType::ContextMenuCommand => Self::ContextMenuCommand,
            discord::MessageType::AutoModerationAction => Self::AutoModerationAction,
            // Unknown falls back to Default; the raw discriminant is stored in kind_raw.
            discord::MessageType::Unknown(_) => Self::Default,
        }
    }
}

// ── PartialEmoji ──────────────────────────────────────────────────────────────

impl From<discord::PartialEmoji> for model::PartialEmoji {
    fn from(e: discord::PartialEmoji) -> Self {
        Self {
            id: e.id.map(|s| s.0),
            name: e.name,
            animated: e.animated,
        }
    }
}

// ── User ──────────────────────────────────────────────────────────────────────

impl From<discord::User> for model::User {
    fn from(u: discord::User) -> Self {
        Self {
            id: u.id.0,
            username: u.username,
            discriminator: u.discriminator,
            global_name: u.global_name,
            avatar: u.avatar,
            bot: u.bot,
            system: u.system,
            public_flags: u.public_flags,
            // Deferred relation fields — populated by the ORM, not here.
            messages: Default::default(),
            mentions: Default::default(),
        }
    }
}

// ── Guild ─────────────────────────────────────────────────────────────────────

impl From<discord::Guild> for model::Guild {
    fn from(g: discord::Guild) -> Self {
        Self {
            id: g.id.0,
            name: g.name,
            icon: g.icon,
            owner_id: g.owner_id.map(|s| s.0),
            description: g.description,
            channels: Default::default(),
        }
    }
}

// ── Channel ───────────────────────────────────────────────────────────────────

impl From<discord::Channel> for model::Channel {
    fn from(c: discord::Channel) -> Self {
        Self {
            id: c.id.0,
            channel_type: c.channel_type,
            name: c.name,
            topic: c.topic,
            last_message_id: c.last_message_id.map(|s| s.0),
            position: c.position,
            parent_id: c.parent_id.map(|s| s.0),
            nsfw: c.nsfw,
            rate_limit_per_user: c.rate_limit_per_user,
            guild_id: c.guild_id.map(|s| s.0),
            guild: Default::default(),
            messages: Default::default(),
        }
    }
}

// ── Attachment ────────────────────────────────────────────────────────────────

/// Needs the parent `message_id` since `discord::Attachment` doesn't carry it.
impl model::Attachment {
    pub fn from_discord(a: discord::Attachment, message_id: u64) -> Self {
        Self {
            id: a.id.0,
            message_id,
            message: Default::default(),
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

/// Needs the parent `message_id` for the same reason.
impl model::Reaction {
    pub fn from_discord(r: discord::Reaction, message_id: u64) -> Self {
        Self {
            id: Default::default(), // #[auto] — set by DB on insert
            message_id,
            message: Default::default(),
            count: r.count,
            me: r.me,
            emoji: r.emoji.into(),
        }
    }
}

// ── StickerItem ───────────────────────────────────────────────────────────────

impl model::StickerItem {
    pub fn from_discord(s: discord::StickerItem, message_id: u64) -> Self {
        Self {
            id: s.id.0,
            message_id,
            message: Default::default(),
            name: s.name,
            format_type: s.format_type,
        }
    }
}

// ── Message ───────────────────────────────────────────────────────────────────

impl From<discord::Message> for model::Message {
    fn from(m: discord::Message) -> Self {
        let kind_raw = match m.kind {
            discord::MessageType::Unknown(n) => Some(n),
            _ => None,
        };

        Self {
            id: m.id.0,
            channel_id: m.channel_id.0,
            channel: Default::default(),
            guild_id: m.guild_id.map(|s| s.0),
            author_id: m.author.id.0,
            author: Default::default(),
            content: m.content,
            // `timestamp` is OffsetDateTime; .unix_timestamp() → seconds → ×1000 for ms.
            timestamp_ms: m.timestamp.unix_timestamp() * 1000,
            edited_timestamp_ms: m.edited_timestamp.map(|t| t.unix_timestamp() * 1000),
            tts: m.tts,
            mention_everyone: m.mention_everyone,
            pinned: m.pinned,
            webhook_id: m.webhook_id.map(|s| s.0),
            kind: m.kind.into(),
            kind_raw,
            application_id: m.application_id.map(|s| s.0),
            flags: m.flags,
            referenced_message_id: m.referenced_message.map(|msg| msg.id.0),
            mention_role_ids: m.mention_roles.iter().map(|s| s.0).collect(),
            embeds_json: if m.embeds.is_empty() {
                None
            } else {
                serde_json::to_string(&m.embeds).ok()
            },
            components_json: if m.components.is_empty() {
                None
            } else {
                serde_json::to_string(&m.components).ok()
            },
            poll_json: m.poll.as_ref().and_then(|p| serde_json::to_string(p).ok()),
            nonce_json: m.nonce.as_ref().and_then(|n| serde_json::to_string(n).ok()),
            // Deferred child relations — insert separately after the message is saved.
            attachments: Default::default(),
            reactions: Default::default(),
            mentions: Default::default(),
            sticker_items: Default::default(),
        }
    }
}

// ── Helper: explode a discord::Message into all its DB rows ───────────────────

/// Converts a `discord::Message` into the message row plus all its child rows,
/// ready to insert in order: message → attachments, reactions, mentions, stickers.
pub struct MessageRows {
    pub message: model::Message,
    pub attachments: Vec<model::Attachment>,
    pub reactions: Vec<model::Reaction>,
    /// User IDs for the mentions join table (create `MessageMention` rows after
    /// you have confirmed the users exist in the `users` table).
    pub mention_user_ids: Vec<u64>,
    pub sticker_items: Vec<model::StickerItem>,
}

impl From<discord::Message> for MessageRows {
    fn from(m: discord::Message) -> Self {
        let message_id = m.id.0;

        let attachments = m
            .attachments
            .iter()
            .cloned()
            .map(|a| model::Attachment::from_discord(a, message_id))
            .collect();

        let reactions = m
            .reactions
            .iter()
            .cloned()
            .map(|r| model::Reaction::from_discord(r, message_id))
            .collect();

        let mention_user_ids = m.mentions.iter().map(|u| u.id.0).collect();

        let sticker_items = m
            .sticker_items
            .iter()
            .cloned()
            .map(|s| model::StickerItem::from_discord(s, message_id))
            .collect();

        MessageRows {
            message: m.into(),
            attachments,
            reactions,
            mention_user_ids,
            sticker_items,
        }
    }
}
