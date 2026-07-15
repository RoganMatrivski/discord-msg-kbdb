/// Plain Rust models for the Discord domain.
///
/// No ORM macros — these are pure data structs used by `msg_fns` (raw SQL)
/// and the `from_discord` / `to_discord` conversion layers.
///
/// Timestamp storage: Unix milliseconds as `i64`.
/// JSON overflow fields: `embeds_json`, `components_json`, `poll_json`, `nonce_json`.
// ── Embedded helpers ──────────────────────────────────────────────────────────
use serde::Deserialize;

/// Flattened into the `reactions` table as `emoji_id`, `emoji_name`, `emoji_animated`.
#[derive(Debug, Clone, Deserialize)]
pub struct PartialEmoji {
    pub id: Option<u64>,
    pub name: Option<String>,
    pub animated: Option<bool>,
}

/// `MessageType` as an integer discriminant.
#[derive(Debug, Clone, PartialEq)]
pub enum MessageKind {
    Default,
    RecipientAdd,
    RecipientRemove,
    Call,
    ChannelNameChange,
    ChannelIconChange,
    ChannelPinnedMessage,
    UserJoin,
    GuildBoost,
    GuildBoostTier1,
    GuildBoostTier2,
    GuildBoostTier3,
    ChannelFollowAdd,
    GuildDiscoveryDisqualified,
    GuildDiscoveryRequalified,
    GuildDiscoveryGracePeriodInitialWarning,
    GuildDiscoveryGracePeriodFinalWarning,
    ThreadCreated,
    Reply,
    ChatInputCommand,
    ThreadStarterMessage,
    GuildInviteReminder,
    ContextMenuCommand,
    AutoModerationAction,
}

impl MessageKind {
    pub fn to_discriminant(&self) -> i64 {
        match self {
            Self::Default => 0,
            Self::RecipientAdd => 1,
            Self::RecipientRemove => 2,
            Self::Call => 3,
            Self::ChannelNameChange => 4,
            Self::ChannelIconChange => 5,
            Self::ChannelPinnedMessage => 6,
            Self::UserJoin => 7,
            Self::GuildBoost => 8,
            Self::GuildBoostTier1 => 9,
            Self::GuildBoostTier2 => 10,
            Self::GuildBoostTier3 => 11,
            Self::ChannelFollowAdd => 12,
            Self::GuildDiscoveryDisqualified => 14,
            Self::GuildDiscoveryRequalified => 15,
            Self::GuildDiscoveryGracePeriodInitialWarning => 16,
            Self::GuildDiscoveryGracePeriodFinalWarning => 17,
            Self::ThreadCreated => 18,
            Self::Reply => 19,
            Self::ChatInputCommand => 20,
            Self::ThreadStarterMessage => 21,
            Self::GuildInviteReminder => 22,
            Self::ContextMenuCommand => 23,
            Self::AutoModerationAction => 24,
        }
    }

    pub fn from_discriminant(n: i64) -> Self {
        match n {
            0 => Self::Default,
            1 => Self::RecipientAdd,
            2 => Self::RecipientRemove,
            3 => Self::Call,
            4 => Self::ChannelNameChange,
            5 => Self::ChannelIconChange,
            6 => Self::ChannelPinnedMessage,
            7 => Self::UserJoin,
            8 => Self::GuildBoost,
            9 => Self::GuildBoostTier1,
            10 => Self::GuildBoostTier2,
            11 => Self::GuildBoostTier3,
            12 => Self::ChannelFollowAdd,
            14 => Self::GuildDiscoveryDisqualified,
            15 => Self::GuildDiscoveryRequalified,
            16 => Self::GuildDiscoveryGracePeriodInitialWarning,
            17 => Self::GuildDiscoveryGracePeriodFinalWarning,
            18 => Self::ThreadCreated,
            19 => Self::Reply,
            20 => Self::ChatInputCommand,
            21 => Self::ThreadStarterMessage,
            22 => Self::GuildInviteReminder,
            23 => Self::ContextMenuCommand,
            24 => Self::AutoModerationAction,
            _ => Self::Default,
        }
    }
}

impl<'de> Deserialize<'de> for MessageKind {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let n = i64::deserialize(deserializer)?;
        Ok(MessageKind::from_discriminant(n))
    }
}

// ── Guild ─────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct Guild {
    pub id: u64,
    pub name: String,
    pub icon: Option<String>,
    pub owner_id: Option<u64>,
    pub description: Option<String>,
}

// ── Channel ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct Channel {
    pub id: u64,
    pub channel_type: u8,
    pub name: Option<String>,
    pub topic: Option<String>,
    pub last_message_id: Option<u64>,
    pub position: Option<u32>,
    pub parent_id: Option<u64>,
    pub nsfw: Option<bool>,
    pub rate_limit_per_user: Option<u32>,
    pub guild_id: Option<u64>,
}

// ── User ──────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct User {
    pub id: u64,
    pub username: String,
    pub discriminator: Option<String>,
    pub global_name: Option<String>,
    pub avatar: Option<String>,
    pub bot: bool,
    pub system: bool,
    pub public_flags: Option<u64>,
}

// ── Message ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct Message {
    pub id: u64,
    pub channel_id: u64,
    pub guild_id: Option<u64>,
    pub author_id: u64,
    pub content: String,
    pub timestamp_ms: i64,
    pub edited_timestamp_ms: Option<i64>,
    pub tts: bool,
    pub mention_everyone: bool,
    pub pinned: bool,
    pub webhook_id: Option<u64>,
    pub kind: MessageKind,
    /// Only set when `kind` would be `Unknown(n)`.
    pub kind_raw: Option<u8>,
    pub application_id: Option<u64>,
    pub flags: Option<u64>,
    pub referenced_message_id: Option<u64>,
    /// JSON array of u64 snowflakes.
    #[serde(deserialize_with = "deserialize_role_ids")]
    pub mention_role_ids: Vec<u64>,
    pub embeds_json: Option<String>,
    pub components_json: Option<String>,
    pub poll_json: Option<String>,
    pub nonce_json: Option<String>,
}

fn deserialize_role_ids<'de, D>(deserializer: D) -> Result<Vec<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let s = String::deserialize(deserializer)?;
    serde_json::from_str(&s).map_err(serde::de::Error::custom)
}

// ── Attachment ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct Attachment {
    pub id: u64,
    pub message_id: u64,
    pub filename: String,
    pub description: Option<String>,
    pub content_type: Option<String>,
    pub size: u64,
    pub url: String,
    pub proxy_url: String,
    pub height: Option<u32>,
    pub width: Option<u32>,
    pub ephemeral: Option<bool>,
    pub duration_secs: Option<f32>,
    pub waveform: Option<String>,
    pub flags: Option<u64>,
}

// ── Reaction ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct Reaction {
    pub id: Option<u64>, // None before insert; set by DB ROWID / RETURNING
    pub message_id: u64,
    pub count: u32,
    pub me: bool,
    pub emoji: PartialEmoji,
}

// ── MessageMention ────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct MessageMention {
    pub message_id: u64,
    pub user_id: u64,
}

// ── StickerItem ───────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct StickerItem {
    pub id: u64,
    pub message_id: u64,
    pub name: String,
    pub format_type: u8,
}
