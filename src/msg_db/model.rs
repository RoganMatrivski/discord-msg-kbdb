/// Toasty ORM models for the Discord domain types.
///
/// Remaining limitations:
/// - `Snowflake(u64)` newtype — stored as plain `u64`. Use `#[derive(toasty::Embed)]`
///   on a newtype if you want type-safe Snowflake columns once Toasty supports it fully.
/// - `OffsetDateTime` (`time` crate) — Toasty only supports `jiff` temporal types.
///   Stored as `i64` Unix-ms here; switch to `jiff::Timestamp` + the `jiff` feature
///   flag if you prefer ISO 8601 storage.
/// - Recursive `Box<Message>` fields (`referenced_message`, `message_snapshots`) —
///   stored as a plain FK / join table pointing back to `messages`.
/// - `Vec<Embed>`, `components`, `poll`, `nonce` — no structured JSON column; kept
///   as `Option<String>` (serialized JSON). Everything else now uses native types.

// ── Embedded helpers ──────────────────────────────────────────────────────────

/// Flattened into the `reactions` table as `emoji_id`, `emoji_name`, `emoji_animated`.
#[derive(Debug, toasty::Embed)]
pub struct PartialEmoji {
    pub id: Option<u64>,
    pub name: Option<String>,
    pub animated: Option<bool>,
}

/// `MessageType` as an embedded enum — stored as an integer discriminant.
#[derive(Debug, PartialEq, toasty::Embed)]
pub enum MessageKind {
    #[column(variant = 0)]
    Default,
    #[column(variant = 1)]
    RecipientAdd,
    #[column(variant = 2)]
    RecipientRemove,
    #[column(variant = 3)]
    Call,
    #[column(variant = 4)]
    ChannelNameChange,
    #[column(variant = 5)]
    ChannelIconChange,
    #[column(variant = 6)]
    ChannelPinnedMessage,
    #[column(variant = 7)]
    UserJoin,
    #[column(variant = 8)]
    GuildBoost,
    #[column(variant = 9)]
    GuildBoostTier1,
    #[column(variant = 10)]
    GuildBoostTier2,
    #[column(variant = 11)]
    GuildBoostTier3,
    #[column(variant = 12)]
    ChannelFollowAdd,
    #[column(variant = 14)]
    GuildDiscoveryDisqualified,
    #[column(variant = 15)]
    GuildDiscoveryRequalified,
    #[column(variant = 16)]
    GuildDiscoveryGracePeriodInitialWarning,
    #[column(variant = 17)]
    GuildDiscoveryGracePeriodFinalWarning,
    #[column(variant = 18)]
    ThreadCreated,
    #[column(variant = 19)]
    Reply,
    #[column(variant = 20)]
    ChatInputCommand,
    #[column(variant = 21)]
    ThreadStarterMessage,
    #[column(variant = 22)]
    GuildInviteReminder,
    #[column(variant = 23)]
    ContextMenuCommand,
    #[column(variant = 24)]
    AutoModerationAction,
    // Unknown(u8) can't be represented — store raw u8 separately if needed
}

// ── Guild ─────────────────────────────────────────────────────────────────────

#[derive(Debug, toasty::Model)]
pub struct Guild {
    #[key]
    pub id: u64,

    pub name: String,
    pub icon: Option<String>,
    pub owner_id: Option<u64>,
    pub description: Option<String>,

    #[has_many]
    pub channels: toasty::Deferred<Vec<Channel>>,
}

// ── Channel ───────────────────────────────────────────────────────────────────

#[derive(Debug, toasty::Model)]
pub struct Channel {
    #[key]
    pub id: u64,

    pub channel_type: u8,
    pub name: Option<String>,
    pub topic: Option<String>,
    pub last_message_id: Option<u64>,
    pub position: Option<u32>,
    pub parent_id: Option<u64>,
    pub nsfw: Option<bool>,
    pub rate_limit_per_user: Option<u32>,

    #[index]
    pub guild_id: Option<u64>,

    #[belongs_to(key = guild_id, references = id)]
    pub guild: toasty::Deferred<Option<Guild>>,

    #[has_many]
    pub messages: toasty::Deferred<Vec<Message>>,
}

// ── User ──────────────────────────────────────────────────────────────────────

#[derive(Debug, toasty::Model)]
pub struct User {
    #[key]
    pub id: u64,

    pub username: String,
    pub discriminator: Option<String>,
    pub global_name: Option<String>,
    pub avatar: Option<String>,
    pub bot: bool,
    pub system: bool,
    pub public_flags: Option<u64>,

    #[has_many(pair = author)]
    pub messages: toasty::Deferred<Vec<Message>>,

    #[has_many]
    pub mentions: toasty::Deferred<Vec<MessageMention>>,
}

// ── Message ───────────────────────────────────────────────────────────────────

#[derive(Debug, toasty::Model)]
pub struct Message {
    #[key]
    pub id: u64,

    #[index]
    pub channel_id: u64,

    #[belongs_to(key = channel_id, references = id)]
    pub channel: toasty::Deferred<Channel>,

    pub guild_id: Option<u64>,

    #[index]
    pub author_id: u64,

    #[belongs_to(key = author_id, references = id)]
    pub author: toasty::Deferred<User>,

    pub content: String,

    /// Unix milliseconds. Convert to/from `OffsetDateTime` at the boundary via
    /// `utils::snowflake_to_unix_ms` / `OffsetDateTime::from_unix_timestamp`.
    /// Switch to `jiff::Timestamp` + the `jiff` feature for native ISO 8601 storage.
    pub timestamp_ms: i64,
    pub edited_timestamp_ms: Option<i64>,

    pub tts: bool,
    pub mention_everyone: bool,
    pub pinned: bool,
    pub webhook_id: Option<u64>,

    /// `MessageType` stored as an integer discriminant via `#[derive(toasty::Embed)]`.
    /// Falls back to a raw `u8` field below for `Unknown(n)` variants.
    pub kind: MessageKind,

    /// Only set when `kind` is `Unknown` — mirrors `MessageType::Unknown(u8)`.
    pub kind_raw: Option<u8>,

    pub application_id: Option<u64>,

    /// Bitfield — see `message_flags` module constants.
    pub flags: Option<u64>,

    /// Self-referential FK for reply chains (`referenced_message`).
    pub referenced_message_id: Option<u64>,

    /// `mention_roles` — Vec<Snowflake> stored as a JSON array of u64 strings.
    /// SQLite: TEXT holding a JSON array via JSON1.
    pub mention_role_ids: Vec<u64>,

    // -------------------------------------------------------------------------
    // Still JSON-serialised — no structured column type available
    // -------------------------------------------------------------------------
    /// `Vec<Embed>` serialised to JSON.
    pub embeds_json: Option<String>,

    /// `Vec<serde_json::Value>` (components v1/v2) serialised to JSON.
    pub components_json: Option<String>,

    /// `serde_json::Value` (poll) serialised to JSON.
    pub poll_json: Option<String>,

    /// `serde_json::Value` (nonce) serialised to JSON.
    pub nonce_json: Option<String>,

    // -------------------------------------------------------------------------
    // Relations
    // -------------------------------------------------------------------------
    #[has_many]
    pub attachments: toasty::Deferred<Vec<Attachment>>,

    #[has_many]
    pub reactions: toasty::Deferred<Vec<Reaction>>,

    #[has_many]
    pub mentions: toasty::Deferred<Vec<MessageMention>>,

    #[has_many]
    pub sticker_items: toasty::Deferred<Vec<StickerItem>>,
}

// ── Attachment ────────────────────────────────────────────────────────────────

#[derive(Debug, toasty::Model)]
pub struct Attachment {
    #[key]
    pub id: u64,

    #[index]
    pub message_id: u64,

    #[belongs_to(key = message_id, references = id)]
    pub message: toasty::Deferred<Message>,

    pub filename: String,
    pub description: Option<String>,
    pub content_type: Option<String>,
    pub size: u64,
    pub url: String,
    pub proxy_url: String,
    pub height: Option<u32>,
    pub width: Option<u32>,
    pub ephemeral: Option<bool>,
    pub duration_secs: Option<f32>, // f32 → REAL in SQLite
    pub waveform: Option<String>,
    pub flags: Option<u64>,
}

// ── Reaction ──────────────────────────────────────────────────────────────────

#[derive(Debug, toasty::Model)]
pub struct Reaction {
    #[key]
    #[auto]
    pub id: u64, // surrogate — Discord reactions have no own ID

    #[index]
    pub message_id: u64,

    #[belongs_to(key = message_id, references = id)]
    pub message: toasty::Deferred<Message>,

    pub count: u32,
    pub me: bool,

    /// `PartialEmoji` flattened: produces columns `emoji_id`, `emoji_name`, `emoji_animated`.
    pub emoji: PartialEmoji,
}

// ── MessageMention (join table: Message ↔ User) ───────────────────────────────

#[derive(Debug, toasty::Model)]
#[table = "message_mentions"]
pub struct MessageMention {
    #[key]
    #[auto]
    pub id: u64,

    #[index]
    pub message_id: u64,

    #[belongs_to(key = message_id, references = id)]
    pub message: toasty::Deferred<Message>,

    #[index]
    pub user_id: u64,

    #[belongs_to(key = user_id, references = id)]
    pub user: toasty::Deferred<User>,
}

// ── StickerItem ───────────────────────────────────────────────────────────────

#[derive(Debug, toasty::Model)]
pub struct StickerItem {
    #[key]
    pub id: u64,

    #[index]
    pub message_id: u64,

    #[belongs_to(key = message_id, references = id)]
    pub message: toasty::Deferred<Message>,

    pub name: String,
    pub format_type: u8,
}
