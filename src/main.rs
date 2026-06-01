use color_eyre::Report;
use fjall::{Database, KeyspaceCreateOptions};
use itertools::Itertools;

use eyre::{Result, WrapErr, eyre};

mod discord;
mod init;

// Avoid musl's default allocator due to lackluster performance
// https://nickb.dev/blog/default-musl-allocator-considered-harmful-to-performance
#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

// Channel IDs for future use
const MSGS: [u64; 6] = [
    1197179023961378856,
    832407655440056381,
    787897571795927040,
    1101854821117599887,
    1101898996726902946,
    1287596943140196374,
];

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct DiscordMessage {
    msg: ::discord::Message,
}

impl std::ops::Deref for DiscordMessage {
    type Target = ::discord::Message;

    fn deref(&self) -> &Self::Target {
        &self.msg
    }
}

impl TryFrom<DiscordMessage> for fjall::Slice {
    type Error = postcard::Error;
    fn try_from(msg: DiscordMessage) -> Result<Self, Self::Error> {
        postcard::to_stdvec(&msg).map(Self::from)
    }
}

impl TryFrom<fjall::Slice> for DiscordMessage {
    type Error = postcard::Error;
    fn try_from(value: fjall::Slice) -> Result<Self, Self::Error> {
        postcard::from_bytes(&value)
    }
}

impl From<::discord::Message> for DiscordMessage {
    fn from(msg: ::discord::Message) -> Self {
        Self { msg }
    }
}

pub struct AppKvDb {
    db: fjall::Database,
}

impl AppKvDb {
    pub fn get_table(&self, table: impl AsRef<str>) -> Result<AppKvTable> {
        Ok(AppKvTable {
            table: self
                .db
                .keyspace(table.as_ref(), KeyspaceCreateOptions::default)?,
        })
    }

    pub fn set(&self, table: impl AsRef<str>, msg: DiscordMessage) -> Result<()> {
        self.get_table(table)?.set(msg.id, msg)
    }

    pub fn set_raw_msg(&self, table: impl AsRef<str>, msg: &::discord::Message) -> Result<()> {
        self.set(table, msg.clone().into())
    }

    pub fn get(
        &self,
        table: impl AsRef<str>,
        id: impl Into<::discord::Snowflake>,
    ) -> Result<Option<DiscordMessage>> {
        self.get_table(table)?.get(id.into())
    }

    /// Follows the reply chain starting from `msg`, returning messages ordered
    /// newest-first (current message at index 0, oldest ancestor last).
    pub fn get_msg_chain(&self, msg: &DiscordMessage) -> Result<Vec<DiscordMessage>> {
        let mut chain = vec![msg.clone()];

        loop {
            // Scope the immutable borrow of `chain` so we can push below.
            let (ch_id, msg_id) = {
                let last = chain.last().unwrap();
                let Some(reply) = &last.message_reference else {
                    break;
                };
                let Some(msg_id) = reply.message_id else {
                    break;
                };
                let ch_id = reply.channel_id.unwrap_or(last.channel_id);
                (ch_id, msg_id)
            };

            let ch_table = self.get_table(ch_id.to_string())?;

            match ch_table.get(msg_id)? {
                Some(parent) => chain.push(parent),
                None => break,
            }
        }

        Ok(chain)
    }

    /// Builds a context string for `msg` that includes:
    /// - The previous message in the channel (if any), for non-reply context.
    /// - The full reply chain, rendered oldest-to-newest with increasing `>>` depth.
    ///
    /// Example output:
    /// ```
    /// [prev channel message]
    /// [root of reply chain]
    /// >> [parent]
    /// >>>> [current message]
    /// ```
    pub fn get_msg_context(&self, msg: &DiscordMessage) -> Result<String> {
        let ch_table = self.get_table(msg.channel_id.to_string())?;

        // Use a range query directly — no need to store a pointer in the message.
        let prevmsg = ch_table.get_prev(msg.id)?;
        let chain_msg = self.get_msg_chain(msg)?;

        // tracing::trace!(prevmsg = ?prevmsg.clone().map(|x| x.to_context_string()), "prevmsg");
        // tracing::trace!(currmsg = ?msg.clone().to_context_string(), "currmsg");

        let second_chain_msg = chain_msg.get(1);
        let chain_msg = if let Some(pm) = &prevmsg
            && let Some(sm) = second_chain_msg
            && pm.id == sm.id
        {
            &chain_msg[..1]
        } else {
            &chain_msg[..]
        };

        let prev_msgstr = prevmsg.map(|p| p.to_context_string());

        let chain_msgstr = chain_msg
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let prefix = "RE: ".repeat(i);
                let padding = "    ".repeat(i);
                let lines = x
                    .to_context_string()
                    .lines()
                    .enumerate()
                    .map(|(i, x)| {
                        if i > 0 {
                            padding.clone() + x
                        } else {
                            prefix.clone() + x
                        }
                    })
                    .join("\n");

                if prefix.is_empty() {
                    x.to_context_string()
                } else {
                    lines
                }
            })
            .rev();

        Ok(prev_msgstr.into_iter().chain(chain_msgstr).join("\n"))
    }
}

#[derive(Clone)]
pub struct AppKvTable {
    table: fjall::Keyspace,
}

impl AppKvTable {
    pub fn get_prev(&self, key: ::discord::Snowflake) -> Result<Option<DiscordMessage>> {
        let mut iter = self.table.range(..key.0.to_be_bytes()).rev();
        Ok(iter
            .next()
            .map(|g| {
                g.value()
                    .map_err(eyre::Report::from)
                    .and_then(|v| DiscordMessage::try_from(v).map_err(eyre::Report::from))
            })
            .transpose()?)
    }

    pub fn get_next(&self, key: ::discord::Snowflake) -> Result<Option<DiscordMessage>> {
        use std::ops::Bound;
        let mut iter = self
            .table
            .range((Bound::Excluded(key.0.to_be_bytes()), Bound::Unbounded));
        Ok(iter
            .next()
            .map(|g| {
                g.value()
                    .map_err(eyre::Report::from)
                    .and_then(|v| DiscordMessage::try_from(v).map_err(eyre::Report::from))
            })
            .transpose()?)
    }

    pub fn get(&self, key: ::discord::Snowflake) -> Result<Option<DiscordMessage>> {
        Ok(self
            .table
            .get(key.0.to_be_bytes())?
            .map(|x| x.try_into())
            .transpose()?)
    }

    pub fn get_oldest(&self) -> Result<Option<DiscordMessage>> {
        self.table
            .first_key_value()
            .map(|g| {
                g.value()
                    .map_err(eyre::Report::from)
                    .and_then(|v| DiscordMessage::try_from(v).map_err(eyre::Report::from))
            })
            .transpose()
    }

    pub fn get_newest(&self) -> Result<Option<DiscordMessage>> {
        self.table
            .last_key_value()
            .map(|g| {
                g.value()
                    .map_err(eyre::Report::from)
                    .and_then(|v| DiscordMessage::try_from(v).map_err(eyre::Report::from))
            })
            .transpose()
    }

    pub fn set(&self, key: ::discord::Snowflake, value: DiscordMessage) -> Result<()> {
        let bytes: fjall::Slice = value.try_into()?;
        self.table.insert(key.0.to_be_bytes(), bytes)?;
        Ok(())
    }
}

pub struct AppKvTableIter {
    inner: fjall::Iter,
}

impl Iterator for AppKvTableIter {
    type Item = Result<DiscordMessage>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|g| {
            g.value()
                .map_err(eyre::Report::from)
                .and_then(|v| DiscordMessage::try_from(v).map_err(eyre::Report::from))
        })
    }
}

impl AppKvTable {
    pub fn iter(&self) -> AppKvTableIter {
        AppKvTableIter {
            inner: self.table.iter(),
        }
    }
}

impl DoubleEndedIterator for AppKvTableIter {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(|g| {
            g.value()
                .map_err(eyre::Report::from)
                .and_then(|v| DiscordMessage::try_from(v).map_err(eyre::Report::from))
        })
    }
}

impl IntoIterator for AppKvTable {
    type Item = Result<DiscordMessage>;
    type IntoIter = AppKvTableIter;

    fn into_iter(self) -> Self::IntoIter {
        AppKvTableIter {
            inner: self.table.iter(),
        }
    }
}

// Also for &AppKvTable so you can iterate without consuming
impl IntoIterator for &AppKvTable {
    type Item = Result<DiscordMessage>;
    type IntoIter = AppKvTableIter;

    fn into_iter(self) -> Self::IntoIter {
        AppKvTableIter {
            inner: self.table.iter(),
        }
    }
}

use regex::Regex;
use std::sync::LazyLock;

static CUSTOM_EMOJI: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<a?:(\w+):\d+>").unwrap());
static MENTIONS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<@!?\d+>").unwrap());
static CHANNEL_MENTIONS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<#\d+>").unwrap());
static ROLE_MENTIONS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<@&\d+>").unwrap());
static URLS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"https?://([^\s/]+)(/\S*)?").unwrap());
static CODE_BLOCKS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"```(?:(\w+)\n)?([\s\S]*?)```").unwrap());
static MARKDOWN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\*\*|__|~~|\|\|").unwrap());

pub struct ExtractedMessage {
    /// Final text ready for embedding
    pub embedding_text: String,
    /// Raw extracted data if you want to store/index separately
    pub emoji_names: Vec<String>,
    pub mentioned_user_ids: Vec<u64>,
    pub mentioned_channel_ids: Vec<u64>,
    pub mentioned_role_ids: Vec<u64>,
    pub urls: Vec<String>,
    pub code_languages: Vec<String>,
}

pub fn extract_for_embedding(
    text: &str,
    // Pass resolved names if you have them, e.g. from your message cache
    resolve_user: impl Fn(u64) -> Option<String>,
    resolve_channel: impl Fn(u64) -> Option<String>,
    resolve_role: impl Fn(u64) -> Option<String>,
) -> ExtractedMessage {
    let mut emoji_names = vec![];
    let mut mentioned_user_ids = vec![];
    let mut mentioned_channel_ids = vec![];
    let mut mentioned_role_ids = vec![];
    let mut urls = vec![];
    let mut code_languages = vec![];

    // Replace custom emoji with their name
    let text = CUSTOM_EMOJI.replace_all(text, |caps: &regex::Captures| {
        let name = caps[1].to_string();
        emoji_names.push(name.clone());
        format!(":{name}:")
    });

    // Replace user mentions with resolved name or generic placeholder
    let text = MENTIONS.replace_all(&text, |caps: &regex::Captures| {
        let id: u64 = caps[0]
            .trim_matches(|c| c == '<' || c == '@' || c == '!' || c == '>')
            .parse()
            .unwrap_or(0);
        mentioned_user_ids.push(id);
        resolve_user(id)
            .map(|name| format!("@{name}"))
            .unwrap_or_else(|| "@user".to_string())
    });

    // Replace channel mentions with resolved name
    let text = CHANNEL_MENTIONS.replace_all(&text, |caps: &regex::Captures| {
        let id: u64 = caps[0]
            .trim_matches(|c| c == '<' || c == '#' || c == '>')
            .parse()
            .unwrap_or(0);
        mentioned_channel_ids.push(id);
        resolve_channel(id)
            .map(|name| format!("#{name}"))
            .unwrap_or_else(|| "#channel".to_string())
    });

    // Replace role mentions with resolved name
    let text = ROLE_MENTIONS.replace_all(&text, |caps: &regex::Captures| {
        let id: u64 = caps[0]
            .trim_matches(|c| c == '<' || c == '@' || c == '&' || c == '>')
            .parse()
            .unwrap_or(0);
        mentioned_role_ids.push(id);
        resolve_role(id)
            .map(|name| format!("@{name}"))
            .unwrap_or_else(|| "@role".to_string())
    });

    // Replace URLs with just the domain (keeps semantic signal, drops noise)
    let text = URLS.replace_all(&text, |caps: &regex::Captures| {
        let full = caps[0].to_string();
        let domain = caps[1].to_string();
        urls.push(full);
        format!("[{domain}]")
    });

    // Replace code blocks with language tag if present
    let text = CODE_BLOCKS.replace_all(&text, |caps: &regex::Captures| {
        let lang = caps.get(1).map(|m| m.as_str()).unwrap_or("code");
        code_languages.push(lang.to_string());
        format!("[{lang} code]")
    });

    // Strip markdown formatting markers, keep the text
    let text = MARKDOWN.replace_all(&text, "");

    ExtractedMessage {
        embedding_text: text.trim().to_string(),
        emoji_names,
        mentioned_user_ids,
        mentioned_channel_ids,
        mentioned_role_ids,
        urls,
        code_languages,
    }
}

#[tracing::instrument]
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Report> {
    init::initialize()?;
    tracing::trace!("Initializing application...");

    tracing::trace!("Opening database at ./tmp/db/...");
    let db = Database::builder("./tmp/db/").open()?;
    tracing::trace!("Database opened.");

    let chan_id = MSGS[1];

    let appkvdb = AppKvDb { db };

    tracing::trace!("Initializing Discord client...");
    let client = discord::get_client(std::env::var("DISCORD_TOKEN")?)?;
    tracing::trace!("Discord client initialized.");

    tracing::trace!("Accessing table for channel {}", chan_id);
    let chtable = appkvdb.get_table(chan_id.to_string())?;
    tracing::trace!("Table accessed.");

    tracing::trace!("Determining last message ID...");
    let mut lastmsg =
        chtable
            .get_oldest()?
            .map(|o| o.id)
            .unwrap_or(::discord::utils::unix_ms_to_snowflake(
                std::time::UNIX_EPOCH.elapsed()?.as_millis() as i64,
                0,
                0,
            )?);
    tracing::trace!("Last message ID determined: {}", lastmsg);

    while let msgs = client.get_messages_before(chan_id, lastmsg, 100).await?
        && !msgs.is_empty()
    {
        // Should be guaranteed from while guard clause
        lastmsg = msgs.last().unwrap().id;

        let msgbefore = ::discord::utils::snowflake_to_utc_datetime(lastmsg)?;
        tracing::trace!(msgcount = msgs.len(), before = %msgbefore, "Adding messages");
        for m in msgs {
            chtable.set(m.id, m.into())?;
        }
    }

    // if chtable.table.is_empty()? {
    //     let msgs = client.get_messages(chan_id, 100).await?;

    //     for m in msgs {
    //         chtable.set(m.id, m.into())?;
    //     }
    // }

    // let tokenizer =
    //     tokenizers::tokenizer::Tokenizer::from_pretrained("BAAI/bge-small-en-v1.5", None)
    //         .map_err(|e| eyre!("Failed to init tokenizer: {e:?}"))?;

    // let mut min = usize::MAX;
    // let mut max = 0;

    // for m in chtable {
    //     if let Ok(m) = m {
    //         let ctx_str = appkvdb.get_msg_context(&m)?;
    //         let extracts = extract_for_embedding(&ctx_str, |_s| None, |_s| None, |_s| None);
    //         let ctx_str = extracts.embedding_text;
    //         let tokens = {
    //             let token_encode = tokenizer
    //                 .encode(ctx_str.clone(), false)
    //                 .map_err(|e| eyre!("Failed to tokenize message: {e:?}"))?;
    //             token_encode.get_tokens().to_vec()
    //         };
    //         let token_count = tokens.len();

    //         min = min.min(token_count);
    //         max = max.max(token_count);

    //         // println!("{ctx_str}\ntokens = {tokens:?}\ntoken count = {token_count}\n");
    //         println!("{ctx_str}\ntoken count = {token_count}\n");
    //     }
    // }

    // println!("min: {min} | max: {max}");

    Ok(())
}
