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
