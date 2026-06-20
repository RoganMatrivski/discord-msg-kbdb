use futures::future::BoxFuture;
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
    pub embedding_text: String,
    pub emoji_names: Vec<String>,
    pub mentioned_user_ids: Vec<u64>,
    pub mentioned_channel_ids: Vec<u64>,
    pub mentioned_role_ids: Vec<u64>,
    pub urls: Vec<String>,
    pub code_languages: Vec<String>,
}

pub async fn extract_for_embedding(
    text: &str,
    resolve_user: impl Fn(u64) -> BoxFuture<'static, Option<String>>,
    resolve_channel: impl Fn(u64) -> BoxFuture<'static, Option<String>>,
    resolve_role: impl Fn(u64) -> BoxFuture<'static, Option<String>>,
) -> ExtractedMessage {
    let mut emoji_names = vec![];
    let mut mentioned_user_ids = vec![];
    let mut mentioned_channel_ids = vec![];
    let mut mentioned_role_ids = vec![];
    let mut urls = vec![];
    let mut code_languages = vec![];

    let mut text = text.to_string();

    // Custom emoji
    for cap in CUSTOM_EMOJI.captures_iter(&text.clone()) {
        emoji_names.push(cap[1].to_string());
    }
    text = CUSTOM_EMOJI.replace_all(&text, ":$1:").to_string();

    // User mentions
    for cap in MENTIONS.captures_iter(&text.clone()) {
        let id: u64 = cap[0]
            .trim_matches(|c| c == '<' || c == '@' || c == '!' || c == '>')
            .parse()
            .unwrap_or(0);
        mentioned_user_ids.push(id);

        let name = resolve_user(id)
            .await
            .map(|n| format!("@{n}"))
            .unwrap_or_else(|| "@user".to_string());

        text = text.replacen(&cap[0], &name, 1);
    }

    // Channel mentions
    for cap in CHANNEL_MENTIONS.captures_iter(&text.clone()) {
        let id: u64 = cap[0]
            .trim_matches(|c| c == '<' || c == '#' || c == '>')
            .parse()
            .unwrap_or(0);
        mentioned_channel_ids.push(id);

        let name = resolve_channel(id)
            .await
            .map(|n| format!("#{n}"))
            .unwrap_or_else(|| "#channel".to_string());

        text = text.replacen(&cap[0], &name, 1);
    }

    // Role mentions
    for cap in ROLE_MENTIONS.captures_iter(&text.clone()) {
        let id: u64 = cap[0]
            .trim_matches(|c| c == '<' || c == '@' || c == '&' || c == '>')
            .parse()
            .unwrap_or(0);
        mentioned_role_ids.push(id);

        let name = resolve_role(id)
            .await
            .map(|n| format!("@{n}"))
            .unwrap_or_else(|| "@role".to_string());

        text = text.replacen(&cap[0], &name, 1);
    }

    // URLs
    for cap in URLS.captures_iter(&text.clone()) {
        urls.push(cap[0].to_string());
        text = text.replacen(&cap[0], &format!("[{}]", &cap[1]), 1);
    }

    // Code blocks
    for cap in CODE_BLOCKS.captures_iter(&text.clone()) {
        let lang = cap.get(1).map(|m| m.as_str()).unwrap_or("code");
        code_languages.push(lang.to_string());
        text = text.replacen(&cap[0], &format!("[{lang} code]"), 1);
    }

    // Markdown
    text = MARKDOWN.replace_all(&text, "").to_string();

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
