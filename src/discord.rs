// ---------------------------------------------------------------------------
// Reqwest implementation
// ---------------------------------------------------------------------------

use std::future::Future;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::kv_db::AppKvDb;
use backon::{ExponentialBuilder, Retryable};
use discord::{Channel, DiscordClient, HttpClient, User};
use eyre::{Result, eyre};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct CachedResponse<T> {
    data: T,
    timestamp: u64,
}

/// A thin newtype so callers construct it with auth headers already set,
/// then hand it to `DiscordClient::new`.
#[derive(Clone)]
pub struct ReqwestHttpClient {
    client: reqwest::Client,
    kv_db: AppKvDb,
}

impl ReqwestHttpClient {
    /// Build a client with a pre-set Authorization header.
    pub fn with_bearer_token(token: impl AsRef<str>, kv_db: AppKvDb) -> Result<Self> {
        use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue, USER_AGENT};

        let mut headers = HeaderMap::new();
        headers.insert(
            USER_AGENT,
            HeaderValue::from_static("DiscordOccasionalMsgFetcher (reqwest, v0.1)"),
        );
        headers.insert(
            AUTHORIZATION,
            HeaderValue::from_str(token.as_ref()).map_err(|e| eyre!("invalid token: {e}"))?,
        );

        Ok(Self {
            client: reqwest::Client::builder()
                .default_headers(headers)
                .build()?,
            kv_db,
        })
    }
}

async fn do_request<T>(
    client: &reqwest::Client,
    url: &str,
) -> std::result::Result<T, discord::Error>
where
    T: serde::de::DeserializeOwned + Send,
{
    let resp =
        client.get(url).send().await.map_err(|e| {
            discord::Error::Reqwest(format!("Failed to send Discord request: {e:?}"))
        })?;

    let status = resp.status();
    if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
        let retry_after = resp
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|h| h.to_str().ok())
            .and_then(|s| s.parse::<f64>().ok()) // Discord sometimes sends floats for seconds
            .map(|f| Duration::from_secs_f64(f))
            .unwrap_or(Duration::from_secs(5));
        return Err(discord::Error::RateLimited { retry_after });
    }

    if !status.is_success() {
        return Err(discord::Error::HttpStatus(status.as_u16()));
    }

    Ok(resp
        .json::<T>()
        .await
        .map_err(|e| discord::Error::Reqwest(format!("Failed to parse Discord request: {e:?}")))?)
}

impl HttpClient for ReqwestHttpClient {
    fn get_json<T>(
        &self,
        url: &str,
    ) -> impl Future<Output = std::result::Result<T, discord::Error>> + Send
    where
        T: serde::de::DeserializeOwned + serde::Serialize + Clone + Send,
    {
        let client = self.client.clone();
        let kv_db = self.kv_db.clone();
        let url = url.to_string();
        let ttl = Duration::from_secs(6 * 3600); // 6 hours

        async move {
            let cache_table = "http_cache";

            // Attempt to retrieve from cache
            if let Ok(table) = kv_db.get_table(cache_table) {
                if let Ok(Some(cached_bytes)) = table.table.get(url.as_bytes()) {
                    if let Ok(cached) = postcard::from_bytes::<CachedResponse<T>>(&cached_bytes) {
                        let now = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap()
                            .as_secs();
                        if now - cached.timestamp < ttl.as_secs() {
                            return Ok(cached.data);
                        }
                    }
                }
            }

            let request = || do_request::<T>(&client, &url);
            let result = request
                .retry(
                    ExponentialBuilder::default()
                        .with_min_delay(Duration::from_secs(1))
                        .with_factor(2.0)
                        .with_max_delay(Duration::from_secs(60))
                        .with_max_times(10),
                )
                .when(|e| {
                    matches!(
                        e,
                        discord::Error::RateLimited { .. } | discord::Error::HttpStatus(500..=599)
                    )
                })
                .adjust(|e, dur| {
                    if let discord::Error::RateLimited { retry_after } = e {
                        Some(*retry_after)
                    } else {
                        dur
                    }
                })
                .notify(|e, dur| {
                    tracing::warn!(
                        "Retrying Discord request in {:?} due to error: {:?}",
                        dur,
                        e
                    );
                })
                .await?;

            // Store in cache
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs();
            let cached = CachedResponse {
                data: result.clone(),
                timestamp: now,
            };
            if let Ok(encoded) = postcard::to_stdvec(&cached) {
                let _ = kv_db
                    .get_table(cache_table)
                    .map(|t| t.table.insert(url.as_bytes(), encoded));
            }

            Ok(result)
        }
    }
}

pub async fn get_user_name(
    client: &DiscordClient<ReqwestHttpClient>,
    user_id: u64,
) -> Option<String> {
    client.get_user(user_id).await.ok().map(|u| u.username)
}

pub async fn get_channel_name(
    client: &DiscordClient<ReqwestHttpClient>,
    channel_id: u64,
) -> Option<String> {
    client
        .get_channel(channel_id)
        .await
        .ok()
        .and_then(|c| c.name)
}

pub fn get_client(
    token: impl AsRef<str>,
    kv_db: AppKvDb,
) -> Result<DiscordClient<ReqwestHttpClient>> {
    Ok(DiscordClient::new(ReqwestHttpClient::with_bearer_token(
        token, kv_db,
    )?))
}
