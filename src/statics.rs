use std::sync::OnceLock;

use discord::DiscordClient;
use tokio::sync::{Mutex, OnceCell};

use crate::{
    APP_DIRECTORIES, discord::ReqwestHttpClient, embedder::Embedder, msg_db::controller::MsgDb,
    reranker::Reranker,
};

static DB: OnceLock<Mutex<MsgDb>> = OnceLock::new();
pub async fn db() -> eyre::Result<tokio::sync::MutexGuard<'static, MsgDb>> {
    let mutex = DB.get_or_init(|| {
        tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(async {
                tracing::trace!("Init DB");
                let db = MsgDb::new().await.expect("Failed to initialize DB");
                Mutex::new(db)
            })
        })
    });

    Ok(mutex.lock().await)
}

static DISCORD_CLIENT: OnceCell<DiscordClient<ReqwestHttpClient>> = OnceCell::const_new();
pub async fn discord_client() -> eyre::Result<&'static DiscordClient<ReqwestHttpClient>> {
    DISCORD_CLIENT
        .get_or_try_init(|| async {
            crate::discord::get_client(std::env::var("DISCORD_TOKEN")?).map_err(|e| {
                tracing::error!(error = ?e, "Failed to initialize Discord client");
                e
            })
        })
        .await
}

static EMBEDDER: OnceLock<Mutex<Embedder>> = OnceLock::new();
pub async fn embedder(model: Option<fastembed::EmbeddingModel>) -> &'static Mutex<Embedder> {
    tracing::trace!("Init embedder");
    EMBEDDER.get_or_init(|| {
        let embed_opt =
            fastembed::InitOptions::new(model.unwrap_or(fastembed::EmbeddingModel::BGESmallENV15Q))
                .with_cache_dir(APP_DIRECTORIES.cache.join("text_embed").clone())
                .with_execution_providers(crate::accel::execution_providers_for(
                    crate::accel::Accel::Gpu,
                ))
                .with_show_download_progress(true);
        Mutex::new(Embedder::new(embed_opt).expect("Failed initializing embedder"))
    })
}

static RERANKER: OnceLock<Mutex<Reranker>> = OnceLock::new();
pub async fn reranker() -> &'static Mutex<Reranker> {
    tracing::trace!("Init reranker");
    RERANKER.get_or_init(|| {
        let embed_opt =
            fastembed::RerankInitOptions::new(fastembed::RerankerModel::JINARerankerV1TurboEn)
                .with_cache_dir(APP_DIRECTORIES.cache.join("text_embed").clone())
                .with_execution_providers(crate::accel::execution_providers_for(
                    crate::accel::Accel::Gpu,
                ))
                .with_show_download_progress(true);
        Mutex::new(Reranker::new(embed_opt).expect("Failed initializing embedder"))
    })
}
