use std::sync::OnceLock;

use apalis::prelude::*;
use discord::DiscordClient;
use eyre::ContextCompat;
use tokio::sync::{Mutex, OnceCell};

use crate::{
    APP_DIRECTORIES, discord::ReqwestHttpClient, embedder::Embedder, msg_db::controller::MsgDb,
};

static DB: OnceCell<MsgDb> = OnceCell::const_new();
async fn db() -> eyre::Result<&'static MsgDb> {
    tracing::trace!("Init DB");
    DB.get_or_try_init(|| async { MsgDb::new().await }).await
}

static DISCORD_CLIENT: OnceCell<DiscordClient<ReqwestHttpClient>> = OnceCell::const_new();
async fn discord_client() -> eyre::Result<&'static DiscordClient<ReqwestHttpClient>> {
    DISCORD_CLIENT
        .get_or_try_init(|| async { crate::discord::get_client(std::env::var("DISCORD_TOKEN")?) })
        .await
}

static EMBEDDER: OnceLock<Mutex<Embedder>> = OnceLock::new();
async fn embedder() -> &'static Mutex<Embedder> {
    tracing::trace!("Init embedder");
    EMBEDDER.get_or_init(|| {
        {
            let embed_opt = fastembed::InitOptions::new(fastembed::EmbeddingModel::BGESmallENV15)
                .with_cache_dir(APP_DIRECTORIES.cache.join("text_embed").clone())
                // .with_execution_providers(execution_providers_for(accel))
                .with_show_download_progress(true);
            Mutex::new(Embedder::new(embed_opt).expect("Failed initializing embedder"))
        }
    })
}

type ApalisResult<T> = Result<T, BoxDynError>;

async fn save_db(msg_ser: String) -> ApalisResult<u64> {
    tracing::trace!("Saving DB task");
    let msg: ::discord::Message = serde_json::from_str(&msg_ser)?;
    let msg_id = msg.id.0;
    db().await?.add(msg).await?;
    Ok(msg_id)
}

async fn get_id_context(msg_id: u64) -> ApalisResult<(u64, String)> {
    tracing::trace!("Get context");
    let msg = db()
        .await?
        .get(msg_id)
        .await?
        .wrap_err("Failed to get message")?;

    Ok((msg.id.0, msg.to_context_string()))
}

async fn embed((msg_id, msg_ctx): (u64, String)) -> ApalisResult<()> {
    tracing::trace!("Embedding");
    let msg_vec = tokio::task::spawn_blocking(|| async {
        tracing::trace!("Entering spawn_blocking");
        let embedder = embedder().await.lock();
        embedder.await.embed(msg_ctx)
    })
    .await?
    .await?;

    tracing::trace!(msg_vec_len = msg_vec.len());

    let db = db().await?;
    db.vectors().set(msg_id, msg_vec).await?;
    db.push().await?;

    tracing::info!("Task done!");

    Ok(())
}

use serde_json::Value;

pub async fn run(msg_ser: String) -> eyre::Result<()> {
    tracing::trace!("Setting up workflow");
    let flow = apalis_workflow::Workflow::new("asdf")
        .and_then(save_db)
        .and_then(get_id_context)
        .and_then(embed);

    tracing::trace!("Setting up storage");
    let mut in_memory = apalis_file_storage::JsonStorage::<Value>::new_temp().unwrap();
    in_memory.push(Value::String(msg_ser)).await?;

    tracing::trace!("Setting up worker");
    let worker = WorkerBuilder::new("asdfsdf")
        .backend(in_memory)
        .enable_tracing()
        .build(flow);

    tracing::trace!("Running worker");
    worker.run().await?;

    Ok(())
}
