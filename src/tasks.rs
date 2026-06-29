use std::sync::{Arc, OnceLock};

use apalis_workflow::WorkflowSink;
use discord::DiscordClient;
use eyre::ContextCompat;
use tokio::sync::{Mutex, OnceCell};

use apalis::prelude::*;
use apalis_postgres::*;

use crate::{
    APP_DIRECTORIES, discord::ReqwestHttpClient, embedder::Embedder, msg_db::controller::MsgDb,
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

async fn save_db(msgs: Vec<::discord::Message>) -> ApalisResult<Vec<::discord::Message>> {
    tracing::trace!("Starting save_db task");

    let mut database = match db().await {
        Ok(db) => {
            tracing::trace!("Successfully accessed DB instance");
            db
        }
        Err(e) => {
            tracing::error!(error = ?e, "Failed to access DB");
            return Err(e.into());
        }
    };

    let tx = database.conn.transaction().await?;

    for msg in msgs.clone() {
        // tracing::trace!("Saving to database: {}", msg.id);

        let msg_id = msg.id.0;
        if let Err(e) = crate::msg_db::msg_fns::save(&tx, msg).await {
            tracing::error!(error = ?e, message_id = msg_id, "Failed to add message to DB");
            return Err(e.into());
        }

        // tracing::trace!(message_id = msg_id, "Successfully added message to DB");
    }

    tx.commit().await?;
    Ok(msgs)
}

async fn get_id_context(msgs: Vec<::discord::Message>) -> ApalisResult<Vec<(u64, String)>> {
    tracing::trace!("Get context");
    Ok(msgs
        .into_iter()
        .map(|msg| (msg.id.0, msg.to_context_string()))
        .collect())
}

async fn embed(messages: Vec<(u64, String)>) -> ApalisResult<()> {
    tracing::trace!(count = messages.len(), "Embedding");

    let embedder = embedder().await;

    // Perform the entire batch processing in a single spawn_blocking call
    let results = tokio::task::spawn_blocking(move || {
        tracing::trace!("Running batch embedding synchronously");
        let mut results = Vec::with_capacity(messages.len());
        let mut embedder = embedder.blocking_lock();
        for (msg_id, msg_ctx) in messages {
            let msg_vec = embedder.embed(msg_ctx)?;
            results.push((msg_id, msg_vec));
        }
        Ok::<_, eyre::Report>(results)
    })
    .await??; // Flatten the Result<Result<...>>

    let mut db = db().await?;
    for (msg_id, msg_vec) in results {
        // tracing::trace!(msg_id, msg_vec_len = msg_vec.len());
        db.vectors().set(msg_id, msg_vec).await?;
    }
    db.push().await?;

    tracing::info!("Task done!");

    Ok(())
}

pub async fn run<I>(ch_ids: I) -> eyre::Result<()>
where
    I: IntoIterator<Item = u64> + Send + 'static,
    <I as IntoIterator>::IntoIter: Send + 'static,
{
    tracing::trace!("Setting up workflow");
    let flow = apalis_workflow::Workflow::new("asdf")
        .and_then(save_db)
        .and_then(get_id_context)
        .and_then(embed);

    tracing::trace!("Setting up storage");
    use apalis_postgres::*;
    let pool = PgPool::connect(&std::env::var("DATABASE_URL")?)
        .await
        .unwrap();
    PostgresStorage::setup(&pool).await.unwrap();
    let storage = PostgresStorage::new(&pool);
    let push_storage = storage.clone();

    tokio::spawn(async move {
        tracing::trace!("Starting channel sync task");
        let client = match discord_client().await {
            Ok(c) => c,
            Err(e) => {
                tracing::error!(error = ?e, "Failed to initialize discord client");
                return;
            }
        };
        let db = match db().await {
            Ok(d) => d,
            Err(e) => {
                tracing::error!(error = ?e, "Failed to initialize db");
                return;
            }
        };
        let mut push_storage = push_storage;
        let mut amt = 2;
        for ch_id in ch_ids {
            tracing::debug!(channel_id = %ch_id, "Syncing channel");
            let mut oldest_id = match db.get_oldest(ch_id).await {
                Ok(o) => o.map(|x| x.id).unwrap_or_else(|| {
                    tracing::info!(channel_id = %ch_id, "No oldest message found, defaulting to now");
                    ::discord::Snowflake::now().unwrap()
                }),
                Err(e) => {
                    tracing::error!(error = ?e, channel_id = %ch_id, "Failed to get oldest message");
                    return;
                }
            };

            loop {
                tracing::trace!(channel_id = %ch_id, after_id = %oldest_id, "Fetching batch");
                let msgs = match client.get_messages_before(ch_id, oldest_id, 100).await {
                    Ok(m) => m,
                    Err(e) => {
                        tracing::error!(error = ?e, channel_id = %ch_id, "Failed to fetch messages");
                        break;
                    }
                };

                if msgs.is_empty() {
                    tracing::debug!(channel_id = %ch_id, "No more messages");
                    break;
                }

                let last_msg_id = msgs.last().unwrap().id.clone();
                tracing::trace!(channel_id = %ch_id, batch_size = msgs.len(), "Processing batch");

                if let Err(e) = push_storage.push_start(msgs).await {
                    tracing::error!(error = ?e, channel_id = %ch_id, "Failed to push message batch");
                    return;
                }

                oldest_id = last_msg_id;
            }
        }
        tracing::trace!("Finished channel sync task");
    });

    tracing::trace!("Setting up worker");
    let worker = WorkerBuilder::new("rtyer3")
        .backend(storage)
        .enable_tracing()
        .build(flow);

    tracing::trace!("Running worker");
    worker.run().await?;

    Ok(())
}
