use arrow_array::RecordBatch;
use arrow_array::builder::{Float32Builder, ListBuilder};
use arrow_array::{Array, ArrayRef, Int64Array, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use color_eyre::Report;
use eyre::Result;
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use fjall::Database;
use indicatif::{ProgressBar, ProgressStyle};
use kv_db::AppKvDb;
use lancedb::table::Table;
use std::io::Stderr;
use std::sync::{Arc, LazyLock};

use crate::init::ProgressBarLogWriter;

mod discord;
mod extract;
mod init;
mod kv_db;
mod models;

/// Embedding acceleration backend. Defaults to CPU; wire this up to a CLI
/// flag / env var to let the user opt into GPU acceleration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Accel {
    #[default]
    Cpu,
    Gpu,
}

/// Builds the execution-provider list for the given acceleration choice.
///
/// `ort` registers EPs in the order given and falls back automatically:
/// if an EP doesn't support an op (or fails to register at all), it falls
/// through to the next one in the list, and finally to plain CPU if every
/// GPU EP fails. So we just put the GPU EP first (when requested) and let
/// `ort` handle the fallback — no need to hard-branch on success/failure.
///
/// - Linux: WebGPU (backs onto Vulkan/OpenGL via Mesa) first, then CPU.
/// - Windows: DirectML first, then CPU.
/// - `Accel::Cpu` / unsupported OS: empty list -> CPU only.
fn execution_providers_for(
    accel: Accel,
) -> Vec<ort::execution_providers::ExecutionProviderDispatch> {
    let mut providers = Vec::new();

    if accel == Accel::Gpu {
        #[cfg(target_os = "linux")]
        {
            use ort::ep::WebGPU;
            tracing::info!("GPU acceleration requested: trying WebGPU execution provider (Linux)");
            providers.push(WebGPU::default().into());
        }

        #[cfg(target_os = "windows")]
        {
            use ort::ep::DirectML;
            tracing::info!(
                "GPU acceleration requested: trying DirectML execution provider (Windows)"
            );
            providers.push(DirectML::default().into());
        }

        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            tracing::warn!(
                "GPU acceleration requested but no execution provider is wired up for this OS; using CPU"
            );
        }
    }

    // No explicit CPU EP needed here: ort falls back to CPU automatically
    // for any op/EP the list above doesn't cover.
    providers
}

async fn add_batch_to_table(table: &Table, msgs: Vec<models::StoredMessage>) -> Result<(), Report> {
    let id_array = UInt64Array::from_iter(msgs.iter().map(|m| m.id));
    let channel_id_array = UInt64Array::from_iter(msgs.iter().map(|m| m.channel_id));
    let author_id_array = UInt64Array::from_iter(msgs.iter().map(|m| m.author_id));
    let author_name_array =
        StringArray::from_iter(msgs.iter().map(|m| Some(m.author_name.as_str())));
    let content_array = StringArray::from_iter(msgs.iter().map(|m| Some(m.content.as_str())));
    let embedding_text_array =
        StringArray::from_iter(msgs.iter().map(|m| Some(m.embedding_text.as_str())));

    // Construct ListArray for vector: Vec<f32>
    let mut builder = ListBuilder::new(Float32Builder::new());
    for m in &msgs {
        for &val in &m.vector {
            builder.values().append_value(val);
        }
        builder.append(true);
    }
    let vector_array = builder.finish();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new("channel_id", DataType::UInt64, false),
        Field::new("author_id", DataType::UInt64, false),
        Field::new("author_name", DataType::Utf8, false),
        Field::new("content", DataType::Utf8, false),
        Field::new("embedding_text", DataType::Utf8, false),
        Field::new(
            "vector",
            DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
            false,
        ),
        Field::new("timestamp_ms", DataType::Int64, false),
    ]));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(id_array) as ArrayRef,
            Arc::new(channel_id_array) as ArrayRef,
            Arc::new(author_id_array) as ArrayRef,
            Arc::new(author_name_array) as ArrayRef,
            Arc::new(content_array) as ArrayRef,
            Arc::new(embedding_text_array) as ArrayRef,
            Arc::new(vector_array) as ArrayRef,
            Arc::new(Int64Array::from_iter(msgs.iter().map(|m| m.timestamp_ms))) as ArrayRef,
        ],
    )?;

    table.add(batch).execute().await?;
    Ok(())
}

async fn get_max_embedded_id(table: &Table, channel_id: u64) -> Result<Option<u64>, Report> {
    use futures::TryStreamExt;
    use lancedb::query::{ExecutableQuery, QueryBase, Select};

    let mut stream = table
        .query()
        .only_if(format!("channel_id = {channel_id}"))
        .select(Select::columns(&["id"]))
        .execute()
        .await?;

    let mut max_id: Option<u64> = None;
    while let Some(record_batch) = stream.try_next().await? {
        let id_col = record_batch
            .column_by_name("id")
            .ok_or_else(|| eyre::eyre!("query result missing 'id' column"))?
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| eyre::eyre!("'id' column was not UInt64"))?;

        for i in 0..id_col.len() {
            if id_col.is_valid(i) {
                let v = id_col.value(i);
                max_id = Some(max_id.map_or(v, |m| m.max(v)));
            }
        }
    }

    Ok(max_id)
}

// Avoid musl's default allocator due to lackluster performance
// https://nickb.dev/blog/default-musl-allocator-considered-harmful-to-performance
#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub static MPB: LazyLock<ProgressBarLogWriter<Stderr>> =
    LazyLock::new(|| ProgressBarLogWriter::default());

#[tracing::instrument]
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Report> {
    let args = init::initialize()?;
    tracing::trace!("Initializing application...");

    tracing::trace!("Opening database at ./tmp/db/...");
    let db = Database::builder("./tmp/db/").open()?;
    tracing::trace!("Database opened.");

    let appkvdb = AppKvDb { db };

    tracing::trace!("Initializing Discord client...");
    let client = discord::get_client(std::env::var("DISCORD_TOKEN")?, appkvdb.clone())?;
    tracing::trace!("Discord client initialized.");

    match args.command {
        init::Commands::Fetch { channel_ids } => {
            for chan_id in channel_ids {
                tracing::trace!("Accessing table for channel {}", chan_id);
                let chtable = appkvdb.get_table(chan_id.to_string())?;
                tracing::trace!("Table accessed.");

                let ch_info = client.get_channel(chan_id).await?;
                let _g_info = futures::future::OptionFuture::from(
                    ch_info.guild_id.map(|x| client.get_guild(x)),
                )
                .await
                .transpose()?;

                tracing::trace!("Determining last message ID...");
                let mut lastmsg = chtable.get_oldest()?.map(|o| o.id).unwrap_or(
                    ::discord::utils::unix_ms_to_snowflake(
                        std::time::UNIX_EPOCH.elapsed()?.as_millis() as i64,
                        0,
                        0,
                    )?,
                );
                tracing::trace!("Last message ID determined: {}", lastmsg);

                while let msgs = client.get_messages_before(chan_id, lastmsg, 100).await?
                    && !msgs.is_empty()
                {
                    // Should be guaranteed from while guard clause
                    let last_id = msgs.last().unwrap().id;

                    let msgbefore = ::discord::utils::snowflake_to_utc_datetime(last_id)?;
                    tracing::trace!(msgcount = msgs.len(), before = %msgbefore, "Adding messages");
                    for m in msgs {
                        chtable.set(m.id, m.into())?;
                    }
                    lastmsg = last_id;
                }
            }
        }
        init::Commands::Embed { accel } => {
            // Default to CPU; this is a placeholder until wired to a CLI flag / env var.
            let accel = if accel { Accel::Gpu } else { Accel::Cpu };

            let mut model = TextEmbedding::try_new(
                TextInitOptions::new(EmbeddingModel::BGESmallENV15)
                    .with_execution_providers(execution_providers_for(accel))
                    .with_show_download_progress(true),
            )
            .map_err(|e| eyre::eyre!(e))?;

            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::UInt64, false),
                Field::new("channel_id", DataType::UInt64, false),
                Field::new("author_id", DataType::UInt64, false),
                Field::new("author_name", DataType::Utf8, false),
                Field::new("content", DataType::Utf8, false),
                Field::new("embedding_text", DataType::Utf8, false),
                Field::new(
                    "vector",
                    DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
                    false,
                ),
                Field::new("timestamp_ms", DataType::Int64, false),
            ]));

            tracing::info!("Connecting to LanceDB...");
            let azure_path = std::env::var("AZURE_STORAGE_PATH").unwrap_or("default".into());
            tracing::debug!("Using Azure path {azure_path}");
            let connstr = format!("az://{azure_path}");
            let lancedb = lancedb::connect(&connstr).execute().await?;
            let table = match lancedb.open_table("messages").execute().await {
                Ok(t) => t,
                Err(_) => {
                    // Initialize with first batch if table is empty
                    lancedb
                        .create_empty_table("messages", schema.clone())
                        .execute()
                        .await?
                }
            };

            let mut batch = Vec::new();
            let batch_size = 500;

            let channel_names: Vec<String> = appkvdb
                .db
                .list_keyspace_names()
                .into_iter()
                .map(|s| s.to_string())
                .collect();
            tracing::info!(
                channel_count = channel_names.len(),
                "Found channels to embed"
            );

            let mut total_embedded: u64 = 0;
            let mut total_flushed: u64 = 0;
            let overall_start = std::time::Instant::now();

            // Iterate over all tables in the database (one per channel)
            for (ch_idx, ch_table_name) in channel_names.iter().enumerate() {
                let chtable = appkvdb.get_table(ch_table_name)?;
                let ch_total = chtable.len() as u64;

                let channel_id: u64 = ch_table_name.parse().map_err(|e| {
                    eyre::eyre!(
                        "channel table name {ch_table_name:?} isn't a valid channel id: {e}"
                    )
                })?;

                // Resume support: skip messages we've already embedded for this
                // channel (snowflake ids are monotonically increasing, and the
                // kv table iterates in ascending key order), so an aborted run
                // doesn't redo embedding work it already finished.
                let resume_after_id = get_max_embedded_id(&table, channel_id).await?;
                let ch_skip_estimate = resume_after_id
                    .map(|id| chtable.count_up_to(::discord::Snowflake(id)) as u64)
                    .unwrap_or(0);

                tracing::info!(
                    channel = %ch_table_name,
                    channel_index = ch_idx + 1,
                    channel_total = channel_names.len(),
                    message_count = ch_total,
                    resume_after_id,
                    skip_estimate = ch_skip_estimate,
                    "Embedding messages for channel"
                );

                if ch_skip_estimate > 0 {
                    tracing::info!(
                        channel = %ch_table_name,
                        skip_estimate = ch_skip_estimate,
                        resume_after_id,
                        "Resuming: skipping already-embedded messages for this channel"
                    );
                }

                let pb = MPB.add(ProgressBar::new(ch_total));
                pb.set_style(
                    ProgressStyle::with_template(
                        "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({per_sec}, eta {eta}) {msg}",
                    )
                    .unwrap()
                    .progress_chars("#>-"),
                );
                pb.enable_steady_tick(std::time::Duration::from_millis(120));
                pb.set_message(format!(
                    "channel {ch_table_name} ({}/{})",
                    ch_idx + 1,
                    channel_names.len()
                ));

                let mut ch_msg_count: u64 = 0;
                let mut ch_skipped_count: u64 = 0;
                let mut logged_skip_done = false;
                for msg_result in chtable {
                    let msg = msg_result?;

                    if let Some(resume_id) = resume_after_id
                        && msg.id.0 <= resume_id
                    {
                        ch_skipped_count += 1;
                        pb.set_position(ch_skipped_count);
                        continue;
                    }

                    if resume_after_id.is_some() && !logged_skip_done {
                        logged_skip_done = true;
                        tracing::info!(
                            channel = %ch_table_name,
                            skipped_count = ch_skipped_count,
                            "Finished skipping already-embedded messages, resuming embedding"
                        );
                    }

                    let ctx_str = appkvdb.get_msg_context(&msg)?;

                    // Use the new async extraction with JIT fetching
                    let client_ref = &client;
                    let extracts = extract::extract_for_embedding(
                        &ctx_str,
                        |user_id| {
                            let client = client_ref.clone();
                            Box::pin(async move { discord::get_user_name(&client, user_id).await })
                        },
                        |channel_id| {
                            let client = client_ref.clone();
                            Box::pin(
                                async move { discord::get_channel_name(&client, channel_id).await },
                            )
                        },
                        |_role_id| Box::pin(async { None }),
                    )
                    .await;

                    let embedding = model
                        .embed(vec![extracts.embedding_text.clone()], None)
                        .map_err(|e| eyre::eyre!(e))?
                        .pop()
                        .unwrap();

                    ch_msg_count += 1;
                    total_embedded += 1;
                    pb.set_position(ch_skipped_count + ch_msg_count);
                    tracing::trace!(
                        channel = %ch_table_name,
                        msg_id = msg.id.0,
                        total_embedded,
                        "Embedded message"
                    );

                    batch.push(models::StoredMessage {
                        id: msg.id.0,
                        channel_id: msg.channel_id.0,
                        author_id: msg.author.id.0,
                        author_name: msg.author.username.clone(),
                        content: msg.content.clone(),
                        embedding_text: extracts.embedding_text,
                        vector: embedding,
                        emoji_names: extracts.emoji_names,
                        mentioned_user_ids: extracts.mentioned_user_ids,
                        mentioned_channel_ids: extracts.mentioned_channel_ids,
                        mentioned_role_ids: extracts.mentioned_role_ids,
                        urls: extracts.urls,
                        code_languages: extracts.code_languages,
                        timestamp_ms: msg.timestamp()?.unix_timestamp_nanos() as i64 / 1_000_000,
                    });

                    if batch.len() >= batch_size {
                        tracing::info!(
                            channel = %ch_table_name,
                            batch_len = batch.len(),
                            total_flushed = total_flushed + batch.len() as u64,
                            "Flushing batch to LanceDB"
                        );
                        pb.set_message(format!(
                            "channel {ch_table_name} ({}/{}) - flushing batch",
                            ch_idx + 1,
                            channel_names.len()
                        ));
                        add_batch_to_table(&table, batch.clone()).await?;
                        total_flushed += batch.len() as u64;
                        batch.clear();
                        pb.set_message(format!(
                            "channel {ch_table_name} ({}/{})",
                            ch_idx + 1,
                            channel_names.len()
                        ));
                    }
                }

                pb.finish_with_message(format!(
                    "channel {ch_table_name} done ({ch_msg_count} embedded, {ch_skipped_count} skipped)"
                ));
                tracing::info!(
                    channel = %ch_table_name,
                    channel_index = ch_idx + 1,
                    channel_total = channel_names.len(),
                    embedded_count = ch_msg_count,
                    skipped_count = ch_skipped_count,
                    "Finished embedding channel"
                );
            }

            if !batch.is_empty() {
                let final_batch_len = batch.len() as u64;
                tracing::info!("Flushing final batch of {} messages...", final_batch_len);
                add_batch_to_table(&table, batch).await?;
                total_flushed += final_batch_len;
            }

            tracing::info!(
                total_embedded,
                total_flushed,
                elapsed_secs = overall_start.elapsed().as_secs_f64(),
                "Embedding process complete"
            );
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
