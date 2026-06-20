use arrow_array::RecordBatch;
use arrow_array::builder::{Float32Builder, ListBuilder};
use arrow_array::{ArrayRef, Int64Array, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use color_eyre::Report;
use eyre::Result;
use fjall::Database;
use lancedb::table::Table;
use std::sync::Arc;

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

mod discord;
mod extract;
mod init;
mod kv_db;
mod models;

use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use kv_db::AppKvDb;

// Avoid musl's default allocator due to lackluster performance
// https://nickb.dev/blog/default-musl-allocator-considered-harmful-to-performance
#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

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
        init::Commands::Embed => {
            let mut model = TextEmbedding::try_new(
                TextInitOptions::new(EmbeddingModel::BGESmallENV15)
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
            let lancedb = lancedb::connect("./tmp/lancedb").execute().await?;
            let mut table = match lancedb.open_table("messages").execute().await {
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

            // Iterate over all tables in the database (one per channel)
            for ch_table_name in appkvdb.db.list_keyspace_names() {
                let chtable = appkvdb.get_table(&ch_table_name)?;
                tracing::info!("Embedding messages for channel: {}", ch_table_name);

                for msg_result in chtable {
                    let msg = msg_result?;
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
                        tracing::info!("Flushing batch of {} messages...", batch.len());
                        add_batch_to_table(&table, batch.clone()).await?;
                        batch.clear();
                    }
                }
            }

            if !batch.is_empty() {
                tracing::info!("Flushing final batch of {} messages...", batch.len());
                add_batch_to_table(&table, batch).await?;
            }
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
