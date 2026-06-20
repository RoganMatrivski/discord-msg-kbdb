use color_eyre::Report;
use fjall::Database;

use eyre::Result;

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
                let g_info = futures::future::OptionFuture::from(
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
                        |_role_id| Box::pin(async { None }), // Roles not implemented yet
                    )
                    .await;

                    let embedding = model
                        .embed(vec![extracts.embedding_text], None)
                        .map_err(|e| eyre::eyre!(e))?
                        .pop()
                        .unwrap();

                    // Now we have the processed text, metadata, and the embedding vector
                    // extracts.embedding_text
                    // extracts.emoji_names
                    // embedding // Vec<f32>

                    // TODO:
                    // 2. Store in LanceDB

                    tracing::debug!(msg_id = %msg.id, "Processed message for embedding");
                }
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
