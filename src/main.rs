use color_eyre::Report;
use fjall::Database;

use eyre::Result;

mod discord;
mod extract;
mod init;
mod kv_db;
mod models;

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
            // Placeholder: Implement embedding loop here
            // Example usage of new extract_for_embedding:
            /*
            let extracts = extract::extract_for_embedding(
                "some text",
                |_| Box::pin(async { None }),
                |_| Box::pin(async { None }),
                |_| Box::pin(async { None }),
            ).await;
            */
            todo!("Implement embedding loop");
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
