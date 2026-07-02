use crate::{discord::ReqwestHttpClient, msg_db::controller::MsgDb};
use color_eyre::Report;
use discord::DiscordClient;
use eyre::Context;

pub async fn run<I>(channel_ids: I) -> Result<(), Report>
where
    I: IntoIterator<Item = u64> + Send + 'static,
    <I as IntoIterator>::IntoIter: Send + 'static,
{
    for id in channel_ids {
        run_id(id).await?;
    }
    Ok(())
}

pub async fn run_id(ch_id: u64) -> eyre::Result<()> {
    tracing::trace!("Init DB");
    let mut db = MsgDb::new().await.wrap_err("Failed to initialize DB")?;
    tracing::trace!("Init discord client");
    let client = crate::discord::get_client(std::env::var("DISCORD_TOKEN")?)?;

    let oldest_id = db
        .get_oldest(ch_id)
        .await
        .inspect_err(|e| {
            tracing::error!(error = ?e, channel_id = %ch_id, "Failed to get oldest message");
        })?
        .map_or_else(
            || {
                tracing::info!(channel_id = %ch_id, "No oldest message found, defaulting to now");
                ::discord::Snowflake::now().unwrap()
            },
            |x| x.id,
        );
    let newest_id = db
        .get_newest(ch_id)
        .await
        .inspect_err(|e| {
            tracing::error!(error = ?e, channel_id = %ch_id, "Failed to get newest message");
        })?
        .map(|x| x.id);

    fill(&client, &mut db, ch_id, oldest_id, Direction::Before).await?;

    if let Some(newest_id) = newest_id {
        fill(&client, &mut db, ch_id, newest_id, Direction::After).await?;
    }

    Ok(())
}

enum Direction {
    Before,
    After,
}

async fn fill(
    client: &DiscordClient<ReqwestHttpClient>,
    db: &mut MsgDb,
    ch_id: u64,
    mut cursor: ::discord::Snowflake,
    dir: Direction,
) -> eyre::Result<()> {
    loop {
        match dir {
            Direction::Before => {
                tracing::trace!(channel_id = %ch_id, before_id = %cursor, "Fetching batch")
            }
            Direction::After => {
                tracing::trace!(channel_id = %ch_id, after_id = %cursor, "Fetching batch")
            }
        };
        let fetch = match dir {
            Direction::Before => client.get_messages_before(ch_id, cursor, 100).await,
            Direction::After => client.get_messages_after(ch_id, cursor, 100).await,
        };
        let msgs = match fetch {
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
        tracing::debug!(
            channel_id = %ch_id,
            first_id = %msgs.first().unwrap().id,
            last_id = %msgs.last().unwrap().id,
            count = msgs.len(),
            "batch fetched"
        );
        let last_msg_id = msgs.last().unwrap().id;
        tracing::trace!(channel_id = %ch_id, batch_size = msgs.len(), "Processing batch");

        let mut tx = db.conn.transaction().await?;
        for msg in msgs {
            crate::msg_db::msg_fns::save(&mut tx, msg).await?;
        }
        tx.commit().await?;
        if crate::msg_db::controller::get_turso_auths().is_some() {
            db.push().await?;
        }

        cursor = last_msg_id;
    }
    Ok(())
}
