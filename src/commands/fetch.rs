use crate::{discord::ReqwestHttpClient, msg_db::controller::MsgDb};
use color_eyre::Report;
use discord::DiscordClient;
use tokio_util::sync::CancellationToken;

pub async fn run<I>(channel_ids: I, token: CancellationToken) -> Result<(), Report>
where
    I: IntoIterator<Item = u64> + Send + 'static,
    <I as IntoIterator>::IntoIter: Send + 'static,
{
    for id in channel_ids {
        if token.is_cancelled() {
            break;
        }
        run_id(id, token.clone()).await?;
    }
    Ok(())
}

pub async fn run_id(ch_id: u64, token: CancellationToken) -> eyre::Result<()> {
    tracing::trace!("Init DB");
    let mut db = crate::statics::db().await?;
    tracing::trace!("Init discord client");
    let client = crate::statics::discord_client().await?;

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

    fill(
        &client,
        &mut db,
        ch_id,
        oldest_id,
        Direction::Before,
        token.clone(),
    )
    .await?;

    if let Some(newest_id) = newest_id {
        fill(&client, &mut db, ch_id, newest_id, Direction::After, token).await?;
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
    token: CancellationToken,
) -> eyre::Result<()> {
    loop {
        if token.is_cancelled() {
            return Ok(());
        }
        match dir {
            Direction::Before => {
                tracing::debug!(channel_id = %ch_id, before_id = %cursor, "Fetching batch")
            }
            Direction::After => {
                tracing::debug!(channel_id = %ch_id, after_id = %cursor, "Fetching batch")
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

        // Discord always returns messages newest -> oldest, regardless of
        // whether `before` or `after` was used. So:
        // - Before: keep walking backward -> advance cursor to the oldest id (last)
        // - After:  keep walking forward  -> advance cursor to the newest id (first)
        let next_cursor = match dir {
            Direction::Before => msgs.last().unwrap().id,
            Direction::After => msgs.first().unwrap().id,
        };

        tracing::trace!(channel_id = %ch_id, batch_size = msgs.len(), "Processing batch");
        db.add_batch(msgs).await?;
        cursor = next_cursor;
    }
    Ok(())
}
