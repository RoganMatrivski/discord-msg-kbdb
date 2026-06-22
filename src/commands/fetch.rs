use color_eyre::Report;

use crate::AppState;

pub async fn run(
    AppState {
        client,
        appkvdb,
        cancel_token,
        ..
    }: &AppState,
    channel_ids: Vec<u64>,
) -> Result<(), Report> {
    for chan_id in channel_ids {
        tracing::trace!("Accessing table for channel {}", chan_id);
        let chtable = appkvdb.get_table(chan_id.to_string())?;
        tracing::trace!("Table accessed.");

        let ch_info = client.get_channel(chan_id).await?;
        let _g_info =
            futures::future::OptionFuture::from(ch_info.guild_id.map(|x| client.get_guild(x)))
                .await
                .transpose()?;

        tracing::trace!("Determining last message ID...");
        let mut lastmsg =
            chtable
                .get_oldest()?
                .map(|o| o.id)
                .unwrap_or(::discord::utils::unix_ms_to_snowflake(
                    std::time::UNIX_EPOCH.elapsed()?.as_millis() as i64,
                    0,
                    0,
                )?);
        tracing::trace!("Last message ID determined: {}", lastmsg);

        while let msgs = client.get_messages_before(chan_id, lastmsg, 100).await?
            && !msgs.is_empty()
        {
            if cancel_token.is_cancelled() {
                tracing::info!(channel = %chan_id, "Shutdown requested, stopping fetch");
                break;
            }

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

    Ok(())
}
