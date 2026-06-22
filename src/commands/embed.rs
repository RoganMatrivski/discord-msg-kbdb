use color_eyre::Report;
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use indicatif::{ProgressBar, ProgressStyle};

use crate::{
    AppState, MPB,
    accel::{Accel, execution_providers_for},
    discord,
    embedding::{add_batch_to_table, embed_pending, get_max_embedded_id, messages_schema},
    extract, models,
};

pub async fn run(
    AppState {
        cachedir,
        appkvdb,
        client,
        cancel_token,
    }: &AppState,
    accel: Accel,
) -> Result<(), Report> {
    let mut model = TextEmbedding::try_new(
        TextInitOptions::new(EmbeddingModel::BGESmallENV15)
            .with_cache_dir(cachedir.clone())
            .with_execution_providers(execution_providers_for(accel))
            .with_show_download_progress(true),
    )
    .map_err(|e| eyre::eyre!(e))?;

    let schema = messages_schema();

    tracing::info!("Connecting to LanceDB...");
    let azure_path = std::env::var("AZURE_STORAGE_PATH").unwrap_or("default".into());
    tracing::debug!("Using Azure path {azure_path}");
    let connstr = format!("az://{azure_path}");
    let lancedb = lancedb::connect(&connstr).execute().await?;
    let table = match lancedb.open_table("messages").execute().await {
        Ok(t) => t,
        Err(_) => {
            lancedb
                .create_empty_table("messages", schema.clone())
                .execute()
                .await?
        }
    };

    let mut batch: Vec<models::StoredMessage> = Vec::new();
    let batch_size: usize = std::env::var("BATCH_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);

    // Embedding sub-batch: how many texts go into a single
    // model.embed() call. Separate from `batch_size` (the LanceDB
    // write batch) since the optimal size for each differs —
    // embedding wants smallish batches that fit comfortably in
    // memory/compute, LanceDB writes are cheap to make larger.
    let embed_batch_size: usize = std::env::var("EMBED_BATCH_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let mut pending: Vec<models::StoredMessage> = Vec::new();
    let mut pending_texts: Vec<String> = Vec::new();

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

    for (ch_idx, ch_table_name) in channel_names.iter().enumerate() {
        if cancel_token.is_cancelled() {
            tracing::info!(channel = %ch_table_name, "Shutdown requested, stopping message loop");
            break;
        }

        let chtable = appkvdb.get_table(ch_table_name)?;
        let ch_total = chtable.len() as u64;

        let channel_id: u64 = ch_table_name.parse().map_err(|e| {
            eyre::eyre!("channel table name {ch_table_name:?} isn't a valid channel id: {e}")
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
            if cancel_token.is_cancelled() {
                tracing::info!(channel = %ch_table_name, "Shutdown requested, stopping message loop");
                break;
            }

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

            let client_ref = client;
            let extracts = extract::extract_for_embedding(
                &ctx_str,
                |user_id| {
                    let client = client_ref.clone();
                    Box::pin(async move { discord::get_user_name(&client, user_id).await })
                },
                |channel_id| {
                    let client = client_ref.clone();
                    Box::pin(async move { discord::get_channel_name(&client, channel_id).await })
                },
                |_role_id| Box::pin(async { None }),
            )
            .await;

            pending_texts.push(extracts.embedding_text.clone());
            pending.push(models::StoredMessage {
                id: msg.id.0,
                channel_id: msg.channel_id.0,
                author_id: msg.author.id.0,
                author_name: msg.author.username.clone(),
                content: msg.content.clone(),
                embedding_text: extracts.embedding_text,
                vector: Vec::new(), // filled in by embed_pending below
                emoji_names: extracts.emoji_names,
                mentioned_user_ids: extracts.mentioned_user_ids,
                mentioned_channel_ids: extracts.mentioned_channel_ids,
                mentioned_role_ids: extracts.mentioned_role_ids,
                urls: extracts.urls,
                code_languages: extracts.code_languages,
                timestamp_ms: msg.timestamp()?.unix_timestamp_nanos() as i64 / 1_000_000,
            });

            if pending.len() >= embed_batch_size {
                let embedded_now = pending.len() as u64;
                embed_pending(&mut model, &mut pending, &mut pending_texts)?;
                batch.append(&mut pending);

                ch_msg_count += embedded_now;
                total_embedded += embedded_now;
                pb.set_position(ch_skipped_count + ch_msg_count);
                tracing::trace!(
                    channel = %ch_table_name,
                    embedded_now,
                    total_embedded,
                    "Embedded sub-batch"
                );
            }

            if batch.len() >= batch_size {
                let flush_len = batch.len() as u64;
                tracing::info!(
                    channel = %ch_table_name,
                    batch_len = flush_len,
                    total_flushed = total_flushed + flush_len,
                    "Flushing batch to LanceDB"
                );
                pb.set_message(format!(
                    "channel {ch_table_name} ({}/{}) - flushing batch",
                    ch_idx + 1,
                    channel_names.len()
                ));
                let flush_batch = std::mem::take(&mut batch);
                add_batch_to_table(&table, flush_batch).await?;
                total_flushed += flush_len;
                pb.set_message(format!(
                    "channel {ch_table_name} ({}/{})",
                    ch_idx + 1,
                    channel_names.len()
                ));
            }
        }

        // Flush any leftover partial sub-batch so it isn't carried
        // (or dropped) past the end of this channel's loop.
        if !pending.is_empty() {
            let embedded_now = pending.len() as u64;
            embed_pending(&mut model, &mut pending, &mut pending_texts)?;
            batch.append(&mut pending);

            ch_msg_count += embedded_now;
            total_embedded += embedded_now;
            pb.set_position(ch_skipped_count + ch_msg_count);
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

    Ok(())
}
