use color_eyre::Report;
use tokio_util::sync::CancellationToken;

pub async fn run(model: fastembed::EmbeddingModel, token: CancellationToken) -> Result<(), Report> {
    tracing::info!("Starting embed command");
    let db = crate::statics::db().await?;
    let mut embed = crate::statics::embedder(Some(model)).await.lock().await;
    let model_name = embed.model_name.clone();
    let dim = embed.dim.clone() as usize;

    let table =
        crate::msg_db::msg_fns::ensure_embedding_table(&db.pool, &model_name, dim as i32).await?;
    let vecstore = db.vectors(&model_name, dim).await?;

    // Increased batch size from 32 to 128. Modern embedding libraries (like ONNX/Fastembed)
    // leverage SIMD/GPU parallel matrix multiplication much better with larger batches.
    let batch_size = 128;
    let unembedded_total = crate::msg_db::msg_fns::get_unembedded_total(&db.pool, &table).await?;

    let pb = crate::MPB.add(indicatif::ProgressBar::new(unembedded_total as u64));
    pb.set_style(
        indicatif::ProgressStyle::default_bar()
            .template(
                "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta})",
            )
            .unwrap()
            .progress_chars("#>-"),
    );

    let mut batch_count = 0;
    while let msgs = crate::msg_db::msg_fns::get_unembedded(&db.pool, &table, batch_size).await?
        && !msgs.is_empty()
    {
        if token.is_cancelled() {
            break;
        }
        batch_count += 1;
        tracing::debug!(
            batch = batch_count,
            batch_size = msgs.len(),
            "Processing batch"
        );

        let (ids, ctxes_job): (Vec<_>, Vec<_>) = msgs
            .iter()
            .map(|x| (x.id.0, db.get_context(x.channel_id.0, x)))
            .unzip();
        let ctxes = futures::future::try_join_all(ctxes_job).await?;
        tracing::debug!(batch = batch_count, "Successfully fetched contexts");

        let embeds = embed.embed_vec(ctxes)?;
        tracing::debug!(batch = batch_count, "Successfully generated embeddings");

        vecstore
            .set_batch(ids.into_iter().zip(embeds).collect::<Vec<_>>())
            .await?;

        // for (id, embed) in ids.into_iter().zip(embeds) {
        //     tracing::trace!(message_id = id, "Setting vector for message");
        //     vecstore.set(id, embed).await?
        // }

        tracing::debug!(batch = batch_count, "Committed batch");

        pb.inc(batch_size);
    }

    tracing::info!("Finished embed command");
    Ok(())
}
