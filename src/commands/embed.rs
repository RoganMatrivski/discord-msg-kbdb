use crate::msg_db::controller::MsgDb;
use color_eyre::Report;
use eyre::Context;
use tokio_util::sync::CancellationToken;

pub async fn run(token: CancellationToken) -> Result<(), Report> {
    tracing::info!("Starting embed command");
    let mut db = crate::statics::db().await?;
    let mut embed = crate::statics::embedder().await.lock().await;
    let model_name = embed.model_name.clone();

    let batch_size = 32;
    let unembedded_total =
        crate::msg_db::msg_fns::get_unembedded_total(&db.conn, &model_name).await?;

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
    while let msgs =
        crate::msg_db::msg_fns::get_unembedded(&db.conn, &model_name, batch_size).await?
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
            .map(|x| (x.id.0, db.get_context(x.id.0, x)))
            .unzip();
        let ctxes = futures::future::try_join_all(ctxes_job).await?;
        tracing::debug!(batch = batch_count, "Successfully fetched contexts");

        let embeds = embed.embed_vec(ctxes)?;
        tracing::debug!(batch = batch_count, "Successfully generated embeddings");

        let tx = db.conn.transaction().await?;
        let vecstore = crate::msg_db::VectorStore::new(&tx, &model_name);

        for (id, embed) in ids.into_iter().zip(embeds) {
            tracing::trace!(message_id = id, "Setting vector for message");
            vecstore.set(id, embed).await?
        }

        tx.commit().await?;
        tracing::debug!(batch = batch_count, "Committed batch");

        pb.inc(batch_size);

        if batch_count % 500 == 0 {
            db.sync_push().await?;
        }
    }

    db.sync_push().await?;

    tracing::info!("Finished embed command");
    Ok(())
}
