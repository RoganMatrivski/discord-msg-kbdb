use crate::msg_db::controller::MsgDb;
use color_eyre::Report;
use eyre::Context;
use tokio_util::sync::CancellationToken;

pub async fn run(token: CancellationToken) -> Result<(), Report> {
    tracing::info!("Starting embed command");
    tracing::trace!("Init DB");
    let mut db = MsgDb::new().await.wrap_err("Failed to initialize DB")?;
    let embed_opt = fastembed::InitOptions::new(fastembed::EmbeddingModel::NomicEmbedTextV15)
        .with_cache_dir(crate::APP_DIRECTORIES.cache.join("text_embed").clone())
        // .with_execution_providers(execution_providers_for(accel))
        .with_show_download_progress(true);
    let mut embed =
        crate::embedder::Embedder::new(embed_opt).expect("Failed initializing embedder");
    let model_name = embed.model_name.clone();

    let mut batch_count = 0;
    while let msgs = db.get_unembedded(32).await?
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
    }

    tracing::info!("Finished embed command");
    Ok(())
}
