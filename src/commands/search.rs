use eyre::Context;

pub async fn run(model: fastembed::EmbeddingModel, q: impl std::fmt::Display) -> eyre::Result<()> {
    tracing::trace!("Init DB");
    let db = crate::statics::db().await?;
    let mut embedder = crate::statics::embedder(Some(model)).await.lock().await;
    tracing::trace!("Embedder get");

    let query = q.to_string();
    let vec_q = embedder.embed(query)?;
    let nearest = db
        .vectors(&embedder.model_name, embedder.dim as usize)
        .await?
        .nearest_to(vec_q, 5)
        .await?;

    for (doc, dst) in nearest {
        let msg_chid = doc.channel_id.0;
        let msgchain = db.get_context(msg_chid, &doc).await?;
        println!("DISTANCE: {dst} | {doc}\nMSG_CHAIN: {msgchain}\n\n");
    }

    Ok(())
}
