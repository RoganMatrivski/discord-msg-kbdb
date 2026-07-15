use eyre::{Context, ContextCompat};
use itertools::Itertools;

pub async fn run(model: fastembed::EmbeddingModel, q: impl std::fmt::Display) -> eyre::Result<()> {
    tracing::trace!("Init DB");
    let db = crate::statics::db().await?;
    let mut embedder = crate::statics::embedder(Some(model)).await.lock().await;
    tracing::trace!("Embedder get");
    let mut reranker = crate::statics::reranker().await.lock().await;
    tracing::trace!("Reranker get");

    let query = q.to_string();
    let vec_q = embedder.embed(query.clone())?;
    let nearest = db
        .vectors(&embedder.model_name, embedder.dim as usize)
        .await?
        .nearest_to(vec_q, 100)
        .await?;

    let id_pairs = nearest
        .iter()
        .map(|(msg, _)| (msg.channel_id.0 as i64, msg.id.0 as i64))
        .collect_vec();
    let ctx_map = db.get_context_batch(&id_pairs, 1000).await?;

    let ctx_vec = id_pairs
        .iter()
        .map(|(_, x)| ctx_map.get(x))
        .collect::<Option<Vec<_>>>()
        .wrap_err("UNEXPECTED: Cannot find all context for batch")?;

    let ranked_msg = reranker
        .rerank(query.as_str(), &ctx_vec)?
        .into_iter()
        .map(|x| nearest.get(x.1))
        .take(10)
        .collect::<Option<Vec<_>>>()
        .wrap_err("UNEXPECTED: Failed to get ranked message")?;

    for (doc, dst) in ranked_msg {
        let msg_chid = doc.channel_id.0;
        let msgchain = db.get_context(msg_chid, &doc).await?;
        println!("DISTANCE: {dst} | {doc}\nMSG_CHAIN: {msgchain}\n\n");
    }

    Ok(())
}
