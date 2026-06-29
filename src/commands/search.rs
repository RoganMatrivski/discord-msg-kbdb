pub async fn run(q: impl std::fmt::Display) -> eyre::Result<()> {
    let db = crate::statics::db().await?;
    let mut embedder = crate::statics::embedder().await.lock().await;
    let query = q.to_string();
    let vec_q = embedder.embed(query)?;
    let nearest = db.vectors().nearest_to(vec_q, 5).await?;

    for (doc, dst) in nearest {
        println!("DISTANCE: {dst} | {doc}\n\n");
    }

    Ok(())
}
