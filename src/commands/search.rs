use eyre::Context;

pub async fn run(q: impl std::fmt::Display) -> eyre::Result<()> {
    tracing::trace!("Init DB");
    let db = crate::msg_db::controller::MsgDb::new()
        .await
        .wrap_err("Failed to initialize DB")?;
    let embed_opt = fastembed::InitOptions::new(fastembed::EmbeddingModel::NomicEmbedTextV15)
        .with_cache_dir(crate::APP_DIRECTORIES.cache.join("text_embed").clone())
        // .with_execution_providers(execution_providers_for(accel))
        .with_show_download_progress(true);
    let mut embedder =
        crate::embedder::Embedder::new(embed_opt).expect("Failed initializing embedder");
    let query = q.to_string();
    let vec_q = embedder.embed(query)?;
    let nearest = db
        .vectors(&embedder.model_name)
        .nearest_to(vec_q, 5)
        .await?;

    for (doc, dst) in nearest {
        println!("DISTANCE: {dst} | {doc}\n\n");
    }

    Ok(())
}
