use eyre::Context;

impl crate::embedding::Embedder {
    pub async fn get_table(&self) -> eyre::Result<lancedb::Table> {
        let slug_modelstr = slug::slugify(&self.model_name);

        tracing::info!("Connecting to LanceDB...");
        let mut azure_path = std::env::var("AZURE_STORAGE_PATH").unwrap_or("default".into());
        if !azure_path.ends_with('/') {
            azure_path.push('/');
        }
        let connurl = reqwest::Url::parse(&format!("az://{azure_path}"))
            .wrap_err("Failed to parse AZURE_STORAGE_PATH")?
            .join(&slug_modelstr)?;
        let connstr = connurl.as_str();
        tracing::debug!("Using Azure path {connstr}");
        let lancedb = lancedb::connect(&connstr).execute().await?;
        Ok(match lancedb.open_table("messages").execute().await {
            Ok(t) => t,
            Err(_) => {
                lancedb
                    .create_empty_table("messages", self.schema())
                    .execute()
                    .await?
            }
        })
    }
}
