impl crate::embedding::Embedder {
    pub async fn get_table(&self) -> eyre::Result<lancedb::Table> {
        tracing::info!("Connecting to LanceDB...");
        let azure_path = std::env::var("AZURE_STORAGE_PATH").unwrap_or("default".into());
        tracing::debug!("Using Azure path {azure_path}");
        let connstr = format!("az://{azure_path}");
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
