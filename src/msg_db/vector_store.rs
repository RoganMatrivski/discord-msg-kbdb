use ::discord;

pub struct VectorStore {
    pool: sqlx::PgPool,
    table_name: String,
}

impl VectorStore {
    /// Connects a `VectorStore` for a given model. `dim` is the embedding
    /// dimension that model produces (e.g. 1536 for OpenAI
    /// text-embedding-3-small). The first call for a given `model_name`
    /// creates its dedicated table + hnsw index; later calls just look up
    /// the table name and verify `dim` still matches what was registered.
    pub async fn connect(
        pool: sqlx::PgPool,
        model_name: impl ToString,
        dim: usize,
    ) -> eyre::Result<Self> {
        let model_name = model_name.to_string();
        let table_name =
            super::msg_fns::ensure_embedding_table(&pool, &model_name, dim as i32).await?;
        Ok(Self { pool, table_name })
    }

    pub async fn get_unembedded(&self, limit: u64) -> eyre::Result<Vec<discord::Message>> {
        super::msg_fns::get_unembedded(&self.pool, &self.table_name, limit).await
    }

    pub async fn get_unembedded_total(&self) -> eyre::Result<u64> {
        super::msg_fns::get_unembedded_total(&self.pool, &self.table_name).await
    }

    pub async fn set(&self, message_id: u64, vector: Vec<f32>) -> eyre::Result<()> {
        super::msg_fns::save_message_embedding(&self.pool, message_id, &self.table_name, vector)
            .await
    }

    pub async fn get(&self, message_id: u64) -> eyre::Result<Option<Vec<f32>>> {
        super::msg_fns::load_message_embedding(&self.pool, message_id, &self.table_name).await
    }

    pub async fn nearest_to(
        &self,
        vector: Vec<f32>,
        limit: usize,
    ) -> eyre::Result<Vec<(discord::Message, f64)>> {
        use sqlx::Row;

        let v = pgvector::Vector::from(vector);

        // `self.table_name` came out of `ensure_embedding_table`, which only
        // ever produces it via `sanitize_model_name` — safe to interpolate.
        let sql = sqlx::AssertSqlSafe(format!(
            "SELECT message_id, (vector <=> $1) as distance
             FROM {table}
             ORDER BY distance
             LIMIT $2",
            table = self.table_name
        ));

        let rows = sqlx::query(sql)
            .bind(v)
            .bind(limit as i64)
            .fetch_all(&self.pool)
            .await?;

        let mut results = Vec::new();
        for row in rows {
            let message_id = row.try_get::<i64, _>("message_id")? as u64;
            let distance: Option<f64> = row.try_get("distance")?;
            let distance = distance.unwrap_or(0.0);
            if let Some(msg) = super::msg_fns::load_message(&self.pool, message_id).await? {
                results.push((msg, distance));
            }
        }
        Ok(results)
    }
}
