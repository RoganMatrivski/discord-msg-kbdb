use std::collections::HashMap;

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

    /// Batched version of `set`. Writes all `(message_id, vector)` pairs in a
    /// single round-trip via `UNNEST`, instead of one INSERT per call.
    /// Prefer this over looping `set()` for anything beyond a handful of rows.
    pub async fn set_batch(&self, items: Vec<(u64, Vec<f32>)>) -> eyre::Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        super::msg_fns::save_message_embeddings_batch(&self.pool, &self.table_name, items).await
    }

    pub async fn get(&self, message_id: u64) -> eyre::Result<Option<Vec<f32>>> {
        super::msg_fns::load_message_embedding(&self.pool, message_id, &self.table_name).await
    }

    /// Batched version of `get`. Fetches all requested embeddings in a single
    /// query. Returns a map keyed by `message_id`; ids with no stored
    /// embedding are simply absent from the map (not an error).
    pub async fn get_batch(&self, message_ids: &[u64]) -> eyre::Result<HashMap<u64, Vec<f32>>> {
        if message_ids.is_empty() {
            return Ok(HashMap::new());
        }
        super::msg_fns::load_message_embeddings_batch(&self.pool, &self.table_name, message_ids)
            .await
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

        // Collect ids + distances first, then batch-load all messages in one
        // query instead of one `load_message` call per row (was N+1).
        let mut ordered_ids = Vec::with_capacity(rows.len());
        let mut distances = HashMap::with_capacity(rows.len());
        for row in rows {
            let message_id = row.try_get::<i64, _>("message_id")? as u64;
            let distance: Option<f64> = row.try_get("distance")?;
            ordered_ids.push(message_id);
            distances.insert(message_id, distance.unwrap_or(0.0));
        }

        let messages = super::msg_fns::load_messages_batch(&self.pool, &ordered_ids).await?;
        let mut by_id: HashMap<u64, discord::Message> =
            messages.into_iter().map(|m| (m.id.0, m)).collect();

        // Re-assemble in original (distance-sorted) order; skip ids whose
        // message row is missing (e.g. deleted since embedding was stored).
        let mut results = Vec::with_capacity(ordered_ids.len());
        for id in ordered_ids {
            if let Some(msg) = by_id.remove(&id) {
                let distance = distances[&id];
                results.push((msg, distance));
            }
        }
        Ok(results)
    }
}
