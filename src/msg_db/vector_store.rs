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

    /// Returns messages nearest to the given vector using cosine distance.
    ///
    /// Accuracy can be improved by increasing `ef_search` (default is 40).
    /// This is a convenience wrapper around `nearest_to_ex`.
    pub async fn nearest_to(
        &self,
        vector: Vec<f32>,
        limit: usize,
    ) -> eyre::Result<Vec<(discord::Message, f64)>> {
        self.nearest_to_ex(vector, limit, None).await
    }

    /// Extended version of `nearest_to` that allows tuning the HNSW search.
    /// `ef_search` (HNSW) controls the accuracy/speed tradeoff (higher = more accurate).
    pub async fn nearest_to_ex(
        &self,
        vector: Vec<f32>,
        limit: usize,
        ef_search: Option<usize>,
    ) -> eyre::Result<Vec<(discord::Message, f64)>> {
        let v = pgvector::Vector::from(vector);

        // If ef_search is provided, we need a transaction to set it locally for this session/query.
        let (ordered_ids, ordered_distances) = if let Some(ef) = ef_search {
            let mut tx = self.pool.begin().await?;
            // SET LOCAL only persists for the duration of the transaction.
            let set_sql = sqlx::AssertSqlSafe(format!("SET LOCAL hnsw.ef_search = {}", ef));
            sqlx::query(set_sql).execute(&mut *tx).await?;

            let res = self.fetch_nearest_ids(&mut *tx, v, limit).await?;
            tx.commit().await?;
            res
        } else {
            self.fetch_nearest_ids(&self.pool, v, limit).await?
        };

        if ordered_ids.is_empty() {
            return Ok(Vec::new());
        }

        // Collect full message objects in a single batch.
        // NOTE: load_messages_batch is the main latency bottleneck as it performs multiple queries.
        let messages = super::msg_fns::load_messages_batch(&self.pool, &ordered_ids).await?;
        let mut by_id: HashMap<u64, discord::Message> =
            messages.into_iter().map(|m| (m.id.0, m)).collect();

        // Re-assemble in original (distance-sorted) order; skip ids whose
        // message row is missing (e.g. deleted since embedding was stored).
        let mut results = Vec::with_capacity(ordered_ids.len());
        for (id, distance) in ordered_ids.into_iter().zip(ordered_distances) {
            if let Some(msg) = by_id.remove(&id) {
                results.push((msg, distance));
            }
        }
        Ok(results)
    }

    async fn fetch_nearest_ids<'e, E>(
        &self,
        executor: E,
        vector: pgvector::Vector,
        limit: usize,
    ) -> eyre::Result<(Vec<u64>, Vec<f64>)>
    where
        E: sqlx::Executor<'e, Database = sqlx::Postgres>,
    {
        use sqlx::Row;

        // `self.table_name` came out of `ensure_embedding_table`, which only
        // ever produces it via `sanitize_model_name` — safe to interpolate.
        // We use the full expression in ORDER BY to ensure index usage.
        let sql = sqlx::AssertSqlSafe(format!(
            "SELECT message_id, (vector <=> $1) as distance
             FROM {table}
             ORDER BY vector <=> $1
             LIMIT $2",
            table = self.table_name
        ));

        let rows = sqlx::query(sql)
            .bind(vector)
            .bind(limit as i64)
            .fetch_all(executor)
            .await?;

        let mut ordered_ids = Vec::with_capacity(rows.len());
        let mut ordered_distances = Vec::with_capacity(rows.len());
        for row in rows {
            let message_id = row.try_get::<i64, _>("message_id")? as u64;
            let distance: f64 = row.try_get::<Option<f64>, _>("distance")?.unwrap_or(0.0);
            ordered_ids.push(message_id);
            ordered_distances.push(distance);
        }

        Ok((ordered_ids, ordered_distances))
    }
}
