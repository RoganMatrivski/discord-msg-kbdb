pub struct VectorStore<'a> {
    conn: &'a turso::Connection,
    model_name: String,
}

impl<'a> VectorStore<'a> {
    pub fn new(conn: &'a turso::Connection, model_name: impl ToString) -> Self {
        Self {
            conn,
            model_name: model_name.to_string(),
        }
    }

    pub async fn get_unembedded(&self, limit: u64) -> eyre::Result<Vec<::discord::Message>> {
        super::msg_fns::get_unembedded(&self.conn, &self.model_name, limit).await
    }

    pub async fn get_unembedded_total(&self) -> eyre::Result<u64> {
        super::msg_fns::get_unembedded_total(&self.conn, &self.model_name).await
    }

    pub async fn set(&self, message_id: u64, vector: Vec<f32>) -> eyre::Result<()> {
        super::msg_fns::save_message_embedding(self.conn, message_id, &self.model_name, vector)
            .await
    }

    pub async fn nearest_to(
        &self,
        vector: Vec<f32>,
        limit: usize,
    ) -> eyre::Result<Vec<(discord::Message, f64)>> {
        let mut bytes = Vec::with_capacity(vector.len() * 4);
        for &f in &vector {
            bytes.extend_from_slice(&f.to_le_bytes());
        }

        let mut rows = self
            .conn
            .query(
                "SELECT message_id, vector_distance_cos(vector, ?1) as distance
                 FROM message_embeddings me
                 WHERE me.model_name = ?3
                 ORDER BY distance
                 LIMIT ?2",
                turso::params![bytes, limit as i64, self.model_name.clone()],
            )
            .await?;

        let mut results = Vec::new();
        while let Some(row) = rows.next().await? {
            let message_id = row.get::<i64>(0)? as u64;
            let distance: f64 = row.get(1)?; // important: second column
            if let Some(msg) = super::msg_fns::load_message(self.conn, message_id).await? {
                results.push((msg, distance));
            }
        }
        Ok(results)
    }
}
