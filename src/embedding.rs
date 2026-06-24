use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int64Array, StringArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use color_eyre::Report;
use fastembed::{TextEmbedding, TextInitOptions};
use futures::TryStreamExt;
use lancedb::{
    query::{ExecutableQuery, QueryBase, Select},
    table::Table,
};
use std::sync::Arc;

use crate::models;

// ---------------------------------------------------------------------------
// Embedder
// ---------------------------------------------------------------------------

pub struct Embedder {
    model: TextEmbedding,
    pub dim: i32,
}

impl Embedder {
    pub fn new(options: TextInitOptions) -> Result<Self, Report> {
        let mut model = TextEmbedding::try_new(options).map_err(|e| eyre::eyre!(e))?;
        let dim = model
            .embed(&["probe"], None)
            .map_err(|e| eyre::eyre!(e))?
            .first()
            .ok_or_else(|| eyre::eyre!("probe embed returned empty"))?
            .len() as i32;
        Ok(Self { model, dim })
    }

    pub fn embed(&mut self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, Report> {
        self.model.embed(texts, None).map_err(|e| eyre::eyre!(e))
    }

    /// Arrow schema for the `messages` table, with the correct vector dim baked in.
    pub fn schema(&self) -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt64, false),
            Field::new("channel_id", DataType::UInt64, false),
            Field::new("author_id", DataType::UInt64, false),
            Field::new("author_name", DataType::Utf8, false),
            Field::new("content", DataType::Utf8, false),
            Field::new("embedding_text", DataType::Utf8, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    self.dim,
                ),
                false,
            ),
            Field::new("timestamp_ms", DataType::Int64, false),
        ]))
    }

    // ---------------------------------------------------------------------------
    // Embedding helpers
    // ---------------------------------------------------------------------------

    /// Embeds all `pending_texts` in one batched call and writes the resulting
    /// vectors back into `pending`. Batching amortises per-call overhead
    /// (kernel launches, attention setup) across many texts at once.
    pub fn embed_pending(
        &mut self,
        pending: &mut Vec<models::StoredMessage>,
        pending_texts: &mut Vec<String>,
    ) -> Result<(), Report> {
        if pending.is_empty() {
            return Ok(());
        }
        let embeddings = self.embed(std::mem::take(pending_texts))?;
        for (m, emb) in pending.iter_mut().zip(embeddings) {
            m.vector = emb;
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------
    // Table I/O
    // ---------------------------------------------------------------------------

    pub async fn add_batch_to_table(
        &self,
        table: &Table,
        msgs: Vec<models::StoredMessage>,
    ) -> Result<(), Report> {
        if msgs.is_empty() {
            return Ok(());
        }

        let dim = self.dim;

        // Sanity-check: all vectors must match the embedder's declared dim.
        if let Some(bad) = msgs.iter().find(|m| m.vector.len() as i32 != dim) {
            eyre::bail!(
                "inconsistent vector dim in batch: expected {dim}, got {} for msg id {}",
                bad.vector.len(),
                bad.id
            );
        }

        let id_array = UInt64Array::from_iter(msgs.iter().map(|m| m.id));
        let channel_id_array = UInt64Array::from_iter(msgs.iter().map(|m| m.channel_id));
        let author_id_array = UInt64Array::from_iter(msgs.iter().map(|m| m.author_id));
        let author_name_array =
            StringArray::from_iter(msgs.iter().map(|m| Some(m.author_name.as_str())));
        let content_array = StringArray::from_iter(msgs.iter().map(|m| Some(m.content.as_str())));
        let embedding_text_array =
            StringArray::from_iter(msgs.iter().map(|m| Some(m.embedding_text.as_str())));
        let timestamp_array = Int64Array::from_iter(msgs.iter().map(|m| m.timestamp_ms));

        let flat: Vec<f32> = msgs.iter().flat_map(|m| m.vector.iter().copied()).collect();
        let values = Arc::new(Float32Array::from(flat));
        let vector_array = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim,
            values,
            None,
        )?;

        let schema = self.schema();
        let batch = arrow_array::RecordBatch::try_new(
            schema,
            vec![
                Arc::new(id_array) as ArrayRef,
                Arc::new(channel_id_array) as ArrayRef,
                Arc::new(author_id_array) as ArrayRef,
                Arc::new(author_name_array) as ArrayRef,
                Arc::new(content_array) as ArrayRef,
                Arc::new(embedding_text_array) as ArrayRef,
                Arc::new(vector_array) as ArrayRef,
                Arc::new(timestamp_array) as ArrayRef,
            ],
        )?;

        table.add(batch).execute().await?;
        Ok(())
    }
}

pub async fn get_max_embedded_id(table: &Table, channel_id: u64) -> Result<Option<u64>, Report> {
    let mut stream = table
        .query()
        .only_if(format!("channel_id = {channel_id}"))
        .select(Select::columns(&["id"]))
        .execute()
        .await?;

    let mut max_id: Option<u64> = None;
    while let Some(batch) = stream.try_next().await? {
        let id_col = batch
            .column_by_name("id")
            .ok_or_else(|| eyre::eyre!("query result missing 'id' column"))?
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| eyre::eyre!("'id' column was not UInt64"))?;

        for i in 0..id_col.len() {
            if id_col.is_valid(i) {
                let v = id_col.value(i);
                max_id = Some(max_id.map_or(v, |m| m.max(v)));
            }
        }
    }

    Ok(max_id)
}
