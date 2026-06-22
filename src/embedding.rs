use arrow_array::RecordBatch;
use arrow_array::builder::{Float32Builder, ListBuilder};
use arrow_array::{Array, ArrayRef, Int64Array, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use color_eyre::Report;
use fastembed::TextEmbedding;
use lancedb::table::Table;
use std::sync::Arc;

use crate::models;

/// Runs `model.embed()` once over all of `pending_texts` (instead of once
/// per message) and writes the resulting vectors back into `pending` in
/// order. Batching like this is the single biggest embedding throughput
/// win — small per-call overhead (kernel launches, attention setup) is
/// amortized across many texts instead of paid per message.
pub fn embed_pending(
    model: &mut TextEmbedding,
    pending: &mut Vec<models::StoredMessage>,
    pending_texts: &mut Vec<String>,
) -> Result<(), Report> {
    if pending.is_empty() {
        return Ok(());
    }

    let embeddings = model
        .embed(std::mem::take(pending_texts), None)
        .map_err(|e| eyre::eyre!(e))?;

    for (m, emb) in pending.iter_mut().zip(embeddings) {
        m.vector = emb;
    }

    Ok(())
}

pub async fn add_batch_to_table(
    table: &Table,
    msgs: Vec<models::StoredMessage>,
) -> Result<(), Report> {
    let id_array = UInt64Array::from_iter(msgs.iter().map(|m| m.id));
    let channel_id_array = UInt64Array::from_iter(msgs.iter().map(|m| m.channel_id));
    let author_id_array = UInt64Array::from_iter(msgs.iter().map(|m| m.author_id));
    let author_name_array =
        StringArray::from_iter(msgs.iter().map(|m| Some(m.author_name.as_str())));
    let content_array = StringArray::from_iter(msgs.iter().map(|m| Some(m.content.as_str())));
    let embedding_text_array =
        StringArray::from_iter(msgs.iter().map(|m| Some(m.embedding_text.as_str())));

    // Construct ListArray for vector: Vec<f32>
    let mut builder = ListBuilder::new(Float32Builder::new());
    for m in &msgs {
        for &val in &m.vector {
            builder.values().append_value(val);
        }
        builder.append(true);
    }
    let vector_array = builder.finish();

    let schema = messages_schema();

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(id_array) as ArrayRef,
            Arc::new(channel_id_array) as ArrayRef,
            Arc::new(author_id_array) as ArrayRef,
            Arc::new(author_name_array) as ArrayRef,
            Arc::new(content_array) as ArrayRef,
            Arc::new(embedding_text_array) as ArrayRef,
            Arc::new(vector_array) as ArrayRef,
            Arc::new(Int64Array::from_iter(msgs.iter().map(|m| m.timestamp_ms))) as ArrayRef,
        ],
    )?;

    table.add(batch).execute().await?;
    Ok(())
}

pub async fn get_max_embedded_id(table: &Table, channel_id: u64) -> Result<Option<u64>, Report> {
    use futures::TryStreamExt;
    use lancedb::query::{ExecutableQuery, QueryBase, Select};

    let mut stream = table
        .query()
        .only_if(format!("channel_id = {channel_id}"))
        .select(Select::columns(&["id"]))
        .execute()
        .await?;

    let mut max_id: Option<u64> = None;
    while let Some(record_batch) = stream.try_next().await? {
        let id_col = record_batch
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

/// Canonical Arrow schema for the `messages` LanceDB table.
/// Single source of truth — used both for table creation and batch writes.
pub fn messages_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new("channel_id", DataType::UInt64, false),
        Field::new("author_id", DataType::UInt64, false),
        Field::new("author_name", DataType::Utf8, false),
        Field::new("content", DataType::Utf8, false),
        Field::new("embedding_text", DataType::Utf8, false),
        Field::new(
            "vector",
            DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
            false,
        ),
        Field::new("timestamp_ms", DataType::Int64, false),
    ]))
}
