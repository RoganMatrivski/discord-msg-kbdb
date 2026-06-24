use arrow_array::{StringArray, UInt64Array};
use color_eyre::Report;
use eyre::ContextCompat;
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase};

use crate::AppState;

pub async fn run(
    AppState { embedder, .. }: &AppState,
    query: impl AsRef<str>,
) -> Result<(), Report> {
    let mut embedder = embedder.lock().await;
    let table = embedder.get_table().await?;

    let q = query.as_ref().to_string();
    let q_vecs = embedder.embed(vec![q])?;
    let q_vec = q_vecs.first().wrap_err("Embedder result is empty")?;

    let results = table
        .query()
        .nearest_to(q_vec.clone())?
        .select(lancedb::query::Select::columns(&[
            "channel_id",
            "author_name",
            "author_id",
            "content",
            "embedding_text",
        ]))
        .limit(5)
        .execute()
        .await?
        .try_collect::<Vec<_>>()
        .await?;

    for batch in &results {
        let content = batch
            .column_by_name("content")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        let author_name = batch
            .column_by_name("author_name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        // UInt64 cols: channel_id, author_id
        let channel_id = batch
            .column_by_name("channel_id")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();

        for i in 0..batch.num_rows() {
            println!(
                "[{}] {}: {}",
                channel_id.value(i),
                author_name.value(i),
                content.value(i),
            );
        }
    }

    Ok(())
}
