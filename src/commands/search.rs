use arrow_array::{Array, Int64Array, ListArray, StringArray, UInt64Array};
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
            "id",
            "channel_id",
            "author_id",
            "author_name",
            "content",
            "embedding_text",
            "timestamp_ms",
            "emoji_names",
            "mentioned_user_ids",
            "mentioned_channel_ids",
            "mentioned_role_ids",
            "urls",
            "code_languages",
        ]))
        .limit(5)
        .execute()
        .await?
        .try_collect::<Vec<_>>()
        .await?;

    // Helper: extract a ListArray row into Vec<String>
    fn str_list(col: &ListArray, i: usize) -> Vec<String> {
        let values = col
            .value(i)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .iter()
            .flatten()
            .map(|s| s.to_string())
            .collect();
        values
    }

    // Helper: extract a ListArray row into Vec<u64>
    fn u64_list(col: &ListArray, i: usize) -> Vec<u64> {
        col.value(i)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .iter()
            .flatten()
            .collect()
    }

    for batch in &results {
        macro_rules! col_str {
            ($name:expr) => {
                batch
                    .column_by_name($name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap()
            };
        }
        macro_rules! col_u64 {
            ($name:expr) => {
                batch
                    .column_by_name($name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
            };
        }
        macro_rules! col_list {
            ($name:expr) => {
                batch
                    .column_by_name($name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<ListArray>()
                    .unwrap()
            };
        }

        let id = col_u64!("id");
        let channel_id = col_u64!("channel_id");
        let author_id = col_u64!("author_id");
        let author_name = col_str!("author_name");
        let content = col_str!("content");
        let embed_text = col_str!("embedding_text");
        let timestamp_ms = batch
            .column_by_name("timestamp_ms")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();

        let emoji_names = col_list!("emoji_names");
        let mentioned_user_ids = col_list!("mentioned_user_ids");
        let mentioned_channel_ids = col_list!("mentioned_channel_ids");
        let mentioned_role_ids = col_list!("mentioned_role_ids");
        let urls = col_list!("urls");
        let code_languages = col_list!("code_languages");

        for i in 0..batch.num_rows() {
            println!("─────────────────────────────────────────");
            println!("id             : {}", id.value(i));
            println!("channel_id     : {}", channel_id.value(i));
            println!(
                "author         : {} ({})",
                author_name.value(i),
                author_id.value(i)
            );
            println!("timestamp_ms   : {}", timestamp_ms.value(i));
            println!("content        : {}", content.value(i));
            println!("embedding_text : {}", embed_text.value(i));
            println!("emoji_names    : {:?}", str_list(emoji_names, i));
            println!("user_mentions  : {:?}", u64_list(mentioned_user_ids, i));
            println!("chan_mentions   : {:?}", u64_list(mentioned_channel_ids, i));
            println!("role_mentions  : {:?}", u64_list(mentioned_role_ids, i));
            println!("urls           : {:?}", str_list(urls, i));
            println!("code_languages : {:?}", str_list(code_languages, i));
        }
    }

    Ok(())
}
