use color_eyre::Report;
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use indicatif::{ProgressBar, ProgressStyle};
use rand::seq::IteratorRandom;

use crate::{
    AppState, MPB,
    accel::{Accel, execution_providers_for},
    discord,
    embedding::{add_batch_to_table, embed_pending, get_max_embedded_id, messages_schema},
    extract, models,
};

use argmin::core::{CostFunction, Error, Executor, State};
use argmin::solver::goldensectionsearch::GoldenSectionSearch;

pub struct EmbedOptimTest {
    embedder: std::rc::Rc<std::sync::Mutex<TextEmbedding>>,
    strings: Vec<String>,
}

impl EmbedOptimTest {
    pub fn new(embedder: TextEmbedding, msgs: Vec<String>) -> eyre::Result<Self> {
        let embedder = std::rc::Rc::new(std::sync::Mutex::new(embedder));
        Ok(Self {
            embedder,
            strings: msgs,
        })
    }

    pub fn warmup(&self) {
        self.embedder
            .lock()
            .expect("Failed to get embedder mutex")
            .embed(&self.strings[..32], Some(32))
            .expect("Failed to embed string");
    }

    pub fn score_embed(&self, batch_size: f64) -> f64 {
        let batch = batch_size.round().clamp(1.0, self.strings.len() as f64) as usize;
        let now = std::time::Instant::now();
        self.embedder
            .lock()
            .expect("Failed to get embedder mutex")
            .embed(&self.strings[..batch], Some(batch))
            .expect("Failed to embed string");
        batch as f64 / now.elapsed().as_secs_f64()
    }

    pub fn avg_score_embed(&self, batch_size: f64) -> f64 {
        let mut times = vec![];
        for _ in 0..8 {
            times.push(self.score_embed(batch_size));
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        times[times.len() / 2]
    }

    pub fn get_minmax(&mut self) -> (f64, f64) {
        let mut prev_score = self.avg_score_embed(1.0);
        let mut last_x = 0;

        for x in 1..32 {
            let batch = 2f64.powi(x);
            let curr = self.avg_score_embed(batch);
            println!("batch={} score={}", batch, curr);

            if curr < prev_score {
                break;
            }

            last_x = x;
            prev_score = curr;
        }

        (2f64.powi(last_x), 2f64.powi(last_x + 1))
    }

    pub fn optim(mut self) -> f64 {
        let (min, max) = self.get_minmax();

        let solver = GoldenSectionSearch::new(min, max)
            .expect("Failed to init GoldenSectionSearch")
            .with_tolerance(1e-2)
            .expect("Failed to set tolerance");

        let wrapped = EmbedOptimProgress::new(self);

        let res = Executor::new(wrapped, solver)
            .configure(|state| state.param((min + max) / 2.0))
            .run()
            .expect("Failed to run executor");

        let best = res.state();
        let param = best.get_param().copied().unwrap_or(32.0);
        let cost = best.get_cost();

        res.problem
            .problem
            .expect("Failed getting `problem`")
            .pb
            .finish_with_message(format!(
                "done  best_batch={param:.2}  throughput={:.2} strings/s",
                -cost,
            ));

        param
    }
}

impl CostFunction for EmbedOptimTest {
    type Param = f64;
    type Output = f64;

    fn cost(&self, param: &Self::Param) -> Result<Self::Output, Error> {
        Ok(-self.avg_score_embed(*param))
    }
}

// ── progress wrapper ──────────────────────────────────────────────────────────

struct EmbedOptimProgress {
    inner: EmbedOptimTest,
    pb: ProgressBar,
    iter: std::cell::Cell<u64>,
}

impl EmbedOptimProgress {
    fn new(inner: EmbedOptimTest) -> Self {
        let pb = ProgressBar::new_spinner();
        pb.set_style(
            ProgressStyle::with_template("{spinner:.cyan} [{elapsed_precise}] {msg}")
                .unwrap()
                .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", ""]),
        );
        pb.enable_steady_tick(std::time::Duration::from_millis(80));
        Self {
            inner,
            pb,
            iter: std::cell::Cell::new(0),
        }
    }
}

impl CostFunction for EmbedOptimProgress {
    type Param = f64;
    type Output = f64;

    fn cost(&self, param: &f64) -> Result<f64, Error> {
        self.inner.warmup();
        let cost = self.inner.cost(param)?;
        let throughput = -cost;
        let n = self.iter.get() + 1;
        self.iter.set(n);

        self.pb.set_message(format!(
            "iter={n:>4}  batch={param:>8.2}  throughput={throughput:>10.2} strings/s",
        ));

        Ok(cost)
    }
}

pub async fn run(
    AppState {
        cachedir,
        appkvdb,
        client,
        cancel_token,
    }: &AppState,
    accel: Accel,
) -> Result<(), Report> {
    let mut model = TextEmbedding::try_new(
        TextInitOptions::new(EmbeddingModel::BGESmallENV15)
            .with_cache_dir(cachedir.clone())
            .with_execution_providers(execution_providers_for(accel))
            .with_show_download_progress(true),
    )
    .map_err(|e| eyre::eyre!(e))?;

    let schema = messages_schema();

    tracing::info!("Connecting to LanceDB...");
    let azure_path = std::env::var("AZURE_STORAGE_PATH").unwrap_or("default".into());
    tracing::debug!("Using Azure path {azure_path}");
    let connstr = format!("az://{azure_path}");
    let lancedb = lancedb::connect(&connstr).execute().await?;
    let table = match lancedb.open_table("messages").execute().await {
        Ok(t) => t,
        Err(_) => {
            lancedb
                .create_empty_table("messages", schema.clone())
                .execute()
                .await?
        }
    };

    let mut batch: Vec<models::StoredMessage> = Vec::new();
    let batch_size: usize = std::env::var("BATCH_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);

    let channel_ids: Vec<String> = appkvdb
        .db
        .list_keyspace_names()
        .into_iter()
        .filter(|x| x.parse::<usize>().is_ok())
        .map(|s| s.to_string())
        .collect();
    tracing::info!(channel_count = channel_ids.len(), "Found channels to embed");

    let get_random_msg = || {
        use rand::seq::SliceRandom;
        let mut rng = rand::rng();
        let mut ch_ids = channel_ids.iter().collect::<Vec<_>>();
        ch_ids.shuffle(&mut rng);

        let table = loop {
            let Some(id) = ch_ids.pop() else {
                tracing::error!("Channel IDs exhausted");
                break None;
            };

            if let Some(t) = appkvdb.get_table(id).ok()
                && !t.is_empty()
            {
                break Some(t);
            }
        }
        .expect("no table found for any channel id");

        table
            .iter()
            .choose(&mut rng)
            .expect("Random message somehow empty")
            .expect("Failed processing random discord message")
    };

    let embed_batch_size = if let Some(b) = std::env::var("EMBED_BATCH_SIZE")
        .ok()
        .and_then(|x| x.parse::<usize>().ok())
    {
        tracing::info!(
            batch_size = b,
            "EMBED_BATCH_SIZE env defined. Using those..."
        );
        b
    } else {
        tracing::info!("Finding optimal batch size");
        let emoptest = EmbedOptimTest::new(
            TextEmbedding::try_new(
                TextInitOptions::new(EmbeddingModel::BGESmallENV15)
                    .with_cache_dir(cachedir.clone())
                    .with_execution_providers(execution_providers_for(accel))
                    .with_show_download_progress(true),
            )
            .map_err(|e| eyre::eyre!(e))?,
            (0..128)
                .map(|_| get_random_msg().to_context_string())
                .collect(),
        )?;

        emoptest.optim() as usize
    };

    let mut pending: Vec<models::StoredMessage> = Vec::new();
    let mut pending_texts: Vec<String> = Vec::new();

    let mut total_embedded: u64 = 0;
    let mut total_flushed: u64 = 0;
    let overall_start = std::time::Instant::now();

    for (ch_idx, ch_table_name) in channel_ids.iter().enumerate() {
        if cancel_token.is_cancelled() {
            tracing::info!(channel = %ch_table_name, "Shutdown requested, stopping message loop");
            break;
        }

        let chtable = appkvdb.get_table(ch_table_name)?;
        let ch_total = chtable.len() as u64;

        let channel_id: u64 = ch_table_name.parse().map_err(|e| {
            eyre::eyre!("channel table name {ch_table_name:?} isn't a valid channel id: {e}")
        })?;

        // Resume support: skip messages we've already embedded for this
        // channel (snowflake ids are monotonically increasing, and the
        // kv table iterates in ascending key order), so an aborted run
        // doesn't redo embedding work it already finished.
        let resume_after_id = get_max_embedded_id(&table, channel_id).await?;
        let ch_skip_estimate = resume_after_id
            .map(|id| chtable.count_up_to(::discord::Snowflake(id)) as u64)
            .unwrap_or(0);

        tracing::info!(
            channel = %ch_table_name,
            channel_index = ch_idx + 1,
            channel_total = channel_ids.len(),
            message_count = ch_total,
            resume_after_id,
            skip_estimate = ch_skip_estimate,
            "Embedding messages for channel"
        );

        if ch_skip_estimate > 0 {
            tracing::info!(
                channel = %ch_table_name,
                skip_estimate = ch_skip_estimate,
                resume_after_id,
                "Resuming: skipping already-embedded messages for this channel"
            );
        }

        let pb = MPB.add(ProgressBar::new(ch_total));
        pb.set_style(
            ProgressStyle::with_template(
                "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({per_sec}, eta {eta}) {msg}",
            )
            .unwrap()
            .progress_chars("#>-"),
        );
        pb.set_message(format!(
            "channel {ch_table_name} ({}/{})",
            ch_idx + 1,
            channel_ids.len()
        ));

        let mut ch_msg_count: u64 = 0;
        let mut ch_skipped_count: u64 = 0;
        let mut logged_skip_done = false;

        for msg_result in chtable {
            if cancel_token.is_cancelled() {
                tracing::info!(channel = %ch_table_name, "Shutdown requested, stopping message loop");
                break;
            }

            let msg = msg_result?;

            if let Some(resume_id) = resume_after_id
                && msg.id.0 <= resume_id
            {
                ch_skipped_count += 1;
                pb.set_position(ch_skipped_count);
                continue;
            }

            if resume_after_id.is_some() && !logged_skip_done {
                logged_skip_done = true;
                tracing::info!(
                    channel = %ch_table_name,
                    skipped_count = ch_skipped_count,
                    "Finished skipping already-embedded messages, resuming embedding"
                );
            }

            let ctx_str = appkvdb.get_msg_context(&msg)?;

            let client_ref = client;
            let extracts = extract::extract_for_embedding(
                &ctx_str,
                |user_id| {
                    let client = client_ref.clone();
                    Box::pin(async move { discord::get_user_name(&client, user_id).await })
                },
                |channel_id| {
                    let client = client_ref.clone();
                    Box::pin(async move { discord::get_channel_name(&client, channel_id).await })
                },
                |_role_id| Box::pin(async { None }),
            )
            .await;

            pending_texts.push(extracts.embedding_text.clone());
            pending.push(models::StoredMessage {
                id: msg.id.0,
                channel_id: msg.channel_id.0,
                author_id: msg.author.id.0,
                author_name: msg.author.username.clone(),
                content: msg.content.clone(),
                embedding_text: extracts.embedding_text,
                vector: Vec::new(), // filled in by embed_pending below
                emoji_names: extracts.emoji_names,
                mentioned_user_ids: extracts.mentioned_user_ids,
                mentioned_channel_ids: extracts.mentioned_channel_ids,
                mentioned_role_ids: extracts.mentioned_role_ids,
                urls: extracts.urls,
                code_languages: extracts.code_languages,
                timestamp_ms: msg.timestamp()?.unix_timestamp_nanos() as i64 / 1_000_000,
            });

            if pending.len() >= embed_batch_size {
                let embedded_now = pending.len() as u64;
                embed_pending(&mut model, &mut pending, &mut pending_texts)?;
                batch.append(&mut pending);

                ch_msg_count += embedded_now;
                total_embedded += embedded_now;
                pb.set_position(ch_skipped_count + ch_msg_count);
                tracing::trace!(
                    channel = %ch_table_name,
                    embedded_now,
                    total_embedded,
                    "Embedded sub-batch"
                );
            }

            if batch.len() >= batch_size {
                let flush_len = batch.len() as u64;
                tracing::info!(
                    channel = %ch_table_name,
                    batch_len = flush_len,
                    total_flushed = total_flushed + flush_len,
                    "Flushing batch to LanceDB"
                );
                pb.set_message(format!(
                    "channel {ch_table_name} ({}/{}) - flushing batch",
                    ch_idx + 1,
                    channel_ids.len()
                ));
                let flush_batch = std::mem::take(&mut batch);
                add_batch_to_table(&table, flush_batch).await?;
                total_flushed += flush_len;
                pb.set_message(format!(
                    "channel {ch_table_name} ({}/{})",
                    ch_idx + 1,
                    channel_ids.len()
                ));
            }
        }

        // Flush any leftover partial sub-batch so it isn't carried
        // (or dropped) past the end of this channel's loop.
        if !pending.is_empty() {
            let embedded_now = pending.len() as u64;
            embed_pending(&mut model, &mut pending, &mut pending_texts)?;
            batch.append(&mut pending);

            ch_msg_count += embedded_now;
            total_embedded += embedded_now;
            pb.set_position(ch_skipped_count + ch_msg_count);
        }

        pb.finish_with_message(format!(
            "channel {ch_table_name} done ({ch_msg_count} embedded, {ch_skipped_count} skipped)"
        ));
        tracing::info!(
            channel = %ch_table_name,
            channel_index = ch_idx + 1,
            channel_total = channel_ids.len(),
            embedded_count = ch_msg_count,
            skipped_count = ch_skipped_count,
            "Finished embedding channel"
        );
    }

    if !batch.is_empty() {
        let final_batch_len = batch.len() as u64;
        tracing::info!("Flushing final batch of {} messages...", final_batch_len);
        add_batch_to_table(&table, batch).await?;
        total_flushed += final_batch_len;
    }

    tracing::info!(
        total_embedded,
        total_flushed,
        elapsed_secs = overall_start.elapsed().as_secs_f64(),
        "Embedding process complete"
    );

    Ok(())
}
