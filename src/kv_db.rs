use crate::models::DiscordMessage;
use eyre::Result;
use futures::stream::BoxStream;
use itertools::Itertools;
use rand::RngExt;
use serde::{Deserialize, Serialize};
use slatedb::Db;
use slatedb::object_store::ObjectStore;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

/// Metadata key used to track all known channel table names.
/// Uses a null-byte prefix to stay outside the snowflake key space.
const META_TABLES_KEY: &[u8] = b"\x00__meta:tables\x00";

// ── Key layout ───────────────────────────────────────────────────────────────
//
//  Every key is 16 bytes:
//    [0..8]  channel snowflake  (u64 big-endian)
//    [8..16] message snowflake  (u64 big-endian)
//
//  Big-endian encoding preserves lexicographic order, so prefix scans and
//  prev/next queries work correctly with slatedb's byte-ordered scan.

fn make_key(channel_prefix: [u8; 8], msg_id: discord::Snowflake) -> Vec<u8> {
    let mut key = Vec::with_capacity(16);
    key.extend_from_slice(&channel_prefix);
    key.extend_from_slice(&msg_id.0.to_be_bytes());
    key
}

fn channel_prefix(channel: &str) -> [u8; 8] {
    channel
        .parse::<u64>()
        .map(|n| n.to_be_bytes())
        .unwrap_or([0u8; 8])
}

/// Exclusive upper-bound prefix for a channel: increment the channel u64 by 1.
/// Safe for all realistic Discord snowflakes (nowhere near u64::MAX).
fn channel_prefix_end(prefix: [u8; 8]) -> [u8; 8] {
    (u64::from_be_bytes(prefix) + 1).to_be_bytes()
}

// ── AppKvDb ──────────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct AppKvDb {
    pub db: Arc<Db>,
}

#[allow(dead_code)]
impl AppKvDb {
    /// Open with any ObjectStore backend (local, S3, GCS, in-memory, …).
    ///
    /// Example for local disk:
    /// ```rust
    /// use slatedb::object_store::local::LocalFileSystem;
    /// let store = Arc::new(LocalFileSystem::new_with_prefix("/data/mydb")?);
    /// let db = AppKvDb::open("messages", store).await?;
    /// ```
    pub async fn open(path: impl AsRef<str>, object_store: Arc<dyn ObjectStore>) -> Result<Self> {
        let db = Db::open(path.as_ref(), object_store).await?;
        Ok(Self { db: Arc::new(db) })
    }

    // ── Table registry ───────────────────────────────────────────────────────

    pub async fn list_table_names(&self) -> Result<Vec<String>> {
        match self.db.get(META_TABLES_KEY).await? {
            Some(bytes) => Ok(serde_json::from_slice::<Vec<String>>(&bytes)?),
            None => Ok(vec![]),
        }
    }

    async fn register_table(&self, name: &str) -> Result<()> {
        let mut names = self.list_table_names().await?;
        if !names.contains(&name.to_string()) {
            names.push(name.to_string());
            self.db
                .put(META_TABLES_KEY, &serde_json::to_vec(&names)?)
                .await?;
        }
        Ok(())
    }

    // ── Public API ───────────────────────────────────────────────────────────

    pub async fn get_table(&self, table: impl AsRef<str>) -> Result<AppKvTable> {
        let name = table.as_ref().to_string();
        self.register_table(&name).await?;
        Ok(AppKvTable {
            db: self.db.clone(),
            prefix: channel_prefix(&name),
        })
    }

    pub async fn set(&self, table: impl AsRef<str>, msg: DiscordMessage) -> Result<()> {
        self.get_table(table).await?.set(msg.id, msg).await
    }

    pub async fn set_raw_msg(&self, table: impl AsRef<str>, msg: &discord::Message) -> Result<()> {
        self.set(table, msg.clone().into()).await
    }

    pub async fn get(
        &self,
        table: impl AsRef<str>,
        id: impl Into<discord::Snowflake>,
    ) -> Result<Option<DiscordMessage>> {
        self.get_table(table).await?.get(id.into()).await
    }

    /// Follows the reply chain starting from `msg`, returning messages ordered
    /// newest-first (current message at index 0, oldest ancestor last).
    pub async fn get_msg_chain(&self, msg: &DiscordMessage) -> Result<Vec<DiscordMessage>> {
        let mut chain = vec![msg.clone()];

        loop {
            let (ch_id, msg_id) = {
                let last = chain.last().unwrap();
                let Some(reply) = &last.message_reference else {
                    break;
                };
                let Some(msg_id) = reply.message_id else {
                    break;
                };
                let ch_id = reply.channel_id.unwrap_or(last.channel_id);
                (ch_id, msg_id)
            };

            let ch_table = self.get_table(ch_id.to_string()).await?;
            match ch_table.get(msg_id).await? {
                Some(parent) => chain.push(parent),
                None => break,
            }
        }

        Ok(chain)
    }

    /// Builds a context string for `msg` (see original for format docs).
    pub async fn get_msg_context(&self, msg: &DiscordMessage) -> Result<String> {
        let ch_table = self.get_table(msg.channel_id.to_string()).await?;

        let prevmsg = ch_table.get_prev(msg.id).await?;
        let chain_msg = self.get_msg_chain(msg).await?;

        let second_chain_msg = chain_msg.get(1);
        let chain_msg = if let Some(pm) = &prevmsg
            && let Some(sm) = second_chain_msg
            && pm.id == sm.id
        {
            &chain_msg[..1]
        } else {
            &chain_msg[..]
        };

        let prev_msgstr = prevmsg.map(|p| p.to_context_string());

        let chain_msgstr = chain_msg
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let prefix = "RE: ".repeat(i);
                let padding = "    ".repeat(i);
                let lines = x
                    .to_context_string()
                    .lines()
                    .enumerate()
                    .map(|(li, l)| {
                        if li > 0 {
                            padding.clone() + l
                        } else {
                            prefix.clone() + l
                        }
                    })
                    .join("\n");

                if prefix.is_empty() {
                    x.to_context_string()
                } else {
                    lines
                }
            })
            .rev();

        Ok(prev_msgstr.into_iter().chain(chain_msgstr).join("\n"))
    }
}

// ── AppKvTable ───────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct AppKvTable {
    db: Arc<Db>,
    prefix: [u8; 8],
}

#[allow(dead_code)]
impl AppKvTable {
    fn make_key(&self, id: discord::Snowflake) -> Vec<u8> {
        make_key(self.prefix, id)
    }

    fn full_range(&self) -> (Vec<u8>, Vec<u8>) {
        let start = make_key(self.prefix, discord::Snowflake(0));
        let end = make_key(channel_prefix_end(self.prefix), discord::Snowflake(0));
        (start, end)
    }

    /// Metadata key that stores the entry count for this table.
    /// Uses a `\x01` prefix to sit outside both the message key space and the
    /// `\x00` global-metadata space.
    fn count_key(&self) -> Vec<u8> {
        let mut k = Vec::with_capacity(9);
        k.push(0x01);
        k.extend_from_slice(&self.prefix);
        k
    }

    async fn read_count(&self) -> Result<u64> {
        Ok(match self.db.get(&self.count_key()).await? {
            Some(b) => u64::from_be_bytes(b.as_ref().try_into()?),
            None => 0,
        })
    }

    async fn write_count(&self, n: u64) -> Result<()> {
        self.db.put(&self.count_key(), &n.to_be_bytes()).await?;
        Ok(())
    }

    /// Collect all entries in `[start, end)`, ordered ascending.
    async fn scan_range(&self, start: Vec<u8>, end: Vec<u8>) -> Result<Vec<DiscordMessage>> {
        let mut results: Vec<DiscordMessage> = Vec::new();
        let mut iter = self.db.scan::<Vec<u8>, _>(start..end).await?;
        while let Ok(Some(item)) = iter.next().await {
            let msg = DiscordMessage::try_from(item.value.as_ref())?;
            results.push(msg);
        }
        Ok(results)
    }

    // ── Public API ───────────────────────────────────────────────────────────

    pub async fn get(&self, id: discord::Snowflake) -> Result<Option<DiscordMessage>> {
        let key = self.make_key(id);
        self.db
            .get(&key)
            .await?
            .map(|b| DiscordMessage::try_from(b.as_ref()).map_err(eyre::Report::from))
            .transpose()
    }

    pub async fn set(&self, id: discord::Snowflake, value: DiscordMessage) -> Result<()> {
        let key = self.make_key(id);
        // Only increment the counter for genuinely new keys (not overwrites).
        let is_new = self.db.get(&key).await?.is_none();
        let bytes: Vec<u8> = value.try_into()?;
        self.db.put(&key, &bytes).await?;
        if is_new {
            self.write_count(self.read_count().await? + 1).await?;
        }
        Ok(())
    }

    /// Returns the message with the greatest key strictly less than `id`.
    pub async fn get_prev(&self, id: discord::Snowflake) -> Result<Option<DiscordMessage>> {
        let (start, _) = self.full_range();
        let end = self.make_key(id); // exclusive upper bound
        let mut all = self.scan_range(start, end).await?;
        Ok(all.pop()) // last = highest key below `id`
    }

    /// Returns the message with the smallest key strictly greater than `id`.
    pub async fn get_next(&self, id: discord::Snowflake) -> Result<Option<DiscordMessage>> {
        let start = make_key(self.prefix, discord::Snowflake(id.0 + 1));
        let (_, end) = self.full_range();
        Ok(self.scan_range(start, end).await?.into_iter().next())
    }

    pub async fn get_oldest(&self) -> Result<Option<DiscordMessage>> {
        let (start, end) = self.full_range();
        Ok(self.scan_range(start, end).await?.into_iter().next())
    }

    pub async fn get_newest(&self) -> Result<Option<DiscordMessage>> {
        let (start, end) = self.full_range();
        Ok(self.scan_range(start, end).await?.pop())
    }

    /// O(1) — reads a counter key maintained by `set()`.
    pub async fn len(&self) -> Result<u64> {
        self.read_count().await
    }

    pub async fn is_empty(&self) -> Result<bool> {
        Ok(self.read_count().await? == 0)
    }

    /// Count of entries with key ≤ `id`.
    pub async fn count_up_to(&self, id: discord::Snowflake) -> Result<usize> {
        let (start, _) = self.full_range();
        let end = make_key(self.prefix, discord::Snowflake(id.0 + 1));
        Ok(self.scan_range(start, end).await?.len())
    }

    /// All messages in this table, ordered ascending by id.
    pub async fn all(&self) -> Result<Vec<DiscordMessage>> {
        let (start, end) = self.full_range();
        self.scan_range(start, end).await
    }

    /// Lazy async stream over all messages in this table, ascending.
    ///
    /// For random selection prefer [`choose_random`] — it avoids
    /// loading anything into memory.
    ///
    /// Usage:
    /// ```rust
    /// let mut stream = chtable.iter().await?;
    /// while let Some(msg_result) = stream.next().await {
    ///     let msg = msg_result?;
    /// }
    /// ```
    pub async fn iter(&self) -> Result<BoxStream<'static, Result<DiscordMessage>>> {
        let (start, end) = self.full_range();
        let raw = self.db.scan::<Vec<u8>, _>(start..end).await?;
        let stream = futures::stream::unfold(raw, |mut raw| async move {
            match raw.next().await {
                Ok(Some(item)) => {
                    let result =
                        DiscordMessage::try_from(item.value.as_ref()).map_err(eyre::Report::from);
                    Some((result, raw))
                }
                _ => None,
            }
        });
        Ok(Box::pin(stream))
    }

    /// Picks one message uniformly at random using reservoir sampling.
    ///
    /// Single pass, O(1) memory — safe for tables with 50k–100k+ entries.
    ///
    /// Returns `None` if the table is empty.
    pub async fn choose_random(&self, rng: &mut impl rand::Rng) -> Result<Option<DiscordMessage>> {
        let (start, end) = self.full_range();
        let mut raw = self.db.scan::<Vec<u8>, _>(start..end).await?;

        let mut selected: Option<DiscordMessage> = None;
        let mut count: usize = 0;

        while let Ok(Some(item)) = raw.next().await {
            count += 1;
            // Replace the current selection with probability 1/count.
            if rng.random_range(0..count) == 0 {
                selected = Some(
                    DiscordMessage::try_from(item.value.as_ref()).map_err(eyre::Report::from)?,
                );
            }
        }

        Ok(selected)
    }
}

// ── NDJSON export / import ───────────────────────────────────────────────────

/// One line in the NDJSON dump file.
#[derive(Serialize, Deserialize)]
struct DumpLine {
    /// Channel/table name (stringified snowflake).
    channel: String,
    message: DiscordMessage,
}

impl AppKvDb {
    /// Export every table to a single NDJSON file.
    /// Each line: `{"channel":"<id>","message":{...}}`.
    /// Returns total messages written.
    pub async fn export_all(&self, path: impl AsRef<Path>) -> Result<u64> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        let mut total: u64 = 0;

        for table_name in self.list_table_names().await? {
            let table = self.get_table(&table_name).await?;
            for message in table.all().await? {
                let line = DumpLine {
                    channel: table_name.clone(),
                    message,
                };
                serde_json::to_writer(&mut writer, &line)?;
                writer.write_all(b"\n")?;
                total += 1;
            }
        }

        writer.flush()?;
        tracing::info!(total, "Export complete");
        Ok(total)
    }

    /// Import a NDJSON dump produced by `export_all`.
    /// Skips lines that fail to parse (logs a warning per bad line).
    /// Returns (imported, skipped) counts.
    pub async fn import_all(&self, path: impl AsRef<Path>) -> Result<(u64, u64)> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut imported: u64 = 0;
        let mut skipped: u64 = 0;

        for (line_no, line) in reader.lines().enumerate() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            match serde_json::from_str::<DumpLine>(trimmed) {
                Ok(entry) => {
                    let table = self.get_table(&entry.channel).await?;
                    table.set(entry.message.id, entry.message).await?;
                    imported += 1;
                }
                Err(e) => {
                    tracing::warn!(line = line_no + 1, error = %e, "Skipping malformed line");
                    skipped += 1;
                }
            }
        }

        tracing::info!(imported, skipped, "Import complete");
        Ok((imported, skipped))
    }
}
