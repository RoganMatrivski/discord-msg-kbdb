use crate::models::DiscordMessage;
use eyre::Result;
use fjall::KeyspaceCreateOptions;
use itertools::Itertools;

#[derive(Clone)]
pub struct AppKvDb {
    pub db: fjall::Database,
}

#[allow(dead_code)]
impl AppKvDb {
    pub fn get_table(&self, table: impl AsRef<str>) -> Result<AppKvTable> {
        Ok(AppKvTable {
            table: self
                .db
                .keyspace(table.as_ref(), KeyspaceCreateOptions::default)?,
        })
    }

    pub fn set(&self, table: impl AsRef<str>, msg: DiscordMessage) -> Result<()> {
        self.get_table(table)?.set(msg.id, msg)
    }

    pub fn set_raw_msg(&self, table: impl AsRef<str>, msg: &discord::Message) -> Result<()> {
        self.set(table, msg.clone().into())
    }

    pub fn get(
        &self,
        table: impl AsRef<str>,
        id: impl Into<discord::Snowflake>,
    ) -> Result<Option<DiscordMessage>> {
        self.get_table(table)?.get(id.into())
    }

    /// Follows the reply chain starting from `msg`, returning messages ordered
    /// newest-first (current message at index 0, oldest ancestor last).
    pub fn get_msg_chain(&self, msg: &DiscordMessage) -> Result<Vec<DiscordMessage>> {
        let mut chain = vec![msg.clone()];

        loop {
            // Scope the immutable borrow of `chain` so we can push below.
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

            let ch_table = self.get_table(ch_id.to_string())?;

            match ch_table.get(msg_id)? {
                Some(parent) => chain.push(parent),
                None => break,
            }
        }

        Ok(chain)
    }

    /// Builds a context string for `msg` that includes:
    /// - The previous message in the channel (if any), for non-reply context.
    /// - The full reply chain, rendered oldest-to-newest with increasing `>>` depth.
    ///
    /// Example output:
    /// ```
    /// [prev channel message]
    /// [root of reply chain]
    /// >> [parent]
    /// >>>> [current message]
    /// ```
    pub fn get_msg_context(&self, msg: &DiscordMessage) -> Result<String> {
        let ch_table = self.get_table(msg.channel_id.to_string())?;

        // Use a range query directly — no need to store a pointer in the message.
        let prevmsg = ch_table.get_prev(msg.id)?;
        let chain_msg = self.get_msg_chain(msg)?;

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
                    .map(|(i, x)| {
                        if i > 0 {
                            padding.clone() + x
                        } else {
                            prefix.clone() + x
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

#[derive(Clone)]
pub struct AppKvTable {
    pub table: fjall::Keyspace,
}

impl AppKvTable {
    pub fn get_prev(&self, key: discord::Snowflake) -> Result<Option<DiscordMessage>> {
        let mut iter = self.table.range(..key.0.to_be_bytes()).rev();
        Ok(iter
            .next()
            .map(|g| {
                g.value()
                    .map_err(eyre::Report::from)
                    .and_then(|v| DiscordMessage::try_from(v).map_err(eyre::Report::from))
            })
            .transpose()?)
    }

    pub fn get_next(&self, key: discord::Snowflake) -> Result<Option<DiscordMessage>> {
        use std::ops::Bound;
        let mut iter = self
            .table
            .range((Bound::Excluded(key.0.to_be_bytes()), Bound::Unbounded));
        Ok(iter
            .next()
            .map(|g| {
                g.value()
                    .map_err(eyre::Report::from)
                    .and_then(|v| DiscordMessage::try_from(v).map_err(eyre::Report::from))
            })
            .transpose()?)
    }

    pub fn get(&self, key: discord::Snowflake) -> Result<Option<DiscordMessage>> {
        Ok(self
            .table
            .get(key.0.to_be_bytes())?
            .map(|x| x.try_into())
            .transpose()?)
    }

    pub fn get_oldest(&self) -> Result<Option<DiscordMessage>> {
        self.table
            .first_key_value()
            .map(|g| {
                g.value()
                    .map_err(eyre::Report::from)
                    .and_then(|v| DiscordMessage::try_from(v).map_err(eyre::Report::from))
            })
            .transpose()
    }

    pub fn get_newest(&self) -> Result<Option<DiscordMessage>> {
        self.table
            .last_key_value()
            .map(|g| {
                g.value()
                    .map_err(eyre::Report::from)
                    .and_then(|v| DiscordMessage::try_from(v).map_err(eyre::Report::from))
            })
            .transpose()
    }

    pub fn set(&self, key: discord::Snowflake, value: DiscordMessage) -> Result<()> {
        let bytes: fjall::Slice = value.try_into()?;
        self.table.insert(key.0.to_be_bytes(), bytes)?;
        Ok(())
    }

    /// Number of entries in this table.
    ///
    /// Note: fjall doesn't track a cheap O(1) count, so this walks the raw
    /// keyspace iterator (no value deserialization) to count entries. It's
    /// O(n) but avoids the cost of decoding each `DiscordMessage`.
    pub fn len(&self) -> usize {
        self.table.iter().count()
    }

    /// Number of entries with key <= `key`. Cheap: walks the raw range
    /// without deserializing values, like `len()`.
    pub fn count_up_to(&self, key: discord::Snowflake) -> usize {
        self.table.range(..=key.0.to_be_bytes()).count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct AppKvTableIter {
    pub inner: fjall::Iter,
}

impl Iterator for AppKvTableIter {
    type Item = Result<DiscordMessage>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|g| {
            g.value()
                .map_err(eyre::Report::from)
                .and_then(|v| DiscordMessage::try_from(v).map_err(eyre::Report::from))
        })
    }
}

impl AppKvTable {
    pub fn iter(&self) -> AppKvTableIter {
        AppKvTableIter {
            inner: self.table.iter(),
        }
    }
}

impl DoubleEndedIterator for AppKvTableIter {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(|g| {
            g.value()
                .map_err(eyre::Report::from)
                .and_then(|v| DiscordMessage::try_from(v).map_err(eyre::Report::from))
        })
    }
}

impl IntoIterator for AppKvTable {
    type Item = Result<DiscordMessage>;
    type IntoIter = AppKvTableIter;

    fn into_iter(self) -> Self::IntoIter {
        AppKvTableIter {
            inner: self.table.iter(),
        }
    }
}

// Also for &AppKvTable so you can iterate without consuming
impl IntoIterator for &AppKvTable {
    type Item = Result<DiscordMessage>;
    type IntoIter = AppKvTableIter;

    fn into_iter(self) -> Self::IntoIter {
        AppKvTableIter {
            inner: self.table.iter(),
        }
    }
}
