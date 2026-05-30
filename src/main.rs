use color_eyre::Report;
use fjall::{Database, KeyspaceCreateOptions};
use itertools::Itertools;

use eyre::Result;

// use discord::*;

mod discord;
mod init;

// Avoid musl's default allocator due to lackluster performance
// https://nickb.dev/blog/default-musl-allocator-considered-harmful-to-performance
#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const MSGS: [u64; 6] = [
    1197179023961378856,
    832407655440056381,
    787897571795927040,
    1101854821117599887,
    1101898996726902946,
    1287596943140196374,
];

fn get_key_id(kv: fjall::Guard) -> eyre::Result<u64> {
    let key = kv.key()?;

    let b_arr: [u8; 8] = key.as_ref().try_into()?;
    Ok(u64::from_le_bytes(b_arr))
}

#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct DiscordMessage {
    // msg_id: ::discord::Snowflake,
    prev_msg_id: ::discord::Snowflake,
    next_msg_id: ::discord::Snowflake,
    msg: ::discord::Message,
}

impl std::ops::Deref for DiscordMessage {
    type Target = ::discord::Message;

    fn deref(&self) -> &Self::Target {
        &self.msg
    }
}

impl TryFrom<DiscordMessage> for fjall::Slice {
    type Error = postcard::Error;
    fn try_from(msg: DiscordMessage) -> Result<Self, Self::Error> {
        postcard::to_stdvec(&msg).map(Self::from)
    }
}

impl TryFrom<fjall::Slice> for DiscordMessage {
    type Error = postcard::Error;
    fn try_from(value: fjall::Slice) -> Result<Self, Self::Error> {
        postcard::from_bytes(&value)
    }
}

// impl TryFrom<DiscordMessage> for fjall::UserValue {
//     type Error = postcard::Error;

//     fn try_from(value: DiscordMessage) -> std::prelude::v1::Result<Self, Self::Error> {
//         postcard::to_stdvec(&value).map(Self::from)
//     }
// }

pub struct AppKvDb {
    db: fjall::Database,
}

impl AppKvDb {
    pub fn get_table(&self, table: impl AsRef<str>) -> Result<AppKvTable> {
        Ok(AppKvTable {
            table: self
                .db
                .keyspace(table.as_ref(), KeyspaceCreateOptions::default)?,
        })
    }

    pub fn set(&self, table: impl AsRef<str>, msg: DiscordMessage) -> Result<()> {
        self.get_table(table)?.set(msg.id, msg.into())
    }

    pub fn set_raw_msg(&self, table: impl AsRef<str>, msg: &::discord::Message) -> Result<()> {
        todo!()
    }

    pub fn get(
        &self,
        table: impl AsRef<str>,
        id: impl Into<::discord::Snowflake>,
    ) -> Result<Option<DiscordMessage>> {
        self.get_table(table)?.get(id.into())
    }

    pub fn get_msg_chain(&self, msg: &DiscordMessage) -> Result<Vec<DiscordMessage>> {
        let mut msg = msg.clone();
        let mut chain: Vec<DiscordMessage> = vec![msg.clone()];

        while let Some(reply) = &msg.message_reference
            && let Some(msg_id) = reply.message_id
        {
            let ch_table = if let Some(ch_id) = reply.channel_id {
                self.get_table(ch_id.to_string())?
            } else {
                self.get_table(msg.channel_id.to_string())?
            };

            if let Some(prev_msg) = ch_table.get(msg_id)? {
                msg = prev_msg;
                chain.push(msg.clone());
            } else {
                break;
            }
        }

        Ok(chain)
    }

    pub fn get_msg_context(&self, msg: DiscordMessage) -> Result<String> {
        let ch_table = self.get_table(msg.channel_id.to_string())?;
        let prevmsg = ch_table.get(msg.prev_msg_id)?;

        let prev_msgstr = prevmsg.map(|x| x.to_context_string());

        let chain_msg = self.get_msg_chain(&msg)?;
        let chain_msgstr = chain_msg
            .iter()
            .enumerate()
            .map(|(i, x)| format!("{} {}", ">>".repeat(i), x.to_context_string()));

        Ok(prev_msgstr.into_iter().chain(chain_msgstr).join("\n"))
    }
}

#[derive(Clone)]
pub struct AppKvTable {
    table: fjall::Keyspace,
}

impl AppKvTable {
    pub fn get(&self, key: ::discord::Snowflake) -> Result<Option<DiscordMessage>> {
        Ok(self
            .table
            .get(key.0.to_be_bytes())?
            .map(|x| x.try_into())
            .transpose()?)
    }

    pub fn set(&self, key: ::discord::Snowflake, value: DiscordMessage) -> Result<()> {
        let bytes: fjall::Slice = value.try_into()?;
        self.table.insert(key.0.to_be_bytes(), bytes)?;
        Ok(())
    }
}

#[tracing::instrument]
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Report> {
    init::initialize()?;

    let db = Database::builder("./tmp/db/").open()?;

    let chan_id = MSGS[0];

    let appkvid = AppKvDb { db };

    let client = discord::get_client(std::env::var("DISCORD_TOKEN")?)?;

    let msgs = client.get_messages(chan_id, 100).await?;

    for m in msgs {
        appkvid.set(chan_id.to_string(), m.into())?;
    }

    // let mut lastmsg: Option<::discord::Snowflake> = oldest_msgid.map(|x| x.into());

    // loop {
    //     let msgs = if let Some(id) = lastmsg {
    //         client.get_messages_before(chan_id, id, 100).await?
    //     } else {
    //         client.get_messages(chan_id, 100).await?
    //     };

    //     if msgs.is_empty() {
    //         break;
    //     }

    //     lastmsg = msgs.last().map(|m| m.id);

    //     tracing::trace!(msgcount = msgs.len(), "Adding messages");

    //     for msg in msgs {
    //         let bytes = postcard::to_stdvec(&msg)?;
    //         items.insert(msg.id.0.to_be_bytes(), bytes)?;
    //     }
    // }

    Ok(());
}
