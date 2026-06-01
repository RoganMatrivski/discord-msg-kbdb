use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DiscordMessage {
    pub msg: discord::Message,
}

impl std::ops::Deref for DiscordMessage {
    type Target = discord::Message;

    fn deref(&self) -> &Self::Target {
        &self.msg
    }
}

impl TryFrom<DiscordMessage> for fjall::Slice {
    type Error = postcard::Error;
    fn try_from(msg: DiscordMessage) -> std::result::Result<Self, Self::Error> {
        postcard::to_stdvec(&msg).map(Self::from)
    }
}

impl TryFrom<fjall::Slice> for DiscordMessage {
    type Error = postcard::Error;
    fn try_from(value: fjall::Slice) -> std::result::Result<Self, Self::Error> {
        postcard::from_bytes(&value)
    }
}

impl From<discord::Message> for DiscordMessage {
    fn from(msg: discord::Message) -> Self {
        Self { msg }
    }
}
