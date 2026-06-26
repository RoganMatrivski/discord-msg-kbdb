use eyre::Context;

pub struct MsgDb {
    db: toasty::Db,
}

pub async fn turso_pull(db_str: impl AsRef<str>) -> eyre::Result<()> {
    if let (Ok(url), Ok(token)) = (
        std::env::var("TURSO_DATABASE_URL"),
        std::env::var("TURSO_AUTH_TOKEN"),
    ) {
        tracing::debug!(
            db_str = db_str.as_ref(),
            "Pulling new changes from Turso Cloud"
        );

        if !turso::sync::Builder::new_remote(db_str.as_ref())
            .with_remote_url(url)
            .with_auth_token(token)
            .build()
            .await?
            .pull()
            .await
            .wrap_err("Failed to pull")?
        {
            tracing::warn!("Failed to pull changes");
        }
    }

    Ok(())
}

pub async fn turso_push(db_str: impl AsRef<str>) -> eyre::Result<()> {
    if let (Ok(url), Ok(token)) = (
        std::env::var("TURSO_DATABASE_URL"),
        std::env::var("TURSO_AUTH_TOKEN"),
    ) {
        tracing::debug!(db_str = db_str.as_ref(), "Pushing changes to Turso Cloud");
        turso::sync::Builder::new_remote(db_str.as_ref())
            .with_remote_url(url)
            .with_auth_token(token)
            .build()
            .await?
            .push()
            .await
            .wrap_err("Failed to push")
    } else {
        Ok(())
    }
}

impl MsgDb {
    pub async fn new() -> eyre::Result<Self> {
        use toasty_driver_turso::Turso;

        let db_path = crate::APP_DIRECTORIES.data.join("app.db");
        tracing::debug!(?db_path, "Opening sqlite database");

        turso_pull(db_path.to_string_lossy()).await?;

        let db = toasty::Db::builder()
            .models(toasty::models!(
                super::model::Guild,
                super::model::Channel,
                super::model::User,
                super::model::Message,
                super::model::Attachment,
                super::model::Reaction,
                super::model::MessageMention,
                super::model::StickerItem,
            ))
            .build(Turso::file(&db_path))
            .await?;

        if let Err(e) = db.push_schema().await {
            tracing::warn!(%e, "Encountered an error pushing the schema. Ignoring...");
        }

        Ok(Self { db })
    }

    pub async fn add(&mut self, msg: ::discord::Message) -> toasty::Result<()> {
        super::msg_fns::save(&mut self.db, msg).await
    }

    pub async fn get(&mut self, msg_id: u64) -> toasty::Result<Option<::discord::Message>> {
        super::msg_fns::load_message(&mut self.db, msg_id).await
    }

    pub async fn get_oldest(&mut self) -> toasty::Result<Option<::discord::Message>> {
        let id = super::model::Message::all()
            .order_by(super::model::Message::fields().id().asc())
            .select(super::model::Message::fields().id())
            .first()
            .exec(&mut self.db)
            .await?;

        let Some(id) = id else { return Ok(None) };

        self.get(id).await
    }

    pub async fn get_newest(&mut self) -> toasty::Result<Option<::discord::Message>> {
        let id = super::model::Message::all()
            .latest_by(super::model::Message::fields().id())
            .select(super::model::Message::fields().id())
            .first()
            .exec(&mut self.db)
            .await?;

        let Some(id) = id else { return Ok(None) };

        self.get(id).await
    }

    pub async fn get_next(&mut self, msg_id: u64) -> toasty::Result<Option<::discord::Message>> {
        let id = super::model::Message::filter(super::model::Message::fields().id().gt(msg_id))
            .order_by(super::model::Message::fields().id().asc())
            .select(super::model::Message::fields().id())
            .first()
            .exec(&mut self.db)
            .await?;

        let Some(id) = id else { return Ok(None) };

        self.get(id).await
    }

    pub async fn get_prev(&mut self, msg_id: u64) -> toasty::Result<Option<::discord::Message>> {
        let id = super::model::Message::filter(super::model::Message::fields().id().gt(msg_id))
            .order_by(super::model::Message::fields().id().asc())
            .select(super::model::Message::fields().id())
            .first()
            .exec(&mut self.db)
            .await?;

        let Some(id) = id else { return Ok(None) };

        self.get(id).await
    }

    pub async fn close(self) -> eyre::Result<()> {
        let db_path = crate::APP_DIRECTORIES.data.join("app.db");
        drop(self.db);
        turso_push(db_path.to_string_lossy()).await?;
        Ok(())
    }
}
