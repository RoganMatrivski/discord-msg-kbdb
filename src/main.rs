use color_eyre::Report;
use eyre::{ContextCompat, Result};
use std::io::Stderr;
use std::sync::LazyLock;
use tokio_util::sync::CancellationToken;

use crate::init::ProgressBarLogWriter;

mod accel;
// mod commands;
mod discord;
mod embedder;
mod init;
mod msg_db;
mod tasks;

// Avoid musl's default allocator due to lackluster performance
// https://nickb.dev/blog/default-musl-allocator-considered-harmful-to-performance
#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub static MPB: LazyLock<ProgressBarLogWriter<Stderr>> =
    LazyLock::new(|| ProgressBarLogWriter::default());

pub static APP_ID: [&str; 3] = ["com.github", "roganmatrivski", "discord-msg-kb"];

pub struct AppDirectories {
    pub data: std::path::PathBuf,
    pub cache: std::path::PathBuf,
}

pub static APP_DIRECTORIES: LazyLock<AppDirectories> = LazyLock::new(|| {
    let project_dir = directories::ProjectDirs::from(APP_ID[0], APP_ID[1], APP_ID[2]);
    let cache = project_dir
        .clone()
        .and_then(|proj| Some(proj.cache_dir().to_path_buf()))
        .or_else(|| {
            directories::BaseDirs::new()
                .map(|base| base.cache_dir().join(crate::APP_ID[2]).join("cache"))
        })
        .unwrap_or_else(|| std::env::temp_dir().join(crate::APP_ID[2]).join("cache"));

    let data = project_dir
        .clone()
        .and_then(|proj| Some(proj.data_dir().to_path_buf()))
        .or_else(|| {
            directories::BaseDirs::new()
                .map(|base| base.data_dir().join(crate::APP_ID[2]).join("data"))
        })
        .unwrap_or_else(|| std::env::temp_dir().join(crate::APP_ID[2]).join("data"));

    AppDirectories { data, cache }
});

pub struct AppState {
    client: ::discord::DiscordClient<discord::ReqwestHttpClient>,
    cachedir: std::path::PathBuf,
    cancel_token: CancellationToken,
}

#[tracing::instrument]
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Report> {
    let args = init::initialize()?;
    tracing::trace!("Initializing application...");

    // {
    //     let mut db = msg_db::controller::MsgDb::new().await?;

    //     let client = discord::get_client(std::env::var("DISCORD_TOKEN")?)?;
    //     let ch = db.channel(832409585612095498);
    //     let msg = ch.get_oldest().await?;

    //     let msgs = client
    //         .get_messages_before(832409585612095498, msg.unwrap().id, 1)
    //         .await?;
    //     let msg = msgs.first().wrap_err("No discord message")?;

    //     db.add(msg.clone()).await?;

    //     dbg!(msg);

    //     db.close()?;
    // }

    let msg_str = {
        let mut db = msg_db::controller::MsgDb::new().await?;
        let client = discord::get_client(std::env::var("DISCORD_TOKEN")?)?;
        let ch = db.channel(832409585612095498);
        let msg = ch.get_oldest().await?;
        let msg = msg.wrap_err("No discord message")?;
        let msgs = client
            .get_messages_before(832409585612095498, msg.id.0, 1)
            .await?;
        let msg = msgs.first().wrap_err("No discord message")?;

        serde_json::to_string(&msg)?
    };
    tasks::run(msg_str).await?;

    let projdir = directories::ProjectDirs::from(APP_ID[0], APP_ID[1], APP_ID[2]);

    let cachedir = projdir
        .as_ref()
        .and_then(|proj| Some(proj.cache_dir().to_path_buf()))
        .or_else(|| {
            directories::BaseDirs::new().map(|base| base.cache_dir().join("discord-msg-kb/cache"))
        })
        .unwrap_or_else(|| std::env::temp_dir().join("discord-msg-kb/cache"));

    // let appkvdb = AppKvDb { db };

    tracing::trace!("Initializing Discord client...");
    let client = discord::get_client(std::env::var("DISCORD_TOKEN")?)?;
    tracing::trace!("Discord client initialized.");

    let token = CancellationToken::new();
    let token_signal = token.clone();
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            let mut sigterm = signal(SignalKind::terminate()).unwrap();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {},
                _ = sigterm.recv() => {},
            }
        }
        #[cfg(not(unix))]
        tokio::signal::ctrl_c().await.unwrap();

        tracing::info!("Shutdown signal received, finishing current batch...");
        token_signal.cancel();
    });

    // let embedder = embedding::Embedder::new(
    //     fastembed::InitOptions::new(fastembed::EmbeddingModel::BGESmallENV15)
    //         .with_cache_dir(cachedir.clone())
    //         // .with_execution_providers(execution_providers_for(accel))
    //         .with_show_download_progress(true),
    // )?;

    // let embedder = std::sync::Arc::new(tokio::sync::Mutex::new(embedder));

    let appstate = AppState {
        cachedir: cachedir.clone(),
        client,
        cancel_token: token,
    };

    // match args.command {
    //     init::Commands::Fetch { channel_ids } => {
    //         commands::fetch::run(&appstate, channel_ids).await?;
    //     }
    //     init::Commands::Embed {
    //         #[cfg(feature = "accel")]
    //         accel,
    //     } => {
    //         #[cfg(feature = "accel")]
    //         let accel_mode = if accel {
    //             accel::Accel::Gpu
    //         } else {
    //             accel::Accel::Cpu
    //         };
    //         #[cfg(not(feature = "accel"))]
    //         let accel_mode = accel::Accel::Cpu;

    //         commands::embed::run(&appstate, accel_mode).await?;
    //     }
    //     init::Commands::Search { query } => commands::search::run(&appstate, query).await?,

    //     init::Commands::Export { output } => {
    //         appstate.appkvdb.export_all(output).await?;
    //     }
    //     init::Commands::Import { input } => {
    //         appstate.appkvdb.import_all(input).await?;
    //     }
    // }

    Ok(())
}
