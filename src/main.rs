use color_eyre::Report;
use eyre::Result;
use fjall::Database;
use std::io::Stderr;
use std::sync::LazyLock;
use tokio_util::sync::CancellationToken;

use crate::init::ProgressBarLogWriter;
use crate::kv_db::AppKvDb;

mod accel;
mod commands;
mod discord;
mod embedding;
mod extract;
mod init;
mod kv_db;
mod models;
mod vecdb;

// Avoid musl's default allocator due to lackluster performance
// https://nickb.dev/blog/default-musl-allocator-considered-harmful-to-performance
#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub static MPB: LazyLock<ProgressBarLogWriter<Stderr>> =
    LazyLock::new(|| ProgressBarLogWriter::default());

pub struct AppState {
    appkvdb: AppKvDb,
    client: ::discord::DiscordClient<discord::ReqwestHttpClient>,
    cachedir: std::path::PathBuf,
    cancel_token: CancellationToken,
    embedder: std::sync::Arc<tokio::sync::Mutex<embedding::Embedder>>,
}

#[tracing::instrument]
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Report> {
    let args = init::initialize()?;
    tracing::trace!("Initializing application...");

    let projdir = directories::ProjectDirs::from("com.github", "roganmatrivski", "discord-msg-kb");

    let cachedir = projdir
        .as_ref()
        .and_then(|proj| Some(proj.cache_dir().to_path_buf()))
        .or_else(|| {
            directories::BaseDirs::new().map(|base| base.cache_dir().join("discord-msg-kb/cache"))
        })
        .unwrap_or_else(|| std::env::temp_dir().join("discord-msg-kb/cache"));

    let kvdbdir = projdir
        .as_ref()
        .and_then(|proj| Some(proj.data_dir().to_path_buf()))
        .or_else(|| {
            directories::BaseDirs::new().map(|base| base.data_dir().join("discord-msg-kb/kvdb"))
        })
        .unwrap_or_else(|| std::env::temp_dir().join("discord-msg-kb/kvdb"));

    tracing::trace!("Opening database at {kvdbdir:?}");
    let db = Database::builder(&kvdbdir).open()?;
    tracing::trace!("Database opened.");

    let appkvdb = AppKvDb { db };

    tracing::trace!("Initializing Discord client...");
    let client = discord::get_client(std::env::var("DISCORD_TOKEN")?, appkvdb.clone())?;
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

    let embedder = embedding::Embedder::new(
        fastembed::InitOptions::new(fastembed::EmbeddingModel::BGESmallENV15)
            .with_cache_dir(cachedir.clone())
            // .with_execution_providers(execution_providers_for(accel))
            .with_show_download_progress(true),
    )?;

    let embedder = std::sync::Arc::new(tokio::sync::Mutex::new(embedder));

    let appstate = AppState {
        cachedir: cachedir.clone(),
        appkvdb,
        client,
        cancel_token: token,
        embedder,
    };

    match args.command {
        init::Commands::Fetch { channel_ids } => {
            commands::fetch::run(&appstate, channel_ids).await?;
        }
        init::Commands::Embed {
            #[cfg(feature = "accel")]
            accel,
        } => {
            #[cfg(feature = "accel")]
            let accel_mode = if accel {
                accel::Accel::Gpu
            } else {
                accel::Accel::Cpu
            };
            #[cfg(not(feature = "accel"))]
            let accel_mode = accel::Accel::Cpu;

            commands::embed::run(&appstate, accel_mode).await?;
        }
        init::Commands::Search { query } => commands::search::run(&appstate, query).await?,

        init::Commands::Export { output } => {
            appstate.appkvdb.export_all(output)?;
        }
        init::Commands::Import { input } => {
            appstate.appkvdb.import_all(input)?;
        }
    }

    Ok(())
}
