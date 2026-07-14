use color_eyre::Report;
use eyre::{ContextCompat, Result};
use std::io::Stderr;
use std::sync::LazyLock;
use tokio_util::sync::CancellationToken;

use crate::init::ProgressBarLogWriter;

mod accel;
mod commands;
mod discord;
mod embedder;
mod init;
mod msg_db;
mod reranker;
mod statics;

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

#[tracing::instrument]
#[tokio::main]
async fn main() -> Result<(), Report> {
    let args = init::initialize()?;
    tracing::trace!("Initializing application...");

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

    match args.command {
        init::Commands::Fetch { channel_ids } => {
            commands::fetch::run(channel_ids, token).await?;
        }
        init::Commands::Embed { model } => {
            commands::embed::run(fastembed::EmbeddingModel::from(model.model), token).await?;
        }
        init::Commands::Search { model, query } => {
            commands::search::run(fastembed::EmbeddingModel::from(model.model), query).await?;
        }
    }

    Ok(())
}
