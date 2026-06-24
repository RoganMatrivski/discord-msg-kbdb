use clap::{Parser, Subcommand};
use color_eyre::Report;

#[derive(Parser)]
#[command(author, version, about, long_about = None)]
pub struct Args {
    /// Verbosity log
    #[arg(short, long, action = clap::ArgAction::Count)]
    pub verbose: u8,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Fetch messages from specified channels
    Fetch {
        /// Channel IDs to fetch
        #[arg(value_parser = clap::value_parser!(u64))]
        channel_ids: Vec<u64>,
    },
    /// Run embedding process
    Embed {
        /// Use GPU acceleration (only available if built with `--features accel`)
        #[cfg(feature = "accel")]
        #[arg(short, long)]
        accel: bool,
    },
    Search {
        query: String,
    },

    Export {
        output: std::path::PathBuf,
    },
    Import {
        input: std::path::PathBuf,
    },
}

const VERBOSE_LEVELS: &[&str] = &["info", "debug", "trace"];

macro_rules! pkg_name {
    () => {
        env!("CARGO_PKG_NAME").replace('-', "_")
    };
}
pub fn initialize() -> Result<Args, Report> {
    dotenvy::dotenv().ok();

    use tracing_error::ErrorLayer;
    use tracing_subscriber::prelude::*;
    use tracing_subscriber::{EnvFilter, fmt};

    if let Err(e) = dotenvy::dotenv() {
        println!("Failed to initialize dotenv: {e:?}");
    }

    color_eyre::install()?;

    let args = Args::parse();

    let crate_level = args
        .verbose
        .min(VERBOSE_LEVELS.len() as u8)
        .checked_sub(1)
        .map(|i| VERBOSE_LEVELS[i as usize])
        .unwrap_or("warn");

    // Try to build from RUST_LOG, or fall back to a base "warn"
    let env_filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("warn"))
        .add_directive(format!("{}={}", pkg_name!(), crate_level).parse().unwrap());

    let fmt_layer = fmt::layer()
        .with_writer(|| crate::MPB.mpb_writer())
        .with_level(true)
        .with_thread_ids(args.verbose > 1)
        .with_thread_names(args.verbose > 2);

    tracing_subscriber::registry()
        .with(fmt_layer)
        .with(env_filter)
        .with(ErrorLayer::default())
        .init();

    Ok(args)
}

use indicatif::MultiProgress;
use std::{io::Write, ops::Deref};
pub struct ProgressBarLogWriter<W: Write> {
    writer: W,
    mpb: MultiProgress,
}

impl<W: Write> ProgressBarLogWriter<W> {
    pub fn new(writer: W, mpb: MultiProgress) -> Self {
        Self { writer, mpb }
    }

    fn mpb_writer(&self) -> Box<dyn std::io::Write> {
        Box::new(ProgressBarLogWriter::new(
            std::io::stderr(),
            self.mpb.clone(),
        ))
    }
}

impl<W: Write> Write for ProgressBarLogWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.mpb.suspend(|| self.writer.write(buf))
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.mpb.suspend(|| self.writer.flush())
    }
}

impl<W: Write> Deref for ProgressBarLogWriter<W> {
    type Target = MultiProgress;

    fn deref(&self) -> &Self::Target {
        &self.mpb
    }
}

impl Default for ProgressBarLogWriter<std::io::Stderr> {
    fn default() -> Self {
        Self {
            writer: std::io::stderr(),
            mpb: indicatif::MultiProgress::new(),
        }
    }
}
