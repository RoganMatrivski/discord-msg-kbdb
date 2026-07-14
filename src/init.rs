use clap::{Parser, Subcommand, ValueEnum};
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

macro_rules! embedding_models {
    ($($(#[$meta:meta])* $variant:ident),+ $(,)?) => {
        #[derive(Default, Debug, Clone, ValueEnum)]
        pub enum EmbeddingModel {
            $($(#[$meta])* $variant,)+
        }

        impl From<EmbeddingModel> for fastembed::EmbeddingModel {
            fn from(value: EmbeddingModel) -> Self {
                match value {
                    $(EmbeddingModel::$variant => fastembed::EmbeddingModel::$variant,)+
                }
            }
        }
    };
}

embedding_models! {
    /// sentence-transformers/all-MiniLM-L6-v2
    #[value(name = "all-minilm-l6-v2")]
    AllMiniLML6V2,
    /// Quantized sentence-transformers/all-MiniLM-L6-v2
    #[value(name = "all-minilm-l6-v2-q")]
    AllMiniLML6V2Q,
    /// sentence-transformers/all-MiniLM-L12-v2
    #[value(name = "all-minilm-l12-v2")]
    AllMiniLML12V2,
    /// Quantized sentence-transformers/all-MiniLM-L12-v2
    #[value(name = "all-minilm-l12-v2-q")]
    AllMiniLML12V2Q,
    /// sentence-transformers/all-mpnet-base-v2
    #[value(name = "all-mpnet-base-v2")]
    AllMpnetBaseV2,
    /// BAAI/bge-base-en-v1.5
    #[value(name = "bge-base-en-v1-5")]
    BGEBaseENV15,
    /// Quantized BAAI/bge-base-en-v1.5
    #[value(name = "bge-base-en-v1-5-q")]
    BGEBaseENV15Q,
    /// BAAI/bge-large-en-v1.5
    #[value(name = "bge-large-en-v1-5")]
    BGELargeENV15,
    /// Quantized BAAI/bge-large-en-v1.5
    #[value(name = "bge-large-en-v1-5-q")]
    BGELargeENV15Q,
    /// BAAI/bge-small-en-v1.5 - Default
    #[default]
    #[value(name = "bge-small-en-v1-5")]
    BGESmallENV15,
    /// Quantized BAAI/bge-small-en-v1.5
    #[value(name = "bge-small-en-v1-5-q")]
    BGESmallENV15Q,
    /// nomic-ai/nomic-embed-text-v1
    #[value(name = "nomic-embed-text-v1")]
    NomicEmbedTextV1,
    /// nomic-ai/nomic-embed-text-v1.5
    #[value(name = "nomic-embed-text-v1-5")]
    NomicEmbedTextV15,
    /// Quantized v1.5 nomic-ai/nomic-embed-text-v1.5
    #[value(name = "nomic-embed-text-v1-5-q")]
    NomicEmbedTextV15Q,
    /// sentence-transformers/paraphrase-MiniLM-L6-v2
    #[value(name = "paraphrase-multilingual-minilm-l12-v2")]
    ParaphraseMLMiniLML12V2,
    /// Quantized sentence-transformers/paraphrase-MiniLM-L6-v2
    #[value(name = "paraphrase-multilingual-minilm-l12-v2-q")]
    ParaphraseMLMiniLML12V2Q,
    /// sentence-transformers/paraphrase-mpnet-base-v2
    #[value(name = "paraphrase-multilingual-mpnet-base-v2")]
    ParaphraseMLMpnetBaseV2,
    /// BAAI/bge-small-zh-v1.5
    #[value(name = "bge-small-zh-v1-5")]
    BGESmallZHV15,
    /// BAAI/bge-large-zh-v1.5
    #[value(name = "bge-large-zh-v1-5")]
    BGELargeZHV15,
    /// BAAI/bge-m3
    #[value(name = "bge-m3")]
    BGEM3,
    /// lightonai/modernbert-embed-large
    #[value(name = "modernbert-embed-large")]
    ModernBertEmbedLarge,
    /// intfloat/multilingual-e5-small
    #[value(name = "multilingual-e5-small")]
    MultilingualE5Small,
    /// intfloat/multilingual-e5-base
    #[value(name = "multilingual-e5-base")]
    MultilingualE5Base,
    /// intfloat/multilingual-e5-large
    #[value(name = "multilingual-e5-large")]
    MultilingualE5Large,
    /// mixedbread-ai/mxbai-embed-large-v1
    #[value(name = "mxbai-embed-large-v1")]
    MxbaiEmbedLargeV1,
    /// Quantized mixedbread-ai/mxbai-embed-large-v1
    #[value(name = "mxbai-embed-large-v1-q")]
    MxbaiEmbedLargeV1Q,
    /// Alibaba-NLP/gte-base-en-v1.5
    #[value(name = "gte-base-en-v1-5")]
    GTEBaseENV15,
    /// Quantized Alibaba-NLP/gte-base-en-v1.5
    #[value(name = "gte-base-en-v1-5-q")]
    GTEBaseENV15Q,
    /// Alibaba-NLP/gte-large-en-v1.5
    #[value(name = "gte-large-en-v1-5")]
    GTELargeENV15,
    /// Quantized Alibaba-NLP/gte-large-en-v1.5
    #[value(name = "gte-large-en-v1-5-q")]
    GTELargeENV15Q,
    /// Qdrant/clip-ViT-B-32-text
    #[value(name = "clip-vit-b-32")]
    ClipVitB32,
    /// jinaai/jina-embeddings-v2-base-code
    #[value(name = "jina-embeddings-v2-base-code")]
    JinaEmbeddingsV2BaseCode,
    /// jinaai/jina-embeddings-v2-base-en
    #[value(name = "jina-embeddings-v2-base-en")]
    JinaEmbeddingsV2BaseEN,
    /// onnx-community/embeddinggemma-300m-ONNX
    #[value(name = "embedding-gemma-300m")]
    EmbeddingGemma300M,
    /// Quantized (4-bit) onnx-community/embeddinggemma-300m-ONNX
    #[value(name = "embedding-gemma-300m-q4")]
    EmbeddingGemma300MQ4,
    /// Quantized onnx-community/embeddinggemma-300m-ONNX
    #[value(name = "embedding-gemma-300m-q")]
    EmbeddingGemma300MQ,
    /// snowflake/snowflake-arctic-embed-xs
    #[value(name = "snowflake-arctic-embed-xs")]
    SnowflakeArcticEmbedXS,
    /// Quantized snowflake/snowflake-arctic-embed-xs
    #[value(name = "snowflake-arctic-embed-xs-q")]
    SnowflakeArcticEmbedXSQ,
    /// snowflake/snowflake-arctic-embed-s
    #[value(name = "snowflake-arctic-embed-s")]
    SnowflakeArcticEmbedS,
    /// Quantized snowflake/snowflake-arctic-embed-s
    #[value(name = "snowflake-arctic-embed-s-q")]
    SnowflakeArcticEmbedSQ,
    /// snowflake/snowflake-arctic-embed-m
    #[value(name = "snowflake-arctic-embed-m")]
    SnowflakeArcticEmbedM,
    /// Quantized snowflake/snowflake-arctic-embed-m
    #[value(name = "snowflake-arctic-embed-m-q")]
    SnowflakeArcticEmbedMQ,
    /// snowflake/snowflake-arctic-embed-m-long
    #[value(name = "snowflake-arctic-embed-m-long")]
    SnowflakeArcticEmbedMLong,
    /// Quantized snowflake/snowflake-arctic-embed-m-long
    #[value(name = "snowflake-arctic-embed-m-long-q")]
    SnowflakeArcticEmbedMLongQ,
    /// snowflake/snowflake-arctic-embed-l
    #[value(name = "snowflake-arctic-embed-l")]
    SnowflakeArcticEmbedL,
    /// Quantized snowflake/snowflake-arctic-embed-l
    #[value(name = "snowflake-arctic-embed-l-q")]
    SnowflakeArcticEmbedLQ,
}

#[derive(clap::Args, Debug, Clone)]
pub struct ModelArgs {
    /// Use GPU acceleration (only available if built with `--features accel`)
    #[cfg(feature = "accel")]
    #[arg(short, long)]
    pub accel: bool,

    #[arg(long, value_enum, default_value = "bge-small-en-v1-5")]
    pub model: EmbeddingModel,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Fetch messages from specified channels
    Fetch {
        /// Channel IDs to fetch
        #[arg(value_parser = clap::value_parser!(u64))]
        channel_ids: Vec<u64>,
    },
    Embed {
        #[command(flatten)]
        model: ModelArgs,
    },
    Search {
        query: String,
        #[command(flatten)]
        model: ModelArgs,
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
