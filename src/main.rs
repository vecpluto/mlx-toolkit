//! mlx-toolkit — CLI for MLX and GGUF model operations.
//!
//! # Subcommands
//!
//! - `convert` — Convert safetensors models to GGUF format.
//! - `inspect` — Inspect a safetensors or GGUF file.

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

mod convert;
mod inspect;
mod tensor_map;

#[derive(Parser, Debug)]
#[command(
    name = "mlx-toolkit",
    version,
    about = "Convert and inspect HuggingFace / GGUF model files"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Convert a safetensors model directory to a GGUF file.
    Convert {
        /// Directory containing safetensors file(s) and config.json.
        #[arg(short, long)]
        input: PathBuf,

        /// Output GGUF file path.
        #[arg(short, long)]
        output: PathBuf,

        /// Output type: f16 or f32 (default: f16). Quantized formats are not yet implemented.
        #[arg(long, default_value = "f16")]
        quantize: String,
    },

    /// Inspect a safetensors or GGUF file, printing format, tensors, and metadata.
    Inspect {
        /// File to inspect.
        #[arg(short, long)]
        input: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Convert {
            input,
            output,
            quantize,
        } => {
            convert::run(&input, &output, &quantize)?;
        }
        Commands::Inspect { input } => {
            inspect::run(&input)?;
        }
    }

    Ok(())
}
