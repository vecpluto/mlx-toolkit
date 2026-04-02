//! safetensors → GGUF conversion logic.
//!
//! # Flow
//!
//! 1. Read `config.json` from the input directory.
//! 2. Discover and sort safetensors shard files.
//! 3. For each tensor, map the HF name to GGUF and convert its dtype.
//! 4. Build the GGUF file via [`gguf_rs_lib::builder::gguf_builder::GGUFBuilder`].
//!
//! # Dtype handling
//!
//! | safetensors dtype | GGUF output |
//! |-------------------|-------------|
//! | F32               | F32         |
//! | F16               | F16 or F32  |
//! | BF16              | F16 or F32  |
//! | I32 / I64         | kept as-is  |
//! | other             | skipped     |

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use gguf_rs_lib::builder::gguf_builder::GGUFBuilder;
use gguf_rs_lib::format::metadata::MetadataValue;
use gguf_rs_lib::format::types::GGUFTensorType;
use half::bf16;
use indicatif::{ProgressBar, ProgressStyle};
use safetensors::SafeTensors;
use serde::Deserialize;

use crate::tensor_map::{map_tensor_name, Architecture};

// ── Config.json schema ──────────────────────────────────────────────────────

/// Subset of HuggingFace `config.json` fields we care about.
#[derive(Debug, Deserialize)]
#[allow(dead_code)] // all fields are part of the JSON schema; not all are used
pub struct ModelConfig {
    pub model_type: Option<String>,
    pub hidden_size: Option<u64>,
    pub num_hidden_layers: Option<u64>,
    pub num_attention_heads: Option<u64>,
    pub num_key_value_heads: Option<u64>,
    pub intermediate_size: Option<u64>,
    pub max_position_embeddings: Option<u64>,
    pub vocab_size: Option<u64>,
    pub rms_norm_eps: Option<f64>,
    pub rope_theta: Option<f64>,
    pub head_dim: Option<u64>,
    pub torch_dtype: Option<String>,
    pub architectures: Option<Vec<String>>,
}

// ── Quantization mode ────────────────────────────────────────────────────────

/// Supported output quantization modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    /// 32-bit float output.
    F32,
    /// 16-bit float — no quantization, lossless for F16/BF16 models.
    F16,
}

impl QuantMode {
    pub fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            "q4_0" | "q4_1" | "q8_0" => {
                bail!("Quantization not yet implemented. Use f16 or f32.")
            }
            other => bail!("Unknown output type '{}'. Supported: f16, f32", other),
        }
    }
}

// ── Entry point ──────────────────────────────────────────────────────────────

/// Run the convert subcommand.
pub fn run(input: &Path, output: &Path, quantize: &str) -> Result<()> {
    let quant_mode = QuantMode::from_str(quantize)?;

    // --- 1. Load config.json ---
    let config_path = input.join("config.json");
    let config: ModelConfig = {
        let raw = fs::read_to_string(&config_path)
            .with_context(|| format!("Cannot read config.json at {}", config_path.display()))?;
        serde_json::from_str(&raw).context("Failed to parse config.json")?
    };

    let model_type = config.model_type.as_deref().unwrap_or("unknown");
    let arch = Architecture::from_model_type(model_type);
    let gguf_arch = arch.gguf_tag(model_type)?;

    println!("Model type : {model_type}");
    println!("Architecture : {gguf_arch}");

    // --- 2. Discover shard files ---
    let shards = discover_shards(input)?;
    println!("Shard files : {}", shards.len());

    // --- 3. Build GGUF metadata ---
    let mut builder = GGUFBuilder::new()
        .add_metadata(
            "general.architecture",
            MetadataValue::String(gguf_arch.to_string()),
        )
        .add_metadata(
            "general.name",
            MetadataValue::String(
                input
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("model")
                    .to_string(),
            ),
        );

    // File type: 0 = F32, 1 = F16
    let file_type: u32 = match quant_mode {
        QuantMode::F32 => 0,
        QuantMode::F16 => 1,
    };
    builder = builder.add_metadata("general.file_type", MetadataValue::U32(file_type));

    builder = add_arch_metadata(builder, &config, gguf_arch);

    // --- 4. Load and map tensors ---
    let pb = ProgressBar::new(0);
    pb.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} [{bar:40.cyan/blue}] {pos}/{len} tensors  {msg}",
        )
        .unwrap()
        .progress_chars("=>-"),
    );

    // Collect all (gguf_name, gguf_type, bytes) in insertion order.
    let mut tensors: Vec<(String, Vec<u64>, GGUFTensorType, Vec<u8>)> = Vec::new();
    let mut seen: HashMap<String, ()> = HashMap::new();

    for shard_path in &shards {
        let bytes = fs::read(shard_path)
            .with_context(|| format!("Cannot read shard {}", shard_path.display()))?;
        let st = SafeTensors::deserialize(&bytes).with_context(|| {
            format!("Failed to parse safetensors shard {}", shard_path.display())
        })?;

        pb.set_length(pb.length().unwrap_or(0) + st.len() as u64);

        for (hf_name, tensor_view) in st.tensors() {
            pb.inc(1);
            pb.set_message(hf_name.clone());

            let gguf_name = match map_tensor_name(&hf_name, arch) {
                Some(n) => n,
                None => {
                    // silently skip (rotary caches etc.)
                    continue;
                }
            };

            if seen.contains_key(&gguf_name) {
                // duplicate across shards — keep first occurrence
                continue;
            }
            seen.insert(gguf_name.clone(), ());

            // Derive shape: GGUF stores dims in the same order as HF (row-major).
            let shape: Vec<u64> = tensor_view.shape().iter().map(|&d| d as u64).collect();
            if shape.is_empty() {
                continue; // skip 0-dim tensors (scalars)
            }

            // Convert dtype and obtain raw bytes.
            let (gguf_type, raw) =
                convert_tensor_bytes(tensor_view.data(), tensor_view.dtype(), quant_mode)
                    .with_context(|| format!("Tensor '{}' dtype conversion failed", hf_name))?;

            match gguf_type {
                Some(t) => tensors.push((gguf_name, shape, t, raw)),
                None => {
                    // dtype not supported; skip silently
                    eprintln!(
                        "  skip  {hf_name}  (dtype {:?} not supported)",
                        tensor_view.dtype()
                    );
                }
            }
        }
    }

    pb.finish_with_message("done");
    println!("Mapped tensors : {}", tensors.len());

    // --- 5. Add tensors to builder ---
    for (name, shape, gguf_type, data) in tensors {
        builder = builder
            .add_tensor(&name, shape, gguf_type, data)
            .with_context(|| format!("Failed to add tensor '{name}' to GGUF builder"))?;
    }

    // --- 6. Write output ---
    let result = builder
        .build_to_file(output)
        .with_context(|| format!("Failed to write GGUF file to {}", output.display()))?;

    println!(
        "Written {} ({:.1} MB)",
        output.display(),
        result.total_bytes_written as f64 / 1_048_576.0
    );

    Ok(())
}

// ── Shard discovery ──────────────────────────────────────────────────────────

/// Find and sort all `.safetensors` files in `dir`.
///
/// Tries to read the shard index (`model.safetensors.index.json`) first for
/// canonical ordering; falls back to lexicographic sort.
fn discover_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    // Check for sharded index file
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        return discover_shards_from_index(dir, &index_path);
    }

    // Single-file model
    let single = dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec![single]);
    }

    // Glob for any *.safetensors in the directory
    let mut shards: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("Cannot list directory {}", dir.display()))?
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            if path.extension()?.to_str()? == "safetensors" {
                Some(path)
            } else {
                None
            }
        })
        .collect();

    if shards.is_empty() {
        bail!("No .safetensors files found in {}", dir.display());
    }

    shards.sort();
    Ok(shards)
}

#[derive(Deserialize)]
struct ShardIndex {
    weight_map: HashMap<String, String>,
}

fn discover_shards_from_index(dir: &Path, index_path: &Path) -> Result<Vec<PathBuf>> {
    let raw = fs::read_to_string(index_path)?;
    let index: ShardIndex = serde_json::from_str(&raw).context("Failed to parse shard index")?;
    let canonical_dir = dir
        .canonicalize()
        .with_context(|| format!("Cannot canonicalize input directory {}", dir.display()))?;

    // Deduplicate and sort shard filenames
    let mut shard_files: Vec<String> = index.weight_map.into_values().collect();
    shard_files.sort();
    shard_files.dedup();

    let mut paths = Vec::with_capacity(shard_files.len());
    for shard_file in shard_files {
        let path = dir.join(&shard_file);
        if !path.exists() {
            bail!("Shard file not found: {}", path.display());
        }
        let canonical_path = path
            .canonicalize()
            .with_context(|| format!("Cannot canonicalize shard path {}", path.display()))?;
        if !canonical_path.starts_with(&canonical_dir) {
            bail!("Shard path escapes input directory: {shard_file}");
        }
        paths.push(canonical_path);
    }

    Ok(paths)
}

// ── Dtype conversion ─────────────────────────────────────────────────────────

/// Convert raw safetensors bytes + dtype to GGUF bytes.
///
/// Returns `(None, _)` when the dtype is not supported in the target mode.
fn convert_tensor_bytes(
    data: &[u8],
    dtype: safetensors::Dtype,
    mode: QuantMode,
) -> Result<(Option<GGUFTensorType>, Vec<u8>)> {
    match (dtype, mode) {
        // --- F32 ---
        (safetensors::Dtype::F32, _) => {
            // Always store F32 as-is (GGUF F32).
            Ok((Some(GGUFTensorType::F32), data.to_vec()))
        }

        // --- F16 ---
        (safetensors::Dtype::F16, QuantMode::F32) => {
            let f32_bytes = f16_to_f32_bytes(data)?;
            Ok((Some(GGUFTensorType::F32), f32_bytes))
        }
        (safetensors::Dtype::F16, QuantMode::F16) => Ok((Some(GGUFTensorType::F16), data.to_vec())),
        (safetensors::Dtype::BF16, QuantMode::F32) => {
            let f32_bytes = bf16_to_f32_bytes(data)?;
            Ok((Some(GGUFTensorType::F32), f32_bytes))
        }
        (safetensors::Dtype::BF16, QuantMode::F16) => {
            let f16_bytes = bf16_to_f16_bytes(data)?;
            Ok((Some(GGUFTensorType::F16), f16_bytes))
        }

        // --- Integer types ---
        (safetensors::Dtype::I32, _) => Ok((Some(GGUFTensorType::I32), data.to_vec())),
        (safetensors::Dtype::I64, _) => Ok((Some(GGUFTensorType::I64), data.to_vec())),
        (safetensors::Dtype::I16, _) => Ok((Some(GGUFTensorType::I16), data.to_vec())),
        (safetensors::Dtype::I8, _) => Ok((Some(GGUFTensorType::I8), data.to_vec())),

        // Unsupported
        (other, _) => {
            eprintln!("  Unsupported dtype {other:?}; tensor will be skipped");
            Ok((None, Vec::new()))
        }
    }
}

/// Convert little-endian F16 bytes to little-endian F32 bytes.
fn f16_to_f32_bytes(data: &[u8]) -> Result<Vec<u8>> {
    if !data.len().is_multiple_of(2) {
        bail!("F16 data has odd length {}", data.len());
    }
    let mut out = Vec::with_capacity(data.len() * 2);
    for chunk in data.chunks_exact(2) {
        let value = half::f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
        out.extend_from_slice(&value.to_le_bytes());
    }
    Ok(out)
}

/// Convert little-endian BF16 bytes to little-endian F16 bytes.
///
/// BF16 has the same exponent width as F32 (8 bits) but only 7 mantissa bits.
/// F16 has 5 exponent bits and 10 mantissa bits. We go through f32 as the
/// intermediate representation to avoid losing the exponent range silently.
fn bf16_to_f16_bytes(data: &[u8]) -> Result<Vec<u8>> {
    if !data.len().is_multiple_of(2) {
        bail!("BF16 data has odd length {}", data.len());
    }
    let mut out = Vec::with_capacity(data.len());
    for chunk in data.chunks_exact(2) {
        let b = bf16::from_le_bytes([chunk[0], chunk[1]]);
        let h = half::f16::from_f32(b.to_f32());
        out.extend_from_slice(&h.to_le_bytes());
    }
    Ok(out)
}

/// Convert little-endian BF16 bytes to little-endian F32 bytes.
fn bf16_to_f32_bytes(data: &[u8]) -> Result<Vec<u8>> {
    if !data.len().is_multiple_of(2) {
        bail!("BF16 data has odd length {}", data.len());
    }
    let mut out = Vec::with_capacity(data.len() * 2);
    for chunk in data.chunks_exact(2) {
        let value = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
        out.extend_from_slice(&value.to_le_bytes());
    }
    Ok(out)
}

// ── Metadata helpers ─────────────────────────────────────────────────────────

/// Populate architecture-specific GGUF metadata from `config.json`.
fn add_arch_metadata(mut builder: GGUFBuilder, cfg: &ModelConfig, tag: &str) -> GGUFBuilder {
    macro_rules! meta_u32 {
        ($key:expr, $val:expr) => {
            if let Some(v) = $val {
                builder =
                    builder.add_metadata(format!("{}.{}", tag, $key), MetadataValue::U32(v as u32));
            }
        };
    }
    macro_rules! meta_u64 {
        ($key:expr, $val:expr) => {
            if let Some(v) = $val {
                builder = builder.add_metadata(format!("{}.{}", tag, $key), MetadataValue::U64(v));
            }
        };
    }
    macro_rules! meta_f32 {
        ($key:expr, $val:expr) => {
            if let Some(v) = $val {
                builder =
                    builder.add_metadata(format!("{}.{}", tag, $key), MetadataValue::F32(v as f32));
            }
        };
    }

    meta_u32!("block_count", cfg.num_hidden_layers);
    meta_u32!("head_count", cfg.num_attention_heads);
    meta_u32!("head_count_kv", cfg.num_key_value_heads);
    meta_u64!("context_length", cfg.max_position_embeddings);
    meta_u64!("embedding_length", cfg.hidden_size);
    meta_u64!("feed_forward_length", cfg.intermediate_size);
    meta_u64!("rope.dimension_count", cfg.head_dim);
    meta_f32!("attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
    meta_f32!("rope.freq_base", cfg.rope_theta);

    if let Some(vs) = cfg.vocab_size {
        builder =
            builder.add_metadata(format!("{}.vocab_size", tag), MetadataValue::U32(vs as u32));
    }

    builder
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quant_mode_parsing() {
        assert_eq!(QuantMode::from_str("f32").unwrap(), QuantMode::F32);
        assert_eq!(QuantMode::from_str("f16").unwrap(), QuantMode::F16);
        assert_eq!(QuantMode::from_str("F16").unwrap(), QuantMode::F16);
        assert_eq!(
            QuantMode::from_str("q4_0").unwrap_err().to_string(),
            "Quantization not yet implemented. Use f16 or f32."
        );
        assert_eq!(
            QuantMode::from_str("q4_1").unwrap_err().to_string(),
            "Quantization not yet implemented. Use f16 or f32."
        );
        assert_eq!(
            QuantMode::from_str("q8_0").unwrap_err().to_string(),
            "Quantization not yet implemented. Use f16 or f32."
        );
        assert_eq!(
            QuantMode::from_str("q2_k").unwrap_err().to_string(),
            "Unknown output type 'q2_k'. Supported: f16, f32"
        );
    }

    #[test]
    fn test_bf16_to_f16_bytes_round_trip() {
        // Encode 1.0_f32 as BF16
        let f32_val: f32 = 1.0;
        let bf16_val = bf16::from_f32(f32_val);
        let bf16_bytes = bf16_val.to_le_bytes().to_vec();

        let f16_bytes = bf16_to_f16_bytes(&bf16_bytes).unwrap();
        assert_eq!(f16_bytes.len(), 2);

        let f16_val = half::f16::from_le_bytes([f16_bytes[0], f16_bytes[1]]);
        // Should round-trip to 1.0 exactly (it's representable in F16)
        assert!((f16_val.to_f32() - 1.0_f32).abs() < 1e-3);
    }

    #[test]
    fn test_bf16_to_f16_bytes_odd_length_error() {
        let bad = vec![0u8; 3];
        assert!(bf16_to_f16_bytes(&bad).is_err());
    }

    #[test]
    fn test_convert_tensor_bytes_f32_passthrough() {
        let data = 1.0_f32.to_le_bytes().to_vec();
        let (ty, out) =
            convert_tensor_bytes(&data, safetensors::Dtype::F32, QuantMode::F16).unwrap();
        assert_eq!(ty, Some(GGUFTensorType::F32));
        assert_eq!(out, data);
    }

    #[test]
    fn test_convert_tensor_bytes_f16_passthrough() {
        let data = vec![0u8; 4]; // two f16 zeros
        let (ty, out) =
            convert_tensor_bytes(&data, safetensors::Dtype::F16, QuantMode::F16).unwrap();
        assert_eq!(ty, Some(GGUFTensorType::F16));
        assert_eq!(out, data);
    }

    #[test]
    fn test_convert_tensor_bytes_f16_to_f32() {
        let f16_one = half::f16::from_f32(1.0_f32).to_le_bytes().to_vec();
        let (ty, out) =
            convert_tensor_bytes(&f16_one, safetensors::Dtype::F16, QuantMode::F32).unwrap();
        assert_eq!(ty, Some(GGUFTensorType::F32));
        assert_eq!(out, 1.0_f32.to_le_bytes().to_vec());
    }

    #[test]
    fn test_convert_tensor_bytes_bf16_to_f16() {
        let bf16_one = bf16::from_f32(2.0_f32).to_le_bytes().to_vec();
        let (ty, out) =
            convert_tensor_bytes(&bf16_one, safetensors::Dtype::BF16, QuantMode::F16).unwrap();
        assert_eq!(ty, Some(GGUFTensorType::F16));
        assert_eq!(out.len(), 2);
        let f16_val = half::f16::from_le_bytes([out[0], out[1]]);
        assert!((f16_val.to_f32() - 2.0_f32).abs() < 1e-3);
    }

    #[test]
    fn test_convert_tensor_bytes_bf16_to_f32() {
        let bf16_one = bf16::from_f32(2.0_f32).to_le_bytes().to_vec();
        let (ty, out) =
            convert_tensor_bytes(&bf16_one, safetensors::Dtype::BF16, QuantMode::F32).unwrap();
        assert_eq!(ty, Some(GGUFTensorType::F32));
        assert_eq!(out, 2.0_f32.to_le_bytes().to_vec());
    }

    #[test]
    fn test_discover_shards_single_file() {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("model.safetensors");
        fs::write(&shard, b"").unwrap();

        let found = discover_shards(dir.path()).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0], shard);
    }

    #[test]
    fn test_discover_shards_no_files_error() {
        let dir = tempfile::tempdir().unwrap();
        // No .safetensors files
        fs::write(dir.path().join("config.json"), "{}").unwrap();
        assert!(discover_shards(dir.path()).is_err());
    }

    #[test]
    fn test_discover_shards_index() {
        let dir = tempfile::tempdir().unwrap();

        // Create dummy shard files
        let s1 = "model-00001-of-00002.safetensors";
        let s2 = "model-00002-of-00002.safetensors";
        fs::write(dir.path().join(s1), b"").unwrap();
        fs::write(dir.path().join(s2), b"").unwrap();

        let index_json = format!(
            r#"{{"weight_map":{{"a.weight":"{}","b.weight":"{}"}}}}"#,
            s1, s2
        );
        fs::write(dir.path().join("model.safetensors.index.json"), index_json).unwrap();

        let shards = discover_shards(dir.path()).unwrap();
        assert_eq!(shards.len(), 2);
    }

    #[test]
    fn test_discover_shards_index_rejects_path_traversal() {
        let dir = tempfile::tempdir().unwrap();
        let parent = dir.path().parent().unwrap();
        let outside_dir = tempfile::tempdir_in(parent).unwrap();
        let outside_file = outside_dir.path().join("evil.safetensors");
        fs::write(&outside_file, b"").unwrap();

        let escaped = format!(
            "../{}/evil.safetensors",
            outside_dir.path().file_name().unwrap().to_str().unwrap()
        );
        let index_json = format!(r#"{{"weight_map":{{"a.weight":"{}"}}}}"#, escaped);
        fs::write(dir.path().join("model.safetensors.index.json"), index_json).unwrap();

        let err = discover_shards(dir.path()).unwrap_err().to_string();
        assert_eq!(
            err,
            format!("Shard path escapes input directory: {escaped}")
        );
    }

    #[test]
    fn test_add_arch_metadata_keys() {
        let cfg = ModelConfig {
            model_type: Some("llama".to_string()),
            hidden_size: Some(2048),
            num_hidden_layers: Some(32),
            num_attention_heads: Some(16),
            num_key_value_heads: Some(4),
            intermediate_size: Some(8192),
            max_position_embeddings: Some(4096),
            vocab_size: Some(32000),
            rms_norm_eps: Some(1e-5),
            rope_theta: Some(10000.0),
            head_dim: Some(128),
            torch_dtype: None,
            architectures: None,
        };

        let builder = GGUFBuilder::new();
        let builder = add_arch_metadata(builder, &cfg, "llama");
        // We just verify the builder has metadata (count > 0)
        assert!(builder.metadata_count() > 0);
    }
}
