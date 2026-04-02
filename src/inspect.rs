//! File inspection for safetensors and GGUF files.
//!
//! Detects the format by magic bytes / extension, then prints a human-readable
//! summary including:
//!
//! - Format, file size
//! - Tensor count and dtype distribution
//! - Model architecture (when detectable from metadata)

use std::collections::HashMap;
use std::fs;
use std::io::BufReader;
use std::path::Path;

use anyhow::{bail, Context, Result};
use gguf_rs_lib::reader::file_reader::GGUFFileReader;
use safetensors::SafeTensors;

/// GGUF magic bytes: the ASCII string "GGUF" = 0x46554747 little-endian.
const GGUF_MAGIC: u32 = 0x46554747;

/// Run the inspect subcommand.
pub fn run(input: &Path) -> Result<()> {
    let meta = fs::metadata(input).with_context(|| format!("Cannot stat {}", input.display()))?;
    let file_size = meta.len();

    // Read the first 4 bytes to determine format
    let first4 = read_first_bytes(input, 4)?;
    let is_gguf = first4.len() == 4
        && u32::from_le_bytes([first4[0], first4[1], first4[2], first4[3]]) == GGUF_MAGIC;

    if is_gguf {
        inspect_gguf(input, file_size)
    } else if input
        .extension()
        .map(|e| e == "safetensors")
        .unwrap_or(false)
    {
        inspect_safetensors(input, file_size)
    } else {
        bail!(
            "Cannot determine format of {}. \
            Expected a .safetensors file or a GGUF file (magic GGUF).",
            input.display()
        );
    }
}

// ── GGUF inspection ──────────────────────────────────────────────────────────

fn inspect_gguf(path: &Path, file_size: u64) -> Result<()> {
    let file = fs::File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
    let reader_inner = BufReader::new(file);
    let reader = GGUFFileReader::new(reader_inner)
        .with_context(|| format!("Failed to parse GGUF file {}", path.display()))?;

    let header = reader.header();
    let metadata = reader.metadata();
    let tensor_infos = reader.tensor_infos();

    // Dtype distribution
    let mut dtype_count: HashMap<String, usize> = HashMap::new();
    for t in tensor_infos {
        *dtype_count
            .entry(t.tensor_type().name().to_string())
            .or_insert(0) += 1;
    }

    // Total tensor bytes
    let total_tensor_bytes: u64 = tensor_infos.iter().map(|t| t.expected_data_size()).sum();

    println!("───────────────────────────────────");
    println!("File            : {}", path.display());
    println!("Format          : GGUF v{}", header.version);
    println!("File size       : {}", human_bytes(file_size));
    println!("Tensors         : {}", tensor_infos.len());
    println!("Tensor data     : {}", human_bytes(total_tensor_bytes));
    println!("Metadata keys   : {}", metadata.len());

    // Architecture (best-effort)
    if let Some(arch) = metadata.get_string("general.architecture") {
        println!("Architecture    : {}", arch);
    }
    if let Some(name) = metadata.get_string("general.name") {
        println!("Model name      : {}", name);
    }

    println!("\nDtype distribution:");
    let mut dtype_pairs: Vec<_> = dtype_count.iter().collect();
    dtype_pairs.sort_by_key(|(k, _)| k.as_str());
    for (dtype, count) in &dtype_pairs {
        println!("  {:10}  {:6} tensors", dtype, count);
    }

    println!("\nFirst 20 tensors:");
    for t in tensor_infos.iter().take(20) {
        let shape_str = format_shape(t.shape().dims());
        println!(
            "  {:50}  {:6}  {}",
            t.name(),
            t.tensor_type().name(),
            shape_str
        );
    }
    if tensor_infos.len() > 20 {
        println!("  ... ({} more)", tensor_infos.len() - 20);
    }

    Ok(())
}

// ── safetensors inspection ───────────────────────────────────────────────────

fn inspect_safetensors(path: &Path, file_size: u64) -> Result<()> {
    let data = fs::read(path).with_context(|| format!("Cannot read {}", path.display()))?;
    let st = SafeTensors::deserialize(&data)
        .with_context(|| format!("Failed to parse safetensors file {}", path.display()))?;

    // tensors() returns Vec<(String, TensorView)> in safetensors 0.7
    let mut tensors: Vec<(String, safetensors::tensor::TensorView<'_>)> = st.tensors();
    tensors.sort_by(|(a, _), (b, _)| a.cmp(b));

    let mut dtype_count: HashMap<String, usize> = HashMap::new();
    let mut total_elements: u64 = 0;
    for (_, tv) in &tensors {
        let dtype_str = format!("{:?}", tv.dtype());
        *dtype_count.entry(dtype_str).or_insert(0) += 1;
        total_elements += tv.shape().iter().product::<usize>() as u64;
    }

    println!("───────────────────────────────────");
    println!("File            : {}", path.display());
    println!("Format          : safetensors");
    println!("File size       : {}", human_bytes(file_size));
    println!("Tensors         : {}", tensors.len());
    println!("Total elements  : {}", total_elements);

    println!("\nDtype distribution:");
    let mut dtype_pairs: Vec<_> = dtype_count.iter().collect();
    dtype_pairs.sort_by_key(|(k, _)| k.as_str());
    for (dtype, count) in &dtype_pairs {
        println!("  {:10}  {:6} tensors", dtype, count);
    }

    println!("\nFirst 20 tensors:");
    for (name, tv) in tensors.iter().take(20) {
        let shape_str = format_shape_usize(tv.shape());
        println!(
            "  {:50}  {:8}  {}",
            name,
            format!("{:?}", tv.dtype()),
            shape_str
        );
    }
    if tensors.len() > 20 {
        println!("  ... ({} more)", tensors.len() - 20);
    }

    Ok(())
}

// ── Utilities ────────────────────────────────────────────────────────────────

fn read_first_bytes(path: &Path, n: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut f = fs::File::open(path)?;
    let mut buf = vec![0u8; n];
    let read = f.read(&mut buf)?;
    buf.truncate(read);
    Ok(buf)
}

fn format_shape(dims: &[u64]) -> String {
    let parts: Vec<String> = dims.iter().map(|d| d.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

fn format_shape_usize(dims: &[usize]) -> String {
    let parts: Vec<String> = dims.iter().map(|d| d.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

fn human_bytes(n: u64) -> String {
    if n < 1024 {
        format!("{} B", n)
    } else if n < 1024 * 1024 {
        format!("{:.1} KB", n as f64 / 1024.0)
    } else if n < 1024 * 1024 * 1024 {
        format!("{:.1} MB", n as f64 / 1_048_576.0)
    } else {
        format!("{:.2} GB", n as f64 / 1_073_741_824.0)
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_human_bytes() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1536), "1.5 KB");
        assert_eq!(human_bytes(2 * 1024 * 1024), "2.0 MB");
        assert_eq!(human_bytes(2 * 1024 * 1024 * 1024), "2.00 GB");
    }

    #[test]
    fn test_format_shape() {
        assert_eq!(format_shape(&[2, 3]), "[2, 3]");
        assert_eq!(format_shape(&[128]), "[128]");
        assert_eq!(format_shape(&[]), "[]");
    }

    #[test]
    fn test_format_shape_usize() {
        assert_eq!(format_shape_usize(&[4, 5, 6]), "[4, 5, 6]");
    }

    #[test]
    fn test_inspect_rejects_unknown_extension() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.bin");
        fs::write(&path, b"\x00\x00\x00\x00garbage").unwrap();
        assert!(run(&path).is_err());
    }

    #[test]
    fn test_inspect_gguf_minimal() {
        // Build a tiny valid GGUF in memory and write it to disk.
        use gguf_rs_lib::builder::gguf_builder::GGUFBuilder;
        use gguf_rs_lib::format::types::GGUFTensorType;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.gguf");

        let data = vec![0u8; 4]; // one F32 scalar-like tensor
        GGUFBuilder::new()
            .add_metadata(
                "general.architecture",
                gguf_rs_lib::format::metadata::MetadataValue::String("test".to_string()),
            )
            .add_tensor("test.weight", vec![1], GGUFTensorType::F32, data)
            .unwrap()
            .build_to_file(&path)
            .unwrap();

        // inspect should succeed without panic
        assert!(run(&path).is_ok());
    }
}
