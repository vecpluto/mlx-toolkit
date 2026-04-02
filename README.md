# mlx-toolkit

`mlx-toolkit` is a Rust CLI for converting Hugging Face `safetensors` model directories into GGUF files on macOS, plus inspecting existing `safetensors` and GGUF files.

## Features

- Convert `safetensors` model directories to GGUF
- Inspect `safetensors` and GGUF files
- Target Apple Silicon / Mac workflows

## Installation

Build the release binary with Cargo:

```bash
cargo build --release
```

The compiled binary will be available at `target/release/mlx-toolkit`.

## Usage

### Convert a model directory to GGUF

```bash
./target/release/mlx-toolkit convert \
  --input /path/to/model-directory \
  --output /path/to/model.gguf \
  --quantize f16
```

Write F32 output instead:

```bash
./target/release/mlx-toolkit convert \
  --input /path/to/model-directory \
  --output /path/to/model-f32.gguf \
  --quantize f32
```

### Inspect a model file

Inspect a `safetensors` shard or GGUF file:

```bash
./target/release/mlx-toolkit inspect --input /path/to/model.safetensors
./target/release/mlx-toolkit inspect --input /path/to/model.gguf
```

## Supported Architectures

- Llama
- Qwen3
- Mistral

## Current Limitations

- Quantization is not implemented yet
- Output types are limited to `f16` and `f32`
- Quantized flags such as `q4_0`, `q4_1`, and `q8_0` are rejected with a clear error

