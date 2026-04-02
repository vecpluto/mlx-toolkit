# Contributing to mlx-toolkit

## Development Setup

### Prerequisites

- macOS with Apple Silicon (M1+)
- Rust 1.85+
- Xcode Command Line Tools

### Build

```bash
git clone <your-fork-or-repo-url>
cd mlx-toolkit
cargo build --release
```

### Test

```bash
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
```

## Project Structure

- `src/main.rs` — CLI entry point and command dispatch
- `src/convert.rs` — safetensors to GGUF conversion pipeline
- `src/inspect.rs` — file inspection for safetensors and GGUF
- `src/tensor_map.rs` — architecture detection and tensor name mapping

## Adding a New Architecture

1. Add architecture detection in `src/tensor_map.rs`
2. Add the GGUF metadata tag mapping
3. Extend tensor name mapping coverage for the new layout
4. Update conversion tests as needed
5. Update `README.md` with the newly supported architecture

## Code Standards

- Zero clippy warnings (`cargo clippy --all-targets -- -D warnings`)
- All tests passing (`cargo test`)
- Formatted with rustfmt (`cargo fmt --all`)
- Make minimal, targeted changes that preserve existing behavior

## Pull Requests

- One logical change per PR
- Include tests for behavior changes when practical
- Update `README.md` for user-facing changes
- Run the full check suite before submitting

