//! HuggingFace → GGUF tensor name mapping.
//!
//! Supports Llama-family architectures (LlamaForCausalLM, Qwen3ForCausalLM,
//! MistralForCausalLM, etc.) which share the same layer structure.
//!
//! # Naming convention
//!
//! HuggingFace tensors use Python-style dotted paths:
//! `model.layers.0.self_attn.q_proj.weight`
//!
//! GGUF tensors use a compact notation:
//! `blk.0.attn_q.weight`
//!
//! The mapping is architecture-specific; we resolve it from `model_type` in
//! `config.json`.

use anyhow::{bail, Result};

/// Detected model architecture for tensor-name routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    /// Llama / Llama-2 / Llama-3 family.
    Llama,
    /// Qwen / Qwen2 / Qwen3 family (same layer structure as Llama).
    Qwen,
    /// Mistral / Mixtral (same layer structure).
    Mistral,
    /// Unsupported architecture.
    Unknown,
}

impl Architecture {
    /// Detect architecture from the `model_type` field in `config.json`.
    pub fn from_model_type(model_type: &str) -> Self {
        match model_type.to_lowercase().as_str() {
            t if t.starts_with("llama") => Self::Llama,
            t if t.starts_with("qwen") => Self::Qwen,
            t if t.starts_with("mistral") || t.starts_with("mixtral") => Self::Mistral,
            _ => Self::Unknown,
        }
    }

    /// Return the GGUF architecture tag used in metadata keys
    /// (e.g. `llama.context_length`, `qwen2.embedding_length`).
    pub fn gguf_tag(self, model_type: &str) -> Result<&'static str> {
        match self {
            Self::Llama => Ok("llama"),
            Self::Qwen => Ok("qwen2"),
            Self::Mistral => Ok("llama"),
            Self::Unknown => {
                bail!("Unsupported architecture: '{model_type}'. Supported: llama, qwen3, mistral")
            }
        }
    }
}

/// Map a HuggingFace tensor name to its GGUF equivalent.
///
/// Returns `None` when the tensor should be skipped (e.g. rotary embedding
/// caches that have no GGUF counterpart).
///
/// # Examples
///
/// ```
/// use mlx_toolkit::tensor_map::{map_tensor_name, Architecture};
///
/// assert_eq!(
///     map_tensor_name("model.embed_tokens.weight", Architecture::Llama),
///     Some("token_embd.weight".to_string())
/// );
/// assert_eq!(
///     map_tensor_name("model.layers.0.self_attn.q_proj.weight", Architecture::Llama),
///     Some("blk.0.attn_q.weight".to_string())
/// );
/// assert_eq!(
///     map_tensor_name("model.rotary_emb.inv_freq", Architecture::Llama),
///     None
/// );
/// ```
pub fn map_tensor_name(hf_name: &str, _arch: Architecture) -> Option<String> {
    // --- Global tensors (no layer index) ---
    if hf_name == "model.embed_tokens.weight" {
        return Some("token_embd.weight".to_string());
    }
    if hf_name == "model.norm.weight" {
        return Some("output_norm.weight".to_string());
    }
    if hf_name == "lm_head.weight" {
        return Some("output.weight".to_string());
    }

    // Skip rotary embedding caches — these are computed at runtime.
    if hf_name.contains("rotary_emb") || hf_name.ends_with(".inv_freq") {
        return None;
    }

    // --- Per-layer tensors ---
    // Pattern: model.layers.<N>.<sub_path>
    let rest = hf_name.strip_prefix("model.layers.")?;
    let dot = rest.find('.')?;
    let layer_idx = rest[..dot].parse::<u32>().ok()?;
    let sub = &rest[dot + 1..];

    let gguf_sub = map_sublayer(sub)?;
    Some(format!("blk.{}.{}", layer_idx, gguf_sub))
}

/// Map the sub-layer portion of a HuggingFace tensor name to GGUF.
fn map_sublayer(sub: &str) -> Option<&'static str> {
    match sub {
        // Self-attention
        "self_attn.q_proj.weight" => Some("attn_q.weight"),
        "self_attn.q_proj.bias" => Some("attn_q.bias"),
        "self_attn.k_proj.weight" => Some("attn_k.weight"),
        "self_attn.k_proj.bias" => Some("attn_k.bias"),
        "self_attn.v_proj.weight" => Some("attn_v.weight"),
        "self_attn.v_proj.bias" => Some("attn_v.bias"),
        "self_attn.o_proj.weight" => Some("attn_output.weight"),
        "self_attn.o_proj.bias" => Some("attn_output.bias"),
        // Qwen attention (identical sublayer names in Qwen2/3)
        "attn.q_proj.weight" => Some("attn_q.weight"),
        "attn.k_proj.weight" => Some("attn_k.weight"),
        "attn.v_proj.weight" => Some("attn_v.weight"),
        "attn.o_proj.weight" => Some("attn_output.weight"),

        // MLP (SwiGLU / SiLU gating used in Llama/Qwen/Mistral)
        "mlp.gate_proj.weight" => Some("ffn_gate.weight"),
        "mlp.up_proj.weight" => Some("ffn_up.weight"),
        "mlp.down_proj.weight" => Some("ffn_down.weight"),

        // Layer norms
        "input_layernorm.weight" => Some("attn_norm.weight"),
        "post_attention_layernorm.weight" => Some("ffn_norm.weight"),

        // Q-norms (Qwen3 specific)
        "self_attn.q_norm.weight" => Some("attn_q_norm.weight"),
        "self_attn.k_norm.weight" => Some("attn_k_norm.weight"),

        // Skip positions cached in some checkpoints
        _ if sub.contains("rotary_emb") => None,

        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arch_detection() {
        assert_eq!(Architecture::from_model_type("llama"), Architecture::Llama);
        assert_eq!(
            Architecture::from_model_type("LlamaForCausalLM"),
            Architecture::Llama
        );
        assert_eq!(Architecture::from_model_type("qwen3"), Architecture::Qwen);
        assert_eq!(
            Architecture::from_model_type("mistral"),
            Architecture::Mistral
        );
        assert_eq!(Architecture::from_model_type("gpt2"), Architecture::Unknown);
    }

    #[test]
    fn test_global_tensors() {
        let arch = Architecture::Llama;
        assert_eq!(
            map_tensor_name("model.embed_tokens.weight", arch),
            Some("token_embd.weight".to_string())
        );
        assert_eq!(
            map_tensor_name("model.norm.weight", arch),
            Some("output_norm.weight".to_string())
        );
        assert_eq!(
            map_tensor_name("lm_head.weight", arch),
            Some("output.weight".to_string())
        );
    }

    #[test]
    fn test_layer_attention_tensors() {
        let arch = Architecture::Llama;
        assert_eq!(
            map_tensor_name("model.layers.0.self_attn.q_proj.weight", arch),
            Some("blk.0.attn_q.weight".to_string())
        );
        assert_eq!(
            map_tensor_name("model.layers.5.self_attn.k_proj.weight", arch),
            Some("blk.5.attn_k.weight".to_string())
        );
        assert_eq!(
            map_tensor_name("model.layers.11.self_attn.o_proj.weight", arch),
            Some("blk.11.attn_output.weight".to_string())
        );
    }

    #[test]
    fn test_layer_mlp_tensors() {
        let arch = Architecture::Qwen;
        assert_eq!(
            map_tensor_name("model.layers.3.mlp.gate_proj.weight", arch),
            Some("blk.3.ffn_gate.weight".to_string())
        );
        assert_eq!(
            map_tensor_name("model.layers.3.mlp.up_proj.weight", arch),
            Some("blk.3.ffn_up.weight".to_string())
        );
        assert_eq!(
            map_tensor_name("model.layers.3.mlp.down_proj.weight", arch),
            Some("blk.3.ffn_down.weight".to_string())
        );
    }

    #[test]
    fn test_layer_norm_tensors() {
        let arch = Architecture::Llama;
        assert_eq!(
            map_tensor_name("model.layers.0.input_layernorm.weight", arch),
            Some("blk.0.attn_norm.weight".to_string())
        );
        assert_eq!(
            map_tensor_name("model.layers.0.post_attention_layernorm.weight", arch),
            Some("blk.0.ffn_norm.weight".to_string())
        );
    }

    #[test]
    fn test_skip_rotary_emb() {
        let arch = Architecture::Llama;
        assert_eq!(map_tensor_name("model.rotary_emb.inv_freq", arch), None);
        assert_eq!(
            map_tensor_name("model.layers.0.self_attn.rotary_emb.inv_freq", arch),
            None
        );
    }

    #[test]
    fn test_unknown_tensor_is_skipped() {
        let arch = Architecture::Llama;
        assert_eq!(
            map_tensor_name("model.layers.0.unknown_layer.weight", arch),
            None
        );
    }

    #[test]
    fn test_gguf_tag() {
        assert_eq!(Architecture::Llama.gguf_tag("llama").unwrap(), "llama");
        assert_eq!(Architecture::Qwen.gguf_tag("qwen3").unwrap(), "qwen2");
        assert_eq!(Architecture::Mistral.gguf_tag("mistral").unwrap(), "llama");
    }

    #[test]
    fn test_unknown_architecture_errors() {
        let err = Architecture::Unknown
            .gguf_tag("gpt2")
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "Unsupported architecture: 'gpt2'. Supported: llama, qwen3, mistral"
        );
    }
}
