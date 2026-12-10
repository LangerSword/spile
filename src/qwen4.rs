//! Qwen4 (qwen4exp): a hybrid linear/full-attention MoE with hyper-connections,
//! an n-gram embedding and a per-layer-token embedding, on top of the shared
//! GGUF, quantization and tensor layers.

use crate::gguf::Gguf;

#[derive(Debug)]
pub enum Qwen4Error {
    Missing(&'static str),
}

impl std::fmt::Display for Qwen4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing(k) => write!(f, "qwen4 checkpoint is missing {k}"),
        }
    }
}

impl std::error::Error for Qwen4Error {}

/// What one block's attention half is: a Gated DeltaNet (recurrent) or full attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Recurrent,
    Attention,
}

/// The dimensions and hyperparameters the Qwen4 forward pass needs, read from
/// the `qwen4exp.*` metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Config {
    pub n_layers: usize,
    pub hidden: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    /// Full-attention key width per head (NOT hidden / n_heads).
    pub head_dim: usize,
    /// Full-attention value width per head.
    pub value_dim: usize,
    /// How many values of each head the rotary embedding rotates.
    pub rope_dim: usize,
    /// Rotary section layout: [low, high, low2, high2].
    pub rope_sections: Vec<u32>,
    pub theta: f32,
    pub eps: f32,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub ffn_expert: usize,
    pub ffn_shared: usize,
    pub n_nextn: usize,
    // Gated DeltaNet (the "ssm" keys)
    pub ssm_conv: usize,
    pub ssm_state: usize,
    pub ssm_groups: usize,
    pub ssm_dt_rank: usize,
    pub ssm_inner: usize,
    /// Per-block: true for a recurrent (linear-attention) block.
    pub recurrent: Vec<bool>,
    pub full_attn_interval: usize,
    // Hyper-connections
    pub hc_count: usize,
    pub hc_lowrank: usize,
    // Sparse attention indexer
    pub indexer_heads: usize,
    pub indexer_key_dim: usize,
    pub indexer_top_k: usize,
    pub compress_ratios: Vec<u32>,
    // n-gram / per-layer-token embedding
    pub ple_layers: Vec<u32>,
    pub ple_ngram: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv: usize,
    pub ple_embd: usize,
    pub ctx: usize,
    pub vocab: usize,
}

impl Qwen4Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self, Qwen4Error> {
        let key = |name: &'static str| -> Result<&'static str, Qwen4Error> {
            // The metadata names are static, so hand back a static string.
            Ok(match name {
                "block_count" => "qwen4exp.block_count",
                "context_length" => "qwen4exp.context_length",
                "embedding_length" => "qwen4exp.embedding_length",
                "attention.head_count" => "qwen4exp.attention.head_count",
                "attention.head_count_kv" => "qwen4exp.attention.head_count_kv",
                "attention.key_length" => "qwen4exp.attention.key_length",
                "attention.value_length" => "qwen4exp.attention.value_length",
                "rope.dimension_count" => "qwen4exp.rope.dimension_count",
                "rope.dimension_sections" => "qwen4exp.rope.dimension_sections",
                "rope.freq_base" => "qwen4exp.rope.freq_base",
                "attention.layer_norm_rms_epsilon" => "qwen4exp.attention.layer_norm_rms_epsilon",
                "expert_count" => "qwen4exp.expert_count",
                "expert_used_count" => "qwen4exp.expert_used_count",
                "expert_feed_forward_length" => "qwen4exp.expert_feed_forward_length",
                "expert_shared_feed_forward_length" => "qwen4exp.expert_shared_feed_forward_length",
                "nextn_predict_layers" => "qwen4exp.nextn_predict_layers",
                "ssm.conv_kernel" => "qwen4exp.ssm.conv_kernel",
                "ssm.state_size" => "qwen4exp.ssm.state_size",
                "ssm.group_count" => "qwen4exp.ssm.group_count",
                "ssm.time_step_rank" => "qwen4exp.ssm.time_step_rank",
                "ssm.inner_size" => "qwen4exp.ssm.inner_size",
                "attention.recurrent_layers" => "qwen4exp.attention.recurrent_layers",
                "full_attention_interval" => "qwen4exp.full_attention_interval",
                "hyper_connection.count" => "qwen4exp.hyper_connection.count",
                "hyper_connection.low_rank" => "qwen4exp.hyper_connection.low_rank",
                "attention.indexer.head_count" => "qwen4exp.attention.indexer.head_count",
                "attention.indexer.key_length" => "qwen4exp.attention.indexer.key_length",
                "attention.indexer.top_k" => "qwen4exp.attention.indexer.top_k",
                "attention.compress_ratios" => "qwen4exp.attention.compress_ratios",
                "ple.layers" => "qwen4exp.ple.layers",
                "ple.ngram_size" => "qwen4exp.ple.ngram_size",
                "ple.heads_per_ngram" => "qwen4exp.ple.heads_per_ngram",
                "ple.conv_kernel" => "qwen4exp.ple.conv_kernel",
                "embedding_length_per_layer_input" => "qwen4exp.embedding_length_per_layer_input",
                _ => return Err(Qwen4Error::Missing("a known qwen4exp key")),
            })
        };
        let u32_of = |name: &'static str| -> Result<u32, Qwen4Error> {
            g.get(key(name)?).and_then(|v| v.as_u32()).ok_or(Qwen4Error::Missing(key(name)?))
        };
        let usize_of = |name: &'static str| -> Result<usize, Qwen4Error> { Ok(u32_of(name)? as usize) };
        let f32_of = |name: &'static str| -> Result<f32, Qwen4Error> {
            g.get(key(name)?).and_then(|v| v.as_f32()).ok_or(Qwen4Error::Missing(key(name)?))
        };
        let u32_arr = |name: &'static str| -> Result<Vec<u32>, Qwen4Error> {
            g.get(key(name)?)
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_u32()).collect())
                .ok_or(Qwen4Error::Missing(key(name)?))
        };

        let n_layers = usize_of("block_count")?;
        let recurrent: Vec<bool> = g
            .get(key("attention.recurrent_layers")?)
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .map(|v| matches!(v, crate::gguf::Value::Bool(true)))
                    .collect()
            })
            .ok_or(Qwen4Error::Missing(key("attention.recurrent_layers")?))?;
        if recurrent.len() != n_layers {
            return Err(Qwen4Error::Missing("one recurrent_layers flag per block"));
        }
        let vocab = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .ok_or(Qwen4Error::Missing("tokenizer.ggml.tokens"))?;

        Ok(Self {
            n_layers,
            hidden: usize_of("embedding_length")?,
            n_heads: usize_of("attention.head_count")?,
            n_kv_heads: usize_of("attention.head_count_kv")?,
            head_dim: usize_of("attention.key_length")?,
            value_dim: usize_of("attention.value_length")?,
            rope_dim: usize_of("rope.dimension_count")?,
            rope_sections: u32_arr("rope.dimension_sections")?,
            theta: f32_of("rope.freq_base")?,
            eps: f32_of("attention.layer_norm_rms_epsilon")?,
            n_experts: usize_of("expert_count")?,
            n_experts_used: usize_of("expert_used_count")?,
            ffn_expert: usize_of("expert_feed_forward_length")?,
            ffn_shared: usize_of("expert_shared_feed_forward_length")?,
            n_nextn: usize_of("nextn_predict_layers")?,
            ssm_conv: usize_of("ssm.conv_kernel")?,
            ssm_state: usize_of("ssm.state_size")?,
            ssm_groups: usize_of("ssm.group_count")?,
            ssm_dt_rank: usize_of("ssm.time_step_rank")?,
            ssm_inner: usize_of("ssm.inner_size")?,
            recurrent,
            full_attn_interval: usize_of("full_attention_interval")?,
            hc_count: usize_of("hyper_connection.count")?,
            hc_lowrank: usize_of("hyper_connection.low_rank")?,
            indexer_heads: usize_of("attention.indexer.head_count")?,
            indexer_key_dim: usize_of("attention.indexer.key_length")?,
            indexer_top_k: usize_of("attention.indexer.top_k")?,
            compress_ratios: u32_arr("attention.compress_ratios")?,
            ple_layers: u32_arr("ple.layers")?,
            ple_ngram: usize_of("ple.ngram_size")?,
            ple_heads_per_ngram: usize_of("ple.heads_per_ngram")?,
            ple_conv: usize_of("ple.conv_kernel")?,
            ple_embd: usize_of("embedding_length_per_layer_input")?,
            ctx: usize_of("context_length")?,
            vocab,
        })
    }

    /// The kind of attention in block `layer`.
    pub fn layer_kind(&self, layer: usize) -> LayerKind {
        if self.recurrent.get(layer).copied().unwrap_or(false) {
            LayerKind::Recurrent
        } else {
            LayerKind::Attention
        }
    }

    /// Number of full-attention blocks (the only ones that keep a growing KV cache).
    pub fn n_attention_layers(&self) -> usize {
        self.recurrent.iter().filter(|r| !**r).count()
    }
}
