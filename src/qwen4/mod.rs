//! Qwen4 (qwen4exp): a hybrid linear/full-attention MoE with hyper-connections,
//! an n-gram embedding and a per-layer-token embedding, on top of the shared
//! GGUF, quantization and tensor layers.

use crate::gguf::Gguf;

pub mod attention;
pub mod block;
pub mod deltanet;
pub mod hc;
pub mod moe;
mod mtp;
pub mod ple;

#[derive(Debug)]
pub enum Qwen4Error {
    Missing(String),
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
    /// The token id the n-gram hash substitutes for a missing or cut-off
    /// predecessor (the reference's EOS stand-in).
    pub ple_eos: u32,
    /// Per-head hash-table offsets and slice sizes (from the checkpoint).
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,
    /// One odd multiplier per n-gram position.
    pub ple_layer_multipliers: Vec<i64>,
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
                "ple.eos_token_id" => "qwen4exp.ple.eos_token_id",
                "embedding_length_per_layer_input" => "qwen4exp.embedding_length_per_layer_input",
                "ple.head_offsets" => "qwen4exp.ple.head_offsets",
                "ple.head_vocab_sizes" => "qwen4exp.ple.head_vocab_sizes",
                "ple.layer_multipliers" => "qwen4exp.ple.layer_multipliers",
                _ => return Err(Qwen4Error::Missing("a known qwen4exp key".into())),
            })
        };
        let u32_of = |name: &'static str| -> Result<u32, Qwen4Error> {
            g.get(key(name)?)
                .and_then(|v| v.as_u32())
                .ok_or(Qwen4Error::Missing(key(name)?.into()))
        };
        let usize_of =
            |name: &'static str| -> Result<usize, Qwen4Error> { Ok(u32_of(name)? as usize) };
        let f32_of = |name: &'static str| -> Result<f32, Qwen4Error> {
            g.get(key(name)?)
                .and_then(|v| v.as_f32())
                .ok_or(Qwen4Error::Missing(key(name)?.into()))
        };
        let u32_arr = |name: &'static str| -> Result<Vec<u32>, Qwen4Error> {
            let arr = g
                .get(key(name)?)
                .and_then(|v| v.as_array())
                .ok_or(Qwen4Error::Missing(key(name)?.into()))?;
            // GGUFs store these as either u32 or u64 depending on the writer.
            arr.iter()
                .map(|v| {
                    v.as_u64()
                        .map(|x| x as u32)
                        .ok_or(Qwen4Error::Missing(key(name)?.into()))
                })
                .collect()
        };
        let i64_arr = |name: &'static str| -> Result<Vec<i64>, Qwen4Error> {
            let arr = g
                .get(key(name)?)
                .and_then(|v| v.as_array())
                .ok_or(Qwen4Error::Missing(key(name)?.into()))?;
            arr.iter()
                .map(|v| match v {
                    crate::gguf::Value::I64(x) => Some(*x),
                    crate::gguf::Value::I32(x) => Some(*x as i64),
                    other => other.as_u64().map(|x| x as i64),
                })
                .collect::<Option<Vec<i64>>>()
                .ok_or(Qwen4Error::Missing(key(name)?.into()))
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
            .ok_or(Qwen4Error::Missing(
                key("attention.recurrent_layers")?.into(),
            ))?;
        if recurrent.len() != n_layers {
            return Err(Qwen4Error::Missing(
                "one recurrent_layers flag per block".into(),
            ));
        }
        let vocab = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .ok_or(Qwen4Error::Missing("tokenizer.ggml.tokens".into()))?;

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
            // Optional: absent means no EOS stand-in (0), which is only right
            // for a file with no PLE at all.
            ple_eos: g
                .get(key("ple.eos_token_id")?)
                .and_then(|v| v.as_u32())
                .unwrap_or(0),
            ple_head_offsets: u32_arr("ple.head_offsets")?,
            ple_head_vocab_sizes: u32_arr("ple.head_vocab_sizes")?,
            ple_layer_multipliers: i64_arr("ple.layer_multipliers")?,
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

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

use crate::model::{load_qt, load_vec, Source};
use crate::tensor::Qt;

/// A full-attention block: GQA with partial rotary, plus the sparse indexer.
pub struct FullAttn {
    pub q: Qt,
    pub k: Qt,
    pub v: Qt,
    pub o: Qt,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub idx_q: Qt,
    pub idx_k: Qt,
    pub idx_q_norm: Vec<f32>,
    pub idx_k_norm: Vec<f32>,
}

/// A Gated DeltaNet block (the 30 recurrent layers).
pub struct LinearAttn {
    pub qkv_gate: Qt,
    pub conv1d: Qt,
    /// Per-head decay (a 1D tensor).
    pub a: Vec<f32>,
    pub beta_alpha: Qt,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
    pub out: Qt,
}

/// The routed + shared experts of one block.
pub struct Moe {
    pub gate_inp: Qt,
    /// Shared-expert router (a 1D vector).
    pub gate_inp_shexp: Vec<f32>,
    pub gate_exps: Qt,
    pub up_exps: Qt,
    pub down_exps: Qt,
    pub gate_sh: Qt,
    pub up_sh: Qt,
    pub down_sh: Qt,
}

/// One hyper-connection: a norm plus a low-rank up/down pair with an inject.
pub struct Hc {
    pub norm: Vec<f32>,
    pub up: Qt,
    pub down_inject: Qt,
}

pub struct Qwen4Layer {
    pub full: Option<FullAttn>,
    pub linear: Option<LinearAttn>,
    pub moe: Moe,
    pub hc_attn: Hc,
    pub hc_ffn: Hc,
}

/// The global PLE (per-layer-token embedding) tensors.
pub struct Ple {
    pub token_embd: Qt,
    pub key: Qt,
    pub value: Qt,
    pub conv1d: Qt,
    pub norm_conv: Vec<f32>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
}

/// The MTP (next-token prediction) head.
pub struct Nextn {
    pub eh_proj: Qt,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub hc_head_down: Qt,
    pub hc_head_norm: Vec<f32>,
    pub hc_head_up: Qt,
}

pub struct Qwen4Model {
    pub cfg: Qwen4Config,
    pub token_embd: Qt,
    pub output: Qt,
    pub output_hc: Hc,
    pub ple: Ple,
    pub nextn: Option<Nextn>,
    pub layers: Vec<Qwen4Layer>,
    /// Tensors in the file that no field claimed; empty for a complete map.
    pub unbound: Vec<String>,
}

impl Qwen4Model {
    /// Bind every tensor in the file by name. Reads through the mapping when
    /// one is given, so a 28 GB checkpoint never becomes resident.
    pub fn load(g: &Gguf, map: Option<std::sync::Arc<memmap2::Mmap>>) -> Result<Self, Qwen4Error> {
        let cfg = Qwen4Config::from_gguf(g)?;
        let src = match map {
            Some(m) => Source::Mapped(m),
            None => Source::Copy,
        };
        let mut bound: std::collections::HashSet<String> = Default::default();
        let qt =
            |name: &str, bound: &mut std::collections::HashSet<String>| -> Result<Qt, Qwen4Error> {
                let t = load_qt(&src, g, name).map_err(|_| Qwen4Error::Missing(name.into()))?;
                bound.insert(name.to_string());
                Ok(t)
            };
        let vec_w = |name: &str,
                     bound: &mut std::collections::HashSet<String>|
         -> Result<Vec<f32>, Qwen4Error> {
            let t = load_vec(g, name).map_err(|_| Qwen4Error::Missing(name.into()))?;
            bound.insert(name.to_string());
            Ok(t)
        };

        let token_embd = qt("token_embd.weight", &mut bound)?;
        let output = qt("output.weight", &mut bound)?;
        let output_hc = Hc {
            norm: vec_w("output_hc_norm.weight", &mut bound)?,
            up: qt("output_hc_up.weight", &mut bound)?,
            down_inject: qt("output_hc_down.weight", &mut bound)?,
        };
        let ple_layer =
            *cfg.ple_layers
                .first()
                .ok_or(Qwen4Error::Missing("qwen4exp.ple.layers".into()))? as usize;
        let pp = |s: &str| format!("blk.{ple_layer}.{s}");
        let ple = Ple {
            token_embd: qt("per_layer_token_embd.weight", &mut bound)?,
            key: qt(&pp("ple_key.weight"), &mut bound)?,
            value: qt(&pp("ple_value.weight"), &mut bound)?,
            conv1d: qt(&pp("ple_conv1d.weight"), &mut bound)?,
            norm_conv: vec_w(&pp("ple_norm_conv.weight"), &mut bound)?,
            norm_key: vec_w(&pp("ple_norm_key.weight"), &mut bound)?,
            norm_query: vec_w(&pp("ple_norm_query.weight"), &mut bound)?,
        };
        // The MTP head sits in the last block, named blk.<last>.nextn.*
        let np = |s: &str| format!("blk.{}.nextn.{s}", cfg.n_layers - 1);
        let nextn = if g.tensor(&np("eh_proj.weight")).is_some() {
            Some(Nextn {
                eh_proj: qt(&np("eh_proj.weight"), &mut bound)?,
                enorm: vec_w(&np("enorm.weight"), &mut bound)?,
                hnorm: vec_w(&np("hnorm.weight"), &mut bound)?,
                hc_head_down: qt(&np("hc_head_down.weight"), &mut bound)?,
                hc_head_norm: vec_w(&np("hc_head_norm.weight"), &mut bound)?,
                hc_head_up: qt(&np("hc_head_up.weight"), &mut bound)?,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            let full = if cfg.layer_kind(i) == LayerKind::Attention {
                Some(FullAttn {
                    q: qt(&p("attn_q.weight"), &mut bound)?,
                    k: qt(&p("attn_k.weight"), &mut bound)?,
                    v: qt(&p("attn_v.weight"), &mut bound)?,
                    o: qt(&p("attn_output.weight"), &mut bound)?,
                    q_norm: vec_w(&p("attn_q_norm.weight"), &mut bound)?,
                    k_norm: vec_w(&p("attn_k_norm.weight"), &mut bound)?,
                    idx_q: qt(&p("indexer.q_proj.weight"), &mut bound)?,
                    idx_k: qt(&p("indexer.k_proj.weight"), &mut bound)?,
                    idx_q_norm: vec_w(&p("indexer.q_norm.weight"), &mut bound)?,
                    idx_k_norm: vec_w(&p("indexer.k_norm.weight"), &mut bound)?,
                })
            } else {
                None
            };
            let linear = if cfg.layer_kind(i) == LayerKind::Recurrent {
                Some(LinearAttn {
                    qkv_gate: qt(&p("attn_qkv_gate.weight"), &mut bound)?,
                    conv1d: qt(&p("ssm_conv1d.weight"), &mut bound)?,
                    a: vec_w(&p("ssm_a"), &mut bound)?,
                    beta_alpha: qt(&p("ssm_beta_alpha.weight"), &mut bound)?,
                    dt_bias: vec_w(&p("ssm_dt.bias"), &mut bound)?,
                    norm: vec_w(&p("ssm_norm.weight"), &mut bound)?,
                    out: qt(&p("ssm_out.weight"), &mut bound)?,
                })
            } else {
                None
            };
            layers.push(Qwen4Layer {
                full,
                linear,
                moe: Moe {
                    gate_inp: qt(&p("ffn_gate_inp.weight"), &mut bound)?,
                    gate_inp_shexp: vec_w(&p("ffn_gate_inp_shexp.weight"), &mut bound)?,
                    gate_exps: qt(&p("ffn_gate_exps.weight"), &mut bound)?,
                    up_exps: qt(&p("ffn_up_exps.weight"), &mut bound)?,
                    down_exps: qt(&p("ffn_down_exps.weight"), &mut bound)?,
                    gate_sh: qt(&p("ffn_gate_shexp.weight"), &mut bound)?,
                    up_sh: qt(&p("ffn_up_shexp.weight"), &mut bound)?,
                    down_sh: qt(&p("ffn_down_shexp.weight"), &mut bound)?,
                },
                hc_attn: Hc {
                    norm: vec_w(&p("hc_attn_norm.weight"), &mut bound)?,
                    up: qt(&p("hc_attn_up.weight"), &mut bound)?,
                    down_inject: qt(&p("hc_attn_down_inject.weight"), &mut bound)?,
                },
                hc_ffn: Hc {
                    norm: vec_w(&p("hc_ffn_norm.weight"), &mut bound)?,
                    up: qt(&p("hc_ffn_up.weight"), &mut bound)?,
                    down_inject: qt(&p("hc_ffn_down_inject.weight"), &mut bound)?,
                },
            });
        }

        let unbound: Vec<String> = g
            .tensors()
            .iter()
            .map(|t| t.name.clone())
            .filter(|n| !bound.contains(n))
            .collect();
        Ok(Self {
            cfg,
            token_embd,
            output,
            output_hc,
            ple,
            nextn,
            layers,
            unbound,
        })
    }
}
