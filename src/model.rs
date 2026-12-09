//! Loading a llama-family GGUF into tensors, and running its forward pass.

use crate::gguf::{Gguf, GgufError};
use crate::ops::{rmsnorm, silu, softmax, Rope};
use crate::quant::GgmlType;
use crate::tensor::Qt;

#[derive(Debug)]
pub enum ModelError {
    Gguf(GgufError),
    Missing(&'static str),
    BadShape { name: String },
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gguf(e) => write!(f, "{e}"),
            Self::Missing(key) => write!(f, "model is missing {key}"),
            Self::BadShape { name } => write!(f, "tensor {name} has an unexpected shape or type"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<GgufError> for ModelError {
    fn from(e: GgufError) -> Self {
        Self::Gguf(e)
    }
}

/// The dimensions and hyperparameters the forward pass needs.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub n_layers: usize,
    pub hidden: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// How many values of each head are rotated.
    pub rope_dim: usize,
    pub ffn: usize,
    pub eps: f32,
    pub theta: f32,
    pub vocab: usize,
    pub ctx: usize,
}

impl ModelConfig {
    /// Read the `llama.*` keys of an architecture "llama" GGUF.
    pub fn from_gguf(g: &Gguf) -> Result<Self, ModelError> {
        let u32_key = |key: &'static str| -> Result<u32, ModelError> {
            g.get(key).and_then(|v| v.as_u32()).ok_or(ModelError::Missing(key))
        };
        let opt_u32 = |key: &str| g.get(key).and_then(|v| v.as_u32());
        let f32_key = |key: &str| g.get(key).and_then(|v| v.as_f32());

        let hidden = u32_key("llama.embedding_length")? as usize;
        let n_heads = u32_key("llama.attention.head_count")? as usize;
        let n_layers = u32_key("llama.block_count")? as usize;
        let vocab = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .ok_or(ModelError::Missing("tokenizer.ggml.tokens"))?;
        if n_heads == 0 || !hidden.is_multiple_of(n_heads) {
            return Err(ModelError::BadShape { name: "attention head count".into() });
        }
        let head_dim = hidden / n_heads;
        Ok(Self {
            n_layers,
            hidden,
            n_heads,
            n_kv_heads: opt_u32("llama.attention.head_count_kv").map(|v| v as usize).unwrap_or(n_heads),
            head_dim,
            rope_dim: opt_u32("llama.rope.dimension_count").map(|v| v as usize).unwrap_or(head_dim),
            ffn: u32_key("llama.feed_forward_length")? as usize,
            eps: f32_key("llama.attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            theta: f32_key("llama.rope.freq_base").unwrap_or(10_000.0),
            vocab,
            ctx: opt_u32("llama.context_length").map(|v| v as usize).unwrap_or(4096),
        })
    }
}

/// One transformer block, weights kept quantized.
struct Layer {
    attn_norm: Vec<f32>,
    wq: Qt,
    wk: Qt,
    wv: Qt,
    wo: Qt,
    ffn_norm: Vec<f32>,
    w_gate: Qt,
    w_up: Qt,
    w_down: Qt,
}

pub struct Model {
    pub cfg: ModelConfig,
    token_embd: Qt,
    output_norm: Vec<f32>,
    /// The lm head; the token embedding transposed when the file ties them.
    output: Qt,
    layers: Vec<Layer>,
    /// Token pieces from the vocabulary, for detokenizing ids back to text.
    pieces: Vec<String>,
    piece_types: Vec<i32>,
}

/// Per-layer key/value history for one sequence.
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

impl KvCache {
    pub fn new(cfg: &ModelConfig) -> Self {
        let row = cfg.n_kv_heads * cfg.head_dim;
        Self {
            k: vec![vec![0.0; cfg.ctx * row]; cfg.n_layers],
            v: vec![vec![0.0; cfg.ctx * row]; cfg.n_layers],
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

fn load_qt(g: &Gguf, name: &str) -> Result<Qt, ModelError> {
    let info = g.tensor(name).ok_or(ModelError::Missing("a model tensor"))?;
    if info.dims.len() != 2 {
        return Err(ModelError::BadShape { name: name.to_string() });
    }
    let data = g.tensor_data(name).ok_or_else(|| ModelError::BadShape { name: name.to_string() })?;
    Qt::from_parts(info.ty, info.dims[1] as usize, info.dims[0] as usize, data.to_vec())
        .ok_or_else(|| ModelError::BadShape { name: name.to_string() })
}

/// A 1D tensor (a norm weight) as f32.
fn load_vec(g: &Gguf, name: &str) -> Result<Vec<f32>, ModelError> {
    let info = g.tensor(name).ok_or(ModelError::Missing("a norm tensor"))?;
    let n = info.n_elements();
    let data = g.tensor_data(name).ok_or_else(|| ModelError::BadShape { name: name.to_string() })?;
    let mut out = vec![0.0; n];
    crate::quant::dequantize(info.ty, data, &mut out).map_err(|_| ModelError::BadShape { name: name.to_string() })?;
    Ok(out)
}

impl Model {
    pub fn load(g: &Gguf) -> Result<Self, ModelError> {
        let cfg = ModelConfig::from_gguf(g)?;
        let token_embd = load_qt(g, "token_embd.weight")?;
        let output_norm = load_vec(g, "output_norm.weight")?;
        let output = if g.tensor("output.weight").is_some() {
            load_qt(g, "output.weight")?
        } else {
            // Tied embeddings: the lm head is the embedding matrix transposed.
            let d = g.tensor_data("token_embd.weight").ok_or(ModelError::Missing("token_embd.weight"))?;
            let info = g.tensor("token_embd.weight").unwrap();
            let mut rows = Vec::with_capacity(cfg.hidden * cfg.vocab * 4);
            let mut deq = vec![0.0f32; cfg.vocab * cfg.hidden];
            crate::quant::dequantize(info.ty, d, &mut deq)
                .map_err(|_| ModelError::BadShape { name: "token_embd.weight".into() })?;
            for c in 0..cfg.hidden {
                for r in 0..cfg.vocab {
                    rows.extend_from_slice(&deq[r * cfg.hidden + c].to_le_bytes());
                }
            }
            Qt::from_parts(GgmlType::F32, cfg.hidden, cfg.vocab, rows)
                .ok_or(ModelError::BadShape { name: "token_embd.weight".into() })?
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            layers.push(Layer {
                attn_norm: load_vec(g, &p("attn_norm.weight"))?,
                wq: load_qt(g, &p("attn_q.weight"))?,
                wk: load_qt(g, &p("attn_k.weight"))?,
                wv: load_qt(g, &p("attn_v.weight"))?,
                wo: load_qt(g, &p("attn_output.weight"))?,
                ffn_norm: load_vec(g, &p("ffn_norm.weight"))?,
                w_gate: load_qt(g, &p("ffn_gate.weight"))?,
                w_up: load_qt(g, &p("ffn_up.weight"))?,
                w_down: load_qt(g, &p("ffn_down.weight"))?,
            });
        }

        let pieces = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_array())
            .unwrap_or_default()
            .into_iter()
            .map(str::to_string)
            .collect();
        let piece_types = g
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|v| match v { crate::gguf::Value::I32(t) => *t, _ => 1 }).collect())
            .unwrap_or_default();

        Ok(Self { cfg, token_embd, output_norm, output, layers, pieces, piece_types })
    }

    /// One token through the whole network; returns the vocab logits.
    pub fn forward(&self, token: u32, pos: usize, cache: &mut KvCache) -> Vec<f32> {
        assert!(pos < self.cfg.ctx, "position past the context");
        assert_eq!(pos, cache.len, "the cache must hold exactly the previous positions");
        let c = &self.cfg;
        let mut h = vec![0.0f32; c.hidden];
        // Embedding row = one row of the token matrix.
        self.token_embd.row(token as usize, &mut h);

        let rope = Rope { theta: c.theta, n_rot: c.rope_dim };
        let kv_row = c.n_kv_heads * c.head_dim;
        let mut x = vec![0.0f32; c.hidden];
        for (li, layer) in self.layers.iter().enumerate() {
            rmsnorm(&h, &layer.attn_norm, c.eps, &mut x);

            let mut q = vec![0.0f32; c.hidden];
            let mut k = vec![0.0f32; kv_row];
            let mut v = vec![0.0f32; kv_row];
            layer.wq.matvec(&x, &mut q);
            layer.wk.matvec(&x, &mut k);
            layer.wv.matvec(&x, &mut v);

            rope.apply(&mut q, c.n_heads, c.head_dim, pos);
            rope.apply(&mut k, c.n_kv_heads, c.head_dim, pos);

            cache.k[li][pos * kv_row..(pos + 1) * kv_row].copy_from_slice(&k);
            cache.v[li][pos * kv_row..(pos + 1) * kv_row].copy_from_slice(&v);

            let n_pos = pos + 1;
            let kv_group = c.n_heads / c.n_kv_heads;
            let mut attn = vec![0.0f32; c.hidden];
            let mut scores = vec![0.0f32; n_pos];
            for h_i in 0..c.n_heads {
                let kv_h = h_i / kv_group;
                let qh = &q[h_i * c.head_dim..(h_i + 1) * c.head_dim];
                for (t, s) in scores.iter_mut().enumerate() {
                    let kb = &cache.k[li][t * kv_row + kv_h * c.head_dim..t * kv_row + (kv_h + 1) * c.head_dim];
                    *s = qh.iter().zip(kb).map(|(a, b)| a * b).sum::<f32>()
                        / (c.head_dim as f32).sqrt();
                }
                softmax(&mut scores);
                let out = &mut attn[h_i * c.head_dim..(h_i + 1) * c.head_dim];
                for (t, &s) in scores.iter().enumerate() {
                    let vb = &cache.v[li][t * kv_row + kv_h * c.head_dim..t * kv_row + (kv_h + 1) * c.head_dim];
                    for (o, b) in out.iter_mut().zip(vb) {
                        *o += s * b;
                    }
                }
            }

            let mut attn_out = vec![0.0f32; c.hidden];
            layer.wo.matvec(&attn, &mut attn_out);
            for (h_i, a) in h.iter_mut().zip(&attn_out) {
                *h_i += a;
            }

            rmsnorm(&h, &layer.ffn_norm, c.eps, &mut x);
            let mut gate = vec![0.0f32; c.ffn];
            let mut up = vec![0.0f32; c.ffn];
            layer.w_gate.matvec(&x, &mut gate);
            layer.w_up.matvec(&x, &mut up);
            for (g, u) in gate.iter_mut().zip(&up) {
                *g = silu(*g) * u;
            }
            let mut ffn_out = vec![0.0f32; c.hidden];
            layer.w_down.matvec(&gate, &mut ffn_out);
            for (h_i, f) in h.iter_mut().zip(&ffn_out) {
                *h_i += f;
            }
        }
        cache.len += 1;

        let mut normed = vec![0.0f32; c.hidden];
        rmsnorm(&h, &self.output_norm, c.eps, &mut normed);
        let mut logits = vec![0.0f32; c.vocab];
        self.output.matvec(&normed, &mut logits);
        logits
    }

    /// The token text, for comparing generated ids against a reference decoder.
    pub fn token_text(&self, id: u32) -> Option<String> {
        let piece = self.pieces.get(id as usize)?;
        let ty = self.piece_types.get(id as usize).copied().unwrap_or(1);
        // token_type 6 is a byte token, written "<0xNN>".
        if ty == 6 {
            let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
            let byte = u8::from_str_radix(hex, 16).ok()?;
            return Some(String::from_utf8_lossy(&[byte]).into_owned());
        }
        Some(piece.replace('▁', " "))
    }

    /// Decode ids to text (the inverse of tokenization, without merging).
    pub fn decode(&self, ids: &[u32]) -> String {
        ids.iter().filter_map(|&id| self.token_text(id)).collect()
    }
}

/// Index of the largest value; the lowest index wins a tie, like llama.cpp.
pub fn argmax(xs: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in xs.iter().enumerate() {
        if v > xs[best] {
            best = i;
        }
    }
    best
}
