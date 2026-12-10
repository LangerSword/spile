//! Loading a llama-family GGUF into tensors, and running its forward pass.

use std::cell::RefCell;
use std::sync::Arc;
use std::time::Instant;

use memmap2::Mmap;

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
    /// Routed experts per layer, 0 for a dense model.
    pub n_experts: usize,
    /// Experts a token is routed to.
    pub n_experts_used: usize,
    /// Per-expert feed-forward width.
    pub ffn_expert: usize,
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
        let ffn = u32_key("llama.feed_forward_length")? as usize;
        let n_experts = opt_u32("llama.expert_count").map(|v| v as usize).unwrap_or(0);
        Ok(Self {
            n_layers,
            hidden,
            n_heads,
            n_kv_heads: opt_u32("llama.attention.head_count_kv").map(|v| v as usize).unwrap_or(n_heads),
            head_dim,
            rope_dim: opt_u32("llama.rope.dimension_count").map(|v| v as usize).unwrap_or(head_dim),
            ffn,
            n_experts,
            n_experts_used: opt_u32("llama.expert_used_count").map(|v| v as usize).unwrap_or(0),
            ffn_expert: opt_u32("llama.expert_feed_forward_length").map(|v| v as usize).unwrap_or(ffn),
            eps: f32_key("llama.attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            theta: f32_key("llama.rope.freq_base").unwrap_or(10_000.0),
            vocab,
            ctx: opt_u32("llama.context_length").map(|v| v as usize).unwrap_or(4096),
        })
    }
}

/// The routed-expert half of a block.
struct MoeLayer {
    router: Qt,
    /// Stacked experts; expert `e` owns rows `e * ffn_expert ..`.
    w_gate_exps: Qt,
    w_up_exps: Qt,
    w_down_exps: Qt,
    n_expert: usize,
    n_used: usize,
    ffn_expert: usize,
    /// An always-on shared expert, added on top of the routed ones.
    shared: Option<(Qt, Qt, Qt)>,
}

/// The feed-forward half of a block: one dense MLP or a routed MoE.
enum Mlp {
    Dense {
        w_gate: Qt,
        w_up: Qt,
        w_down: Qt,
    },
    Moe(Box<MoeLayer>),
}

/// One transformer block, weights kept quantized.
struct Layer {
    attn_norm: Vec<f32>,
    wq: Qt,
    wk: Qt,
    wv: Qt,
    wo: Qt,
    ffn_norm: Vec<f32>,
    mlp: Mlp,
}

pub struct Model {
    pub cfg: ModelConfig,
    token_embd: Qt,
    output_norm: Vec<f32>,
    /// The lm head; the token embedding transposed when the file ties them.
    output: Qt,
    layers: Vec<Layer>,
}

/// Per-layer key/value history for one sequence.
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
    ctx: usize,
    row: usize,
}

impl KvCache {
    pub fn new(cfg: &ModelConfig) -> Self {
        Self::with_ctx(cfg, cfg.ctx)
    }

    pub fn with_ctx(cfg: &ModelConfig, ctx: usize) -> Self {
        let row = cfg.n_kv_heads * cfg.head_dim;
        Self {
            k: vec![vec![0.0; ctx * row]; cfg.n_layers],
            v: vec![vec![0.0; ctx * row]; cfg.n_layers],
            len: 0,
            ctx,
            row,
        }
    }

    pub fn capacity(&self) -> usize {
        self.ctx
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Where a loader reads tensor bytes from: a copied buffer or a shared mapping.
#[derive(Clone)]
enum Source {
    Copy,
    Mapped(Arc<Mmap>),
}

fn load_qt(src: &Source, g: &Gguf, name: &str) -> Result<Qt, ModelError> {
    let info = g.tensor(name).ok_or(ModelError::Missing("a model tensor"))?;
    // 2D is a plain matrix; 3D stacks one matrix per expert along the row axis.
    let (rows, cols) = match info.dims.as_slice() {
        [cols, rows] => (*rows as usize, *cols as usize),
        [cols, rows, extra] => ((*rows * *extra) as usize, *cols as usize),
        _ => return Err(ModelError::BadShape { name: name.to_string() }),
    };
    let qt = match src {
        Source::Copy => {
            let data = g.tensor_data(name).ok_or_else(|| ModelError::BadShape { name: name.to_string() })?;
            Qt::from_parts(info.ty, rows, cols, data.to_vec())
        }
        Source::Mapped(map) => {
            let (start, _) = g.tensor_location(name).ok_or_else(|| ModelError::BadShape { name: name.to_string() })?;
            Qt::from_mapped(info.ty, rows, cols, map.clone(), start)
        }
    };
    qt.ok_or_else(|| ModelError::BadShape { name: name.to_string() })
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

/// Per-phase time, in milliseconds, accumulated while profiling is on.
#[derive(Debug, Default, Clone, Copy)]
pub struct Profile {
    pub embed: f64,
    pub attn_proj: f64,
    pub attn_core: f64,
    pub attn_out: f64,
    pub ffn_norm: f64,
    pub ffn_router: f64,
    pub ffn_experts: f64,
    pub head: f64,
}

thread_local! {
    static PROFILE: RefCell<Option<Profile>> = const { RefCell::new(None) };
}

/// Start accumulating a `Profile` on this thread.
pub fn profile_start() {
    PROFILE.with(|p| *p.borrow_mut() = Some(Profile::default()));
}

/// Take the accumulated profile, ending collection.
pub fn profile_take() -> Option<Profile> {
    PROFILE.with(|p| p.borrow_mut().take())
}

fn profile_add(f: impl FnOnce(&mut Profile)) {
    PROFILE.with(|p| {
        if let Some(profile) = p.borrow_mut().as_mut() {
            f(profile)
        }
    });
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

impl Model {
    /// Load every tensor into memory.
    pub fn load(g: &Gguf) -> Result<Self, ModelError> {
        Self::load_from(&Source::Copy, g)
    }

    /// Load with the tensors read straight from a mapped file: nothing is copied,
    /// pages are read on demand and can be evicted, so the model may exceed RAM.
    pub fn load_mapped(g: &Gguf, map: Arc<Mmap>) -> Result<Self, ModelError> {
        Self::load_from(&Source::Mapped(map), g)
    }

    fn load_from(src: &Source, g: &Gguf) -> Result<Self, ModelError> {
        let cfg = ModelConfig::from_gguf(g)?;
        let token_embd = load_qt(src, g, "token_embd.weight")?;
        let output_norm = load_vec(g, "output_norm.weight")?;
        let output = if g.tensor("output.weight").is_some() {
            load_qt(src, g, "output.weight")?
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
            let mlp = if cfg.n_experts > 0 {
                let shared = if g.tensor(&p("ffn_gate_shexp.weight")).is_some() {
                    Some((
                        load_qt(src, g, &p("ffn_gate_shexp.weight"))?,
                        load_qt(src, g, &p("ffn_up_shexp.weight"))?,
                        load_qt(src, g, &p("ffn_down_shexp.weight"))?,
                    ))
                } else {
                    None
                };
                Mlp::Moe(Box::new(MoeLayer {
                    router: load_qt(src, g, &p("ffn_gate_inp.weight"))?,
                    w_gate_exps: load_qt(src, g, &p("ffn_gate_exps.weight"))?,
                    w_up_exps: load_qt(src, g, &p("ffn_up_exps.weight"))?,
                    w_down_exps: load_qt(src, g, &p("ffn_down_exps.weight"))?,
                    n_expert: cfg.n_experts,
                    n_used: cfg.n_experts_used,
                    ffn_expert: cfg.ffn_expert,
                    shared,
                }))
            } else {
                Mlp::Dense {
                    w_gate: load_qt(src, g, &p("ffn_gate.weight"))?,
                    w_up: load_qt(src, g, &p("ffn_up.weight"))?,
                    w_down: load_qt(src, g, &p("ffn_down.weight"))?,
                }
            };
            layers.push(Layer {
                attn_norm: load_vec(g, &p("attn_norm.weight"))?,
                wq: load_qt(src, g, &p("attn_q.weight"))?,
                wk: load_qt(src, g, &p("attn_k.weight"))?,
                wv: load_qt(src, g, &p("attn_v.weight"))?,
                wo: load_qt(src, g, &p("attn_output.weight"))?,
                ffn_norm: load_vec(g, &p("ffn_norm.weight"))?,
                mlp,
            });
        }

        Ok(Self { cfg, token_embd, output_norm, output, layers })
    }

    /// One token through the whole network; returns the vocab logits.
    pub fn forward(&self, token: u32, pos: usize, cache: &mut KvCache) -> Vec<f32> {
        assert!(pos < cache.capacity(), "position past the cache");
        assert_eq!(pos, cache.len, "the cache must hold exactly the previous positions");
        let c = &self.cfg;
        let mut h = vec![0.0f32; c.hidden];
        // Embedding row = one row of the token matrix.
        let t = Instant::now();
        self.token_embd.row(token as usize, &mut h);
        profile_add(|p| p.embed += ms(t));

        let rope = Rope { theta: c.theta, n_rot: c.rope_dim };
        let kv_row = cache.row;
        let mut x = vec![0.0f32; c.hidden];
        for (li, layer) in self.layers.iter().enumerate() {
            rmsnorm(&h, &layer.attn_norm, c.eps, &mut x);

            let mut q = vec![0.0f32; c.hidden];
            let mut k = vec![0.0f32; kv_row];
            let mut v = vec![0.0f32; kv_row];
            let t = Instant::now();
            layer.wq.matvec(&x, &mut q);
            layer.wk.matvec(&x, &mut k);
            layer.wv.matvec(&x, &mut v);

            rope.apply(&mut q, c.n_heads, c.head_dim, pos);
            rope.apply(&mut k, c.n_kv_heads, c.head_dim, pos);

            cache.k[li][pos * kv_row..(pos + 1) * kv_row].copy_from_slice(&k);
            cache.v[li][pos * kv_row..(pos + 1) * kv_row].copy_from_slice(&v);
            profile_add(|p| p.attn_proj += ms(t));

            let n_pos = pos + 1;
            let t = Instant::now();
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
            profile_add(|p| p.attn_core += ms(t));

            let t = Instant::now();
            let mut attn_out = vec![0.0f32; c.hidden];
            layer.wo.matvec(&attn, &mut attn_out);
            for (h_i, a) in h.iter_mut().zip(&attn_out) {
                *h_i += a;
            }
            profile_add(|p| p.attn_out += ms(t));

            let t = Instant::now();
            rmsnorm(&h, &layer.ffn_norm, c.eps, &mut x);
            profile_add(|p| p.ffn_norm += ms(t));
            let ffn_out = match &layer.mlp {
                Mlp::Dense { w_gate, w_up, w_down } => {
                    let t = Instant::now();
                    let mut gate = vec![0.0f32; c.ffn];
                    let mut up = vec![0.0f32; c.ffn];
                    w_gate.matvec(&x, &mut gate);
                    w_up.matvec(&x, &mut up);
                    for (g, u) in gate.iter_mut().zip(&up) {
                        *g = silu(*g) * u;
                    }
                    let mut out = vec![0.0f32; c.hidden];
                    w_down.matvec(&gate, &mut out);
                    profile_add(|p| p.ffn_experts += ms(t));
                    out
                }
                Mlp::Moe(m) => {
                    let MoeLayer { router, w_gate_exps, w_up_exps, w_down_exps, n_expert, n_used, ffn_expert, shared } = &**m;
                    let t = Instant::now();
                    let mut probs = vec![0.0f32; *n_expert];
                    router.matvec(&x, &mut probs);
                    softmax(&mut probs);
                    let mut order: Vec<usize> = (0..*n_expert).collect();
                    order.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
                    let picked = &order[..*n_used];
                    // llama.cpp renormalizes the top-k weights by default.
                    let total: f32 = picked.iter().map(|&e| probs[e]).sum();
                    profile_add(|p| p.ffn_router += ms(t));
                    let t = Instant::now();
                    let mut out = vec![0.0f32; c.hidden];
                    let mut gate = vec![0.0f32; *ffn_expert];
                    let mut up = vec![0.0f32; *ffn_expert];
                    let mut down = vec![0.0f32; c.hidden];
                    for &e in picked {
                        let w = probs[e] / total;
                        w_gate_exps.matvec_rows(e * ffn_expert, &x, &mut gate);
                        w_up_exps.matvec_rows(e * ffn_expert, &x, &mut up);
                        for (g, u) in gate.iter_mut().zip(&up) {
                            *g = silu(*g) * u;
                        }
                        w_down_exps.matvec_rows(e * c.hidden, &gate, &mut down);
                        for (o, d) in out.iter_mut().zip(&down) {
                            *o += w * d;
                        }
                    }
                    if let Some((sg, su, sd)) = shared {
                        let mut gate = vec![0.0f32; c.ffn];
                        let mut up = vec![0.0f32; c.ffn];
                        sg.matvec(&x, &mut gate);
                        su.matvec(&x, &mut up);
                        for (g, u) in gate.iter_mut().zip(&up) {
                            *g = silu(*g) * u;
                        }
                        let mut out_sh = vec![0.0f32; c.hidden];
                        sd.matvec(&gate, &mut out_sh);
                        for (o, s) in out.iter_mut().zip(&out_sh) {
                            *o += s;
                        }
                    }
                    profile_add(|p| p.ffn_experts += ms(t));
                    out
                }
            };
            for (h_i, f) in h.iter_mut().zip(&ffn_out) {
                *h_i += f;
            }
        }
        cache.len += 1;

        let t = Instant::now();
        let mut normed = vec![0.0f32; c.hidden];
        rmsnorm(&h, &self.output_norm, c.eps, &mut normed);
        let mut logits = vec![0.0f32; c.vocab];
        self.output.matvec(&normed, &mut logits);
        profile_add(|p| p.head += ms(t));
        logits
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
