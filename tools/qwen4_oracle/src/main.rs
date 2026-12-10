//! Numerical oracle: rebuild a tiny Qwen4 model from `reference_dump.py`'s weights
//! and emit the same per-stage activations the transformers reference produced.
//!
//! Run from this directory after `reference_dump.py`:
//!
//! ```text
//! CARGO_TARGET_DIR=/tmp/spile-target-20 cargo run --offline --release -- data
//! ```
//!
//! Reads `data/{cfg.txt,weights.tsv,weights.bin,tokens.txt}` and writes
//! `data/rust_acts.txt` (`stage pos v0 v1 ...`, one line per stage and position).
//!
//! The forward here is `block::forward`'s orchestration replayed stage by stage so
//! every intermediate can be recorded: PLE delta, hyper-connection mix, the
//! attention/DeltaNet half, the MoE half. The final logits are also computed by
//! the real `block::forward` and recorded as `logits.block`, so the staged
//! replay is checked against the shipped code path.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use spile::qwen4::{
    attention, block, deltanet, hc, moe, ple, FullAttn, Hc, LayerKind, LinearAttn, Moe, Ple, Qwen4Config,
    Qwen4Layer, Qwen4Model,
};
use spile::quant::GgmlType;
use spile::tensor::Qt;

// ---------------------------------------------------------------------------
// Weights dumped by reference_dump.py
// ---------------------------------------------------------------------------

/// All tensors of the oracle model, flattened, plus where each one lives.
struct Weights {
    vals: Vec<f32>,
    /// name -> (element offset, rows, cols)
    index: HashMap<String, (usize, usize, usize)>,
}

impl Weights {
    fn load(dir: &Path) -> Self {
        let raw = fs::read(dir.join("weights.bin")).expect("data/weights.bin (run reference_dump.py)");
        assert!(raw.len() % 4 == 0, "weights.bin is not a whole number of f32");
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let text = fs::read_to_string(dir.join("weights.tsv")).expect("data/weights.tsv");
        let mut index = HashMap::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let f: Vec<&str> = line.split('\t').collect();
            assert_eq!(f.len(), 4, "weights.tsv row: {line}");
            index.insert(
                f[0].to_string(),
                (f[3].parse().unwrap(), f[1].parse().unwrap(), f[2].parse().unwrap()),
            );
        }
        Self { vals, index }
    }

    fn shape(&self, name: &str) -> (usize, usize, usize) {
        *self.index.get(name).unwrap_or_else(|| panic!("weights.tsv has no {name}"))
    }

    fn f32s(&self, name: &str) -> &[f32] {
        let (off, rows, cols) = self.shape(name);
        &self.vals[off..off + rows * cols]
    }

    fn vec(&self, name: &str) -> Vec<f32> {
        self.f32s(name).to_vec()
    }

    /// An F32 `Qt` over the dumped values.
    fn qt(&self, name: &str) -> Qt {
        let (off, rows, cols) = self.shape(name);
        let data: Vec<u8> = self.vals[off..off + rows * cols].iter().flat_map(|v| v.to_le_bytes()).collect();
        Qt::from_parts(GgmlType::F32, rows, cols, data).expect("dumped tensor is a whole F32 tensor")
    }
}

// ---------------------------------------------------------------------------
// cfg.txt: one `key = value` per line, values scalar or `[a, b, c]`
// ---------------------------------------------------------------------------

struct CfgText(HashMap<String, String>);

impl CfgText {
    fn load(path: &Path) -> Self {
        let text = fs::read_to_string(path).expect("data/cfg.txt");
        let mut map = HashMap::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let (k, v) = line.split_once('=').expect("cfg line without '='");
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
        Self(map)
    }

    fn raw(&self, k: &str) -> &str {
        self.0.get(k).unwrap_or_else(|| panic!("cfg.txt has no {k}"))
    }

    fn usize(&self, k: &str) -> usize {
        self.raw(k).parse().unwrap_or_else(|_| panic!("cfg {k} is not a usize"))
    }

    fn f32(&self, k: &str) -> f32 {
        self.raw(k).parse().unwrap_or_else(|_| panic!("cfg {k} is not an f32"))
    }

    fn list(&self, k: &str) -> Vec<i64> {
        self.raw(k)
            .trim_start_matches('[')
            .trim_end_matches(']')
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().unwrap_or_else(|_| panic!("cfg {k}: bad entry {s}")))
            .collect()
    }

    fn u32s(&self, k: &str) -> Vec<u32> {
        self.list(k).into_iter().map(|v| v as u32).collect()
    }
}

fn qwen4_config(c: &CfgText) -> Qwen4Config {
    Qwen4Config {
        n_layers: c.usize("n_layers"),
        hidden: c.usize("hidden"),
        n_heads: c.usize("n_heads"),
        n_kv_heads: c.usize("n_kv_heads"),
        head_dim: c.usize("head_dim"),
        value_dim: c.usize("value_dim"),
        rope_dim: c.usize("rope_dim"),
        rope_sections: c.u32s("rope_sections"),
        theta: c.f32("theta"),
        eps: c.f32("eps"),
        n_experts: c.usize("n_experts"),
        n_experts_used: c.usize("n_experts_used"),
        ffn_expert: c.usize("ffn_expert"),
        ffn_shared: c.usize("ffn_shared"),
        n_nextn: c.usize("n_nextn"),
        ssm_conv: c.usize("ssm_conv"),
        ssm_state: c.usize("ssm_state"),
        ssm_groups: c.usize("ssm_groups"),
        ssm_dt_rank: c.usize("ssm_dt_rank"),
        ssm_inner: c.usize("ssm_inner"),
        recurrent: c.list("recurrent").into_iter().map(|v| v != 0).collect(),
        full_attn_interval: c.usize("full_attn_interval"),
        hc_count: c.usize("hc_count"),
        hc_lowrank: c.usize("hc_lowrank"),
        indexer_heads: c.usize("indexer_heads"),
        indexer_key_dim: c.usize("indexer_key_dim"),
        indexer_top_k: c.usize("indexer_top_k"),
        compress_ratios: c.u32s("compress_ratios"),
        ple_layers: c.u32s("ple_layers"),
        ple_ngram: c.usize("ple_ngram"),
        ple_heads_per_ngram: c.usize("ple_heads_per_ngram"),
        ple_conv: c.usize("ple_conv"),
        ple_embd: c.usize("ple_embd"),
        ple_head_offsets: c.u32s("ple_head_offsets"),
        ple_head_vocab_sizes: c.u32s("ple_head_vocab_sizes"),
        ple_layer_multipliers: c.list("ple_layer_multipliers"),
        ctx: c.usize("ctx"),
        vocab: c.usize("vocab"),
    }
}

// ---------------------------------------------------------------------------
// Model assembly, field by field (the same structs Qwen4Model::load builds)
// ---------------------------------------------------------------------------

fn build_model(w: &Weights, cfg: &Qwen4Config) -> Qwen4Model {
    let hc_of = |p: &str, down: &str| Hc {
        norm: w.vec(&format!("{p}_norm.weight")),
        up: w.qt(&format!("{p}_up.weight")),
        down_inject: w.qt(down),
    };

    let layers = (0..cfg.n_layers)
        .map(|i| {
            let p = |s: &str| format!("blk.{i}.{s}");
            let (full, linear) = match cfg.layer_kind(i) {
                LayerKind::Attention => (
                    Some(FullAttn {
                        q: w.qt(&p("attn_q.weight")),
                        k: w.qt(&p("attn_k.weight")),
                        v: w.qt(&p("attn_v.weight")),
                        o: w.qt(&p("attn_output.weight")),
                        q_norm: w.vec(&p("attn_q_norm.weight")),
                        k_norm: w.vec(&p("attn_k_norm.weight")),
                        idx_q: w.qt(&p("indexer.q_proj.weight")),
                        idx_k: w.qt(&p("indexer.k_proj.weight")),
                        idx_q_norm: w.vec(&p("indexer.q_norm.weight")),
                        idx_k_norm: w.vec(&p("indexer.k_norm.weight")),
                    }),
                    None,
                ),
                LayerKind::Recurrent => (
                    None,
                    Some(LinearAttn {
                        qkv_gate: w.qt(&p("attn_qkv_gate.weight")),
                        conv1d: w.qt(&p("ssm_conv1d.weight")),
                        a: w.vec(&p("ssm_a")),
                        beta_alpha: w.qt(&p("ssm_beta_alpha.weight")),
                        dt_bias: w.vec(&p("ssm_dt.bias")),
                        norm: w.vec(&p("ssm_norm.weight")),
                        out: w.qt(&p("ssm_out.weight")),
                    }),
                ),
            };
            Qwen4Layer {
                full,
                linear,
                moe: Moe {
                    gate_inp: w.qt(&p("ffn_gate_inp.weight")),
                    gate_inp_shexp: w.vec(&p("ffn_gate_inp_shexp.weight")),
                    gate_exps: w.qt(&p("ffn_gate_exps.weight")),
                    up_exps: w.qt(&p("ffn_up_exps.weight")),
                    down_exps: w.qt(&p("ffn_down_exps.weight")),
                    gate_sh: w.qt(&p("ffn_gate_shexp.weight")),
                    up_sh: w.qt(&p("ffn_up_shexp.weight")),
                    down_sh: w.qt(&p("ffn_down_shexp.weight")),
                },
                hc_attn: hc_of(&p("hc_attn"), &p("hc_attn_down_inject.weight")),
                hc_ffn: hc_of(&p("hc_ffn"), &p("hc_ffn_down_inject.weight")),
            }
        })
        .collect();

    let ple_layer = *cfg.ple_layers.first().expect("a PLE layer") as usize;
    let pp = |s: &str| format!("blk.{ple_layer}.{s}");
    Qwen4Model {
        cfg: cfg.clone(),
        token_embd: w.qt("token_embd.weight"),
        output: w.qt("output.weight"),
        output_hc: hc_of("output_hc", "output_hc_down.weight"),
        ple: Ple {
            token_embd: w.qt("per_layer_token_embd.weight"),
            key: w.qt(&pp("ple_key.weight")),
            value: w.qt(&pp("ple_value.weight")),
            conv1d: w.qt(&pp("ple_conv1d.weight")),
            norm_conv: w.vec(&pp("ple_norm_conv.weight")),
            norm_key: w.vec(&pp("ple_norm_key.weight")),
            norm_query: w.vec(&pp("ple_norm_query.weight")),
        },
        nextn: None,
        layers,
        unbound: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Staged forward
// ---------------------------------------------------------------------------

/// One block's carry-over, the same split `block::LayerState` makes.
enum State {
    Recurrent(deltanet::DeltaState),
    Attention(attention::AttnCache),
}

#[derive(Default)]
struct Acts {
    lines: Vec<String>,
}

impl Acts {
    fn record(&mut self, stage: &str, pos: usize, vals: &[f32]) {
        let mut line = format!("{stage} {pos}");
        for v in vals {
            line.push(' ');
            line.push_str(&format!("{v}"));
        }
        self.lines.push(line);
    }

    fn write(&self, path: &Path) {
        fs::write(path, self.lines.join("\n") + "\n").expect("write rust_acts.txt");
    }
}

fn staged_forward(model: &Qwen4Model, tokens: &[u32], acts: &mut Acts) {
    let cfg = &model.cfg;
    let mut states: Vec<State> = (0..cfg.n_layers)
        .map(|i| match cfg.layer_kind(i) {
            LayerKind::Recurrent => State::Recurrent(deltanet::DeltaState::new(cfg, i)),
            LayerKind::Attention => State::Attention(attention::AttnCache::new(cfg, cfg.ctx)),
        })
        .collect();
    let window = cfg.ple_ngram.max(1);
    let mut history: Vec<u32> = Vec::new();
    let mut ple_conv = ple::PleConvState::new(cfg);

    for (pos, &token) in tokens.iter().enumerate() {
        if history.len() == window {
            history.remove(0);
        }
        history.push(token);

        let mut emb = vec![0.0f32; cfg.hidden];
        model.token_embd.row(token as usize, &mut emb);
        acts.record("emb", pos, &emb);
        let mut stream = vec![0.0f32; cfg.hc_count * cfg.hidden];
        for s in stream.chunks_exact_mut(cfg.hidden) {
            s.copy_from_slice(&emb);
        }

        for (i, layer) in model.layers.iter().enumerate() {
            let p = format!("blk{i}");
            if cfg.ple_layers.contains(&(i as u32)) {
                let delta = ple::forward(cfg, &model.ple, &history, &stream, pos, &mut ple_conv);
                acts.record(&format!("{p}.ple"), pos, &delta);
                for (s, d) in stream.iter_mut().zip(&delta) {
                    *s += d;
                }
            }
            acts.record(&format!("{p}.pre_attn"), pos, &stream);

            let xn = hc::mix(cfg, &layer.hc_attn, &stream);
            acts.record(&format!("{p}.mix_attn"), pos, &xn);
            let y = match (&mut states[i], cfg.layer_kind(i)) {
                (State::Attention(cache), LayerKind::Attention) => {
                    let w = layer.full.as_ref().expect("attention weights");
                    attention::forward(cfg, w, &xn, pos, cache)
                }
                (State::Recurrent(state), LayerKind::Recurrent) => {
                    let w = layer.linear.as_ref().expect("DeltaNet weights");
                    deltanet::forward(cfg, w, &xn, state)
                }
                _ => unreachable!("state and layer kind disagree"),
            };
            acts.record(&format!("{p}.attn"), pos, &y);
            stream = hc::apply(cfg, &layer.hc_attn, &stream, &y);
            acts.record(&format!("{p}.post_attn"), pos, &stream);

            let xn = hc::mix(cfg, &layer.hc_ffn, &stream);
            acts.record(&format!("{p}.mix_ffn"), pos, &xn);
            let y = moe::forward(cfg, &layer.moe, &xn);
            acts.record(&format!("{p}.moe"), pos, &y);
            stream = hc::apply(cfg, &layer.hc_ffn, &stream, &y);
            acts.record(&format!("{p}.post_ffn"), pos, &stream);
        }

        let x = hc::mix(cfg, &model.output_hc, &stream);
        acts.record("final.mix", pos, &x);
        let mut logits = vec![0.0f32; cfg.vocab];
        model.output.matvec(&x, &mut logits);
        acts.record("logits", pos, &logits);
    }
}

fn main() {
    let dir = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("data"));
    let w = Weights::load(&dir);
    let cfg = qwen4_config(&CfgText::load(&dir.join("cfg.txt")));
    let model = build_model(&w, &cfg);
    let tokens: Vec<u32> = fs::read_to_string(dir.join("tokens.txt"))
        .expect("data/tokens.txt")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse().unwrap())
        .collect();

    let mut acts = Acts::default();
    staged_forward(&model, &tokens, &mut acts);

    // The shipped code path over the same weights, for the staged replay to be
    // checked against.
    let mut st = block::ModelState::new(&model, model.cfg.ctx);
    for (pos, &token) in tokens.iter().enumerate() {
        let logits = block::forward(&model, token, pos, &mut st);
        acts.record("logits.block", pos, &logits);
    }

    acts.write(&dir.join("rust_acts.txt"));
    println!("wrote {} activation lines to {}", acts.lines.len(), dir.join("rust_acts.txt").display());
}
