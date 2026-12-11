//! Gated DeltaNet for the 30 recurrent Qwen4 blocks: causal conv1d, the
//! delta-rule recurrence with a fixed-size state, and the output gate.
//!
//! One token through a block:
//!
//! 1. `attn_qkv_gate` projects the hidden vector into `[q | k | v | gate]`.
//! 2. A causal depthwise conv1d (kernel `ssm_conv`) over `[q | k | v]`, with the
//!    block's conv history as left context, followed by SiLU.
//! 3. `q` and `k` are L2-normalized per key head; `q` is then scaled by
//!    `head_dim^-0.5`.
//! 4. `ssm_beta_alpha` gives `beta = sigmoid(.)` and `alpha`; a value head's
//!    decay is `exp(ssm_a * softplus(alpha + ssm_dt))`.
//! 5. The delta rule decays each value head's `[head_dim, head_dim]` state,
//!    writes the error of the new value against what the state already
//!    predicts, and reads the output back out of the updated state.
//! 6. A gated RMS norm (`ssm_norm`, gated by `silu(gate)`) and `ssm_out` take
//!    the value-width output back to the hidden size.
//!
//! Two layout conventions matter here:
//!
//! - V heads are stored *tiled*: value head `h` belongs to key head
//!   `h % n_k_heads`. The HF checkpoint groups V heads by K head, and the
//!   converter reorders them so ggml can broadcast instead of
//!   repeat-interleaving.
//! - The delta state keeps `S[k][v]` transposed (`[v][k]`), so each value row -
//!   the unit both the update and the read touch - is contiguous.

use crate::ops::silu;
use crate::qwen4::{LinearAttn, Qwen4Config};
use rayon::prelude::*;

/// The shapes of one DeltaNet block, all derived from the config.
#[derive(Debug, Clone, Copy)]
struct Dims {
    hidden: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    /// Width of one key head and of one value head (`ssm_state`).
    head_dim: usize,
    key_dim: usize,
    value_dim: usize,
    conv_dim: usize,
    conv_k: usize,
}

impl Dims {
    fn of(cfg: &Qwen4Config) -> Self {
        let head_dim = cfg.ssm_state;
        let n_k_heads = cfg.ssm_groups;
        let key_dim = n_k_heads * head_dim;
        Self {
            hidden: cfg.hidden,
            n_k_heads,
            n_v_heads: cfg.ssm_dt_rank,
            head_dim,
            key_dim,
            value_dim: cfg.ssm_inner,
            conv_dim: 2 * key_dim + cfg.ssm_inner,
            conv_k: cfg.ssm_conv,
        }
    }
}

/// The recurrent state of one DeltaNet block, carried from token to token:
/// the conv history plus the delta-rule matrix.
#[derive(Clone, Debug)]
pub struct DeltaState {
    layer: usize,
    /// Conv history per channel, oldest first: `conv[c * (conv_k - 1) + t]` is
    /// channel `c`'s input `t + 1` steps back. The reference cache keeps
    /// `conv_k` entries, but the oldest one never reaches the conv output
    /// (which is truncated to the current token), so only `conv_k - 1` is kept.
    conv: Vec<f32>,
    /// `s[h * head_dim * head_dim + v * head_dim + k]` is `S[k][v]` of value
    /// head `h` - the key/value matrix stored transposed, so each value row is
    /// contiguous.
    s: Vec<f32>,
}

impl DeltaState {
    /// A zeroed state for block `layer`: empty conv history, zero delta matrix
    /// (the start of a sequence).
    pub fn new(cfg: &Qwen4Config, layer: usize) -> Self {
        let d = Dims::of(cfg);
        Self {
            layer,
            conv: vec![0.0; d.conv_dim * d.conv_k.saturating_sub(1)],
            s: vec![0.0; d.n_v_heads * d.head_dim * d.head_dim],
        }
    }

    /// The block this state belongs to.
    pub fn layer(&self) -> usize {
        self.layer
    }
}

/// One token through a Gated DeltaNet block. `x` is the block input (hidden
/// wide), the return value is the block output (hidden wide), and `st` carries
/// the conv history and the recurrent state across tokens.
pub fn forward(cfg: &Qwen4Config, w: &LinearAttn, x: &[f32], st: &mut DeltaState) -> Vec<f32> {
    let d = Dims::of(cfg);
    // The shapes the checkpoint promises: a mismatch is a bad load or a state
    // from another block, not a numerical surprise.
    assert_eq!(x.len(), d.hidden, "DeltaNet input has the wrong length");
    assert!(d.conv_k >= 1, "ssm conv kernel must be at least 1");
    assert!(
        d.n_k_heads > 0 && d.n_v_heads > 0 && d.head_dim > 0,
        "DeltaNet dimensions must be non-zero"
    );
    assert_eq!(
        cfg.ssm_inner,
        d.n_v_heads * d.head_dim,
        "ssm inner size is not value heads * head dim"
    );
    assert_eq!(w.qkv_gate.cols(), d.hidden);
    assert_eq!(w.qkv_gate.rows(), 2 * d.key_dim + 2 * d.value_dim);
    assert_eq!((w.conv1d.rows(), w.conv1d.cols()), (d.conv_dim, d.conv_k));
    assert_eq!(w.a.len(), d.n_v_heads);
    assert_eq!(
        (w.beta_alpha.rows(), w.beta_alpha.cols()),
        (2 * d.n_v_heads, d.hidden)
    );
    assert_eq!(w.dt_bias.len(), d.n_v_heads);
    assert_eq!(w.norm.len(), d.head_dim);
    assert_eq!((w.out.rows(), w.out.cols()), (d.hidden, d.value_dim));
    assert_eq!(
        st.conv.len(),
        d.conv_dim * (d.conv_k - 1),
        "conv state belongs to another block"
    );
    assert_eq!(
        st.s.len(),
        d.n_v_heads * d.head_dim * d.head_dim,
        "recurrent state belongs to another block"
    );

    // 1. Project: [q | k | v | gate] from one matmul.
    let mut qkvz = vec![0.0f32; 2 * d.key_dim + 2 * d.value_dim];
    w.qkv_gate.matvec(x, &mut qkvz);
    let (qkv, z) = qkvz.split_at(d.conv_dim);

    // 2. Causal depthwise conv over [q | k | v], then SiLU. Channel c has its
    //    own conv_k taps, oldest input first, and the state supplies the left
    //    context.
    let hist_len = d.conv_k - 1;
    let mut conv = vec![0.0f32; d.conv_dim];
    let mut taps = vec![0.0f32; d.conv_k];
    for (c, out) in conv.iter_mut().enumerate() {
        w.conv1d.row(c, &mut taps);
        let hist = &mut st.conv[c * hist_len..(c + 1) * hist_len];
        let mut acc = 0.0;
        for (tap, h) in taps.iter().zip(hist.iter()) {
            acc += tap * h;
        }
        acc += taps[hist_len] * qkv[c];
        if hist_len > 0 {
            hist.copy_within(1.., 0);
            hist[hist_len - 1] = qkv[c];
        }
        *out = silu(acc);
    }

    // 3. Split, L2-normalize q and k per key head, scale q by the head width.
    //    The reference's l2norm helper hardcodes eps = 1e-6 while the model's
    //    norm eps is a config value; they coincide on the Qwen4 checkpoint, and
    //    cfg.eps is the one honest source here.
    let (qk, v) = conv.split_at_mut(2 * d.key_dim);
    let (q, k) = qk.split_at_mut(d.key_dim);
    for h in 0..d.n_k_heads {
        l2_norm(&mut q[h * d.head_dim..(h + 1) * d.head_dim], cfg.eps);
        l2_norm(&mut k[h * d.head_dim..(h + 1) * d.head_dim], cfg.eps);
    }
    let q_scale = (d.head_dim as f32).sqrt().recip();
    for val in q.iter_mut() {
        *val *= q_scale;
    }

    // 4. beta from the first n_v_heads rows of ssm_beta_alpha, alpha from the
    //    second, then the per-head log decay.
    let mut ba = vec![0.0f32; 2 * d.n_v_heads];
    w.beta_alpha.matvec(x, &mut ba);
    let mut beta = vec![0.0f32; d.n_v_heads];
    let mut decay = vec![0.0f32; d.n_v_heads];
    for h in 0..d.n_v_heads {
        beta[h] = sigmoid(ba[h]);
        decay[h] = (w.a[h] * softplus(ba[d.n_v_heads + h] + w.dt_bias[h])).exp();
    }

    // 5. The delta rule, one value head at a time. Heads are independent
    //    (their own state slice, their own output slice), so they run in
    //    parallel.
    let mut out = vec![0.0f32; d.value_dim];
    let hd2 = d.head_dim * d.head_dim;
    st.s.par_chunks_mut(hd2)
        .zip(out.par_chunks_mut(d.head_dim))
        .enumerate()
        .for_each(|(h, (m, out_h))| {
            let kh = h % d.n_k_heads;
            let k_h = &k[kh * d.head_dim..(kh + 1) * d.head_dim];
            let q_h = &q[kh * d.head_dim..(kh + 1) * d.head_dim];
            let v_h = &v[h * d.head_dim..(h + 1) * d.head_dim];
            for s in m.iter_mut() {
                *s *= decay[h];
            }
            let beta_h = beta[h];
            for (j, (vj, o)) in v_h.iter().zip(out_h.iter_mut()).enumerate() {
                let row = &mut m[j * d.head_dim..(j + 1) * d.head_dim];
                // What the state already predicts for value j: S^T k.
                let mem: f32 = row.iter().zip(k_h).map(|(s, kk)| s * kk).sum();
                let delta = (vj - mem) * beta_h;
                for (s, kk) in row.iter_mut().zip(k_h) {
                    *s += delta * kk;
                }
                // Read the output out of the updated state: q^T S.
                *o = row.iter().zip(q_h).map(|(s, qq)| s * qq).sum();
            }
        });

    // 6. Gated RMS norm per value head, then back to the hidden size.
    //    The gate is a sigmoid, not a silu: Qwen4 is the one place the reference
    //    deviates from Qwen3.5's GDN here, and llama.cpp is the parity authority.
    for h in 0..d.n_v_heads {
        let o = &mut out[h * d.head_dim..(h + 1) * d.head_dim];
        let z_h = &z[h * d.head_dim..(h + 1) * d.head_dim];
        let mean_sq = o.iter().map(|val| val * val).sum::<f32>() / d.head_dim as f32;
        let inv = (mean_sq + cfg.eps).sqrt().recip();
        for ((val, zn), n) in o.iter_mut().zip(z_h).zip(w.norm.iter()) {
            *val = (*val * inv) * n * sigmoid(*zn);
        }
    }
    let mut y = vec![0.0f32; d.hidden];
    w.out.matvec(&out, &mut y);
    y
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `ln(1 + e^x)`, linear above 20 like torch's softplus so a large input cannot
/// overflow.
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// Scale `x` to unit L2 norm: `x / sqrt(sum(x^2) + eps)`, as the reference's
/// l2norm does.
fn l2_norm(x: &mut [f32], eps: f32) {
    let sum_sq: f32 = x.iter().map(|v| v * v).sum();
    let inv = (sum_sq + eps).sqrt().recip();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use crate::tensor::Qt;

    fn qt(rows: usize, cols: usize, data: &[f32]) -> Qt {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        Qt::from_parts(GgmlType::F32, rows, cols, bytes).unwrap()
    }

    /// `rows` x `cols` with the identity tiled down the rows: output r reads
    /// input r % cols.
    fn stacked_identity(rows: usize, cols: usize) -> Vec<f32> {
        let mut v = vec![0.0; rows * cols];
        for r in 0..rows {
            v[r * cols + r % cols] = 1.0;
        }
        v
    }

    /// A small but structurally complete config: 2 key heads, 4 value heads,
    /// head width 2, hidden 2. conv_dim = 16, conv_k = 4.
    fn cfg() -> Qwen4Config {
        Qwen4Config {
            n_layers: 2,
            hidden: 2,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 2,
            value_dim: 2,
            rope_dim: 2,
            rope_sections: vec![1, 1, 0, 0],
            theta: 10_000.0,
            eps: 1e-6,
            n_experts: 1,
            n_experts_used: 1,
            ffn_expert: 2,
            ffn_shared: 2,
            n_nextn: 0,
            ssm_conv: 4,
            ssm_state: 2,
            ssm_groups: 2,
            ssm_dt_rank: 4,
            ssm_inner: 8,
            recurrent: vec![true, true],
            full_attn_interval: 4,
            hc_count: 1,
            hc_lowrank: 2,
            indexer_heads: 1,
            indexer_key_dim: 2,
            indexer_top_k: 2,
            compress_ratios: vec![1, 1],
            ple_layers: vec![],
            ple_ngram: 1,
            ple_heads_per_ngram: 1,
            ple_conv: 1,
            ple_eos: 0,
            ple_embd: 2,
            ctx: 16,
            vocab: 4,
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            ple_layer_multipliers: Vec::new(),
        }
    }

    /// Plain f32 weights for `cfg()`: every projection is the identity (tiled),
    /// the conv only passes the current input, and the output sums each head.
    fn weights(cfg: &Qwen4Config) -> LinearAttn {
        let d = Dims::of(cfg);
        let mut conv = vec![0.0; d.conv_dim * d.conv_k];
        for c in 0..d.conv_dim {
            conv[c * d.conv_k + d.conv_k - 1] = 1.0;
        }
        let mut out = vec![0.0; d.hidden * d.value_dim];
        for h in 0..d.n_v_heads {
            for j in 0..d.head_dim {
                out[(j % d.hidden) * d.value_dim + h * d.head_dim + j] = 1.0;
            }
        }
        LinearAttn {
            qkv_gate: qt(
                2 * d.key_dim + 2 * d.value_dim,
                d.hidden,
                &stacked_identity(2 * d.key_dim + 2 * d.value_dim, d.hidden),
            ),
            conv1d: qt(d.conv_dim, d.conv_k, &conv),
            a: vec![-0.5, -0.25, -1.0, -2.0],
            beta_alpha: qt(
                2 * d.n_v_heads,
                d.hidden,
                &stacked_identity(2 * d.n_v_heads, d.hidden),
            ),
            dt_bias: vec![0.5, -0.5, 1.0, -1.0],
            norm: vec![1.0, 0.5],
            out: qt(d.hidden, d.value_dim, &out),
        }
    }

    #[test]
    #[cfg(feature = "gpu")]
    #[ignore = "requires Vulkan hardware"]
    fn vulkan_sequence_matches_cpu() {
        let (dev, queue) = crate::gpu::open().unwrap();
        for width in [2, 128] {
            let mut c = cfg();
            c.ssm_state = width;
            c.ssm_inner = 4 * width;
            let mut w = weights(&c);
            w.norm = vec![0.7; width];
            let rows = w.conv1d.rows();
            w.conv1d = qt(rows, 4, &[0.1, -0.2, 0.3, 1.0].repeat(rows));
            let mut gpu = crate::gpu::Delta::new(&c, &w, &dev, &queue).unwrap();
            let mut cpu = DeltaState::new(&c, 0);
            for i in 0..32 {
                let x = [(i as f32 * 0.7).sin(), 0.6];
                let a = forward(&c, &w, &x, &mut cpu);
                let b = gpu.run(&w, &x).unwrap();
                for (l, r) in a.iter().zip(b) {
                    assert!(
                        (l - r).abs() < 0.001 * (1. + l.abs()),
                        "{width} {i} {l} {r}"
                    );
                }
            }
        }
    }

    #[test]
    fn forward_is_hidden_wide_and_state_has_the_expected_size() {
        let cfg = cfg();
        let w = weights(&cfg);
        let mut st = DeltaState::new(&cfg, 1);
        assert_eq!(st.layer(), 1);
        assert_eq!(st.conv.len(), 16 * 3);
        assert_eq!(st.s.len(), 4 * 2 * 2);
        let y = forward(&cfg, &w, &[1.0, -0.5], &mut st);
        assert_eq!(y.len(), cfg.hidden);
        assert!(y.iter().all(|v| v.is_finite()), "{y:?}");
    }

    /// Two key heads, four value heads: value head `h` must read key head
    /// `h % n_k_heads` (tiled), not `h / 2` (grouped).
    ///
    /// The HF reference keeps V heads grouped (`repeat_interleave`, so value
    /// head `h` reads key head `h // n_v_per_k`), but the GGUF converter that
    /// produced the checkpoint permutes every V-indexed tensor into tiled
    /// order (`_LinearAttentionVReorderBase` in llama.cpp's conversion/qwen.py),
    /// and the fused gdn op indexes `k` by `v_head % n_k_heads`
    /// (ggml/src/ggml-cpu/ops.cpp). spile reads GGUF, so tiled is the layout it
    /// sees.
    ///
    /// Key head 0 is the only nonzero key, so only the value heads that read
    /// it may leave a nonzero state behind.
    #[test]
    fn value_heads_read_key_head_h_modulo_n_k() {
        let cfg = cfg(); // 2 key heads, 4 value heads, head width 2
        let d = Dims::of(&cfg);
        // Every qkv_gate row reads input 0: row r is [1, 0] for the rows set.
        let mut qkv = vec![0.0f32; (2 * d.key_dim + 2 * d.value_dim) * d.hidden];
        let mut set = |row: usize| qkv[row * d.hidden] = 1.0;
        // q and k: key head 0 reads input 0; key head 1 reads nothing.
        set(0);
        set(d.key_dim);
        // v: every value head writes into its first dimension.
        for h in 0..d.n_v_heads {
            set(2 * d.key_dim + h * d.head_dim);
        }
        for row in 2 * d.key_dim + d.value_dim..2 * d.key_dim + 2 * d.value_dim {
            set(row); // gate, it only scales the output
        }
        let mut conv = vec![0.0; d.conv_dim * d.conv_k];
        for c in 0..d.conv_dim {
            conv[c * d.conv_k + d.conv_k - 1] = 1.0; // pass the current input
        }
        let w = LinearAttn {
            qkv_gate: qt(2 * d.key_dim + 2 * d.value_dim, d.hidden, &qkv),
            conv1d: qt(d.conv_dim, d.conv_k, &conv),
            a: vec![0.0; d.n_v_heads], // unit decay
            beta_alpha: qt(
                2 * d.n_v_heads,
                d.hidden,
                &vec![0.0; 2 * d.n_v_heads * d.hidden],
            ),
            dt_bias: vec![0.0; d.n_v_heads],
            norm: vec![1.0; d.head_dim],
            out: qt(d.hidden, d.value_dim, &vec![0.0; d.hidden * d.value_dim]),
        };
        let mut st = DeltaState::new(&cfg, 0);
        forward(&cfg, &w, &[1.0, 1.0], &mut st);

        // The state starts at zero, beta = sigmoid(0) = 0.5 and decay = 1, so
        // each state is k_h (x) (0.5 v_h): exactly zero for a value head whose
        // key head is zero.
        let head = |h: usize| &st.s[h * d.head_dim * d.head_dim..(h + 1) * d.head_dim * d.head_dim];
        let seen: Vec<usize> = (0..d.n_v_heads).filter(|&h| head(h)[0] != 0.0).collect();
        assert_eq!(seen, vec![0, 2], "key head 0 serves value heads 0 and 2");
        // The two value heads of one key head see the identical key.
        assert_eq!(head(0), head(2));
        for h in [1usize, 3] {
            assert!(
                head(h).iter().all(|v| *v == 0.0),
                "value head {h} must not see key head 0"
            );
        }
    }

    #[test]
    fn the_state_evolves_deterministically() {
        let cfg = cfg();
        let w = weights(&cfg);
        let run = || {
            let mut st = DeltaState::new(&cfg, 0);
            let mut outs = Vec::new();
            for x in [[0.3f32, -0.7], [1.1, 0.2], [-0.4, 0.9]] {
                outs.push(forward(&cfg, &w, &x, &mut st));
            }
            (outs, st.s.clone(), st.conv.clone())
        };
        let (a, sa, ca) = run();
        let (b, sb, cb) = run();
        assert_eq!(a, b);
        assert_eq!(sa, sb);
        assert_eq!(ca, cb);
        // The state actually moved: three tokens in, it is not the initial one.
        assert_ne!(sa, vec![0.0; sa.len()]);
        assert_ne!(ca, vec![0.0; ca.len()]);
    }

    #[test]
    fn a_zero_input_with_unit_decay_leaves_the_state_untouched() {
        let cfg = cfg();
        let mut w = weights(&cfg);
        // ssm_a = 0 makes the decay exp(0 * softplus(..)) = 1.
        w.a = vec![0.0; 4];
        let mut st = DeltaState::new(&cfg, 0);
        st.s = (0..st.s.len()).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let before = st.s.clone();
        let y = forward(&cfg, &w, &[0.0, 0.0], &mut st);
        assert_eq!(st.s, before);
        assert_eq!(y, vec![0.0; cfg.hidden]);
    }

    #[test]
    fn a_zero_input_still_applies_the_decay() {
        let cfg = cfg();
        let mut w = weights(&cfg);
        w.a = vec![-1.0; 4];
        w.dt_bias = vec![0.0; 4];
        // softplus(0) = ln 2, so every head decays by exp(-ln 2) = 0.5.
        let mut st = DeltaState::new(&cfg, 0);
        st.s = vec![1.0; st.s.len()];
        forward(&cfg, &w, &[0.0, 0.0], &mut st);
        for v in &st.s {
            assert!((v - 0.5).abs() < 1e-6, "{v}");
        }
    }

    #[test]
    fn the_conv_history_keeps_the_last_three_inputs_per_channel() {
        let cfg = cfg();
        let w = weights(&cfg);
        let mut st = DeltaState::new(&cfg, 0);
        // The projection is the identity, so channel c saw x[c % hidden].
        let x1 = [0.5f32, -0.25];
        forward(&cfg, &w, &x1, &mut st);
        for c in 0..16 {
            assert_eq!(
                &st.conv[c * 3..c * 3 + 3],
                &[0.0, 0.0, x1[c % 2]],
                "channel {c}"
            );
        }
        let x2 = [0.75f32, 1.5];
        forward(&cfg, &w, &x2, &mut st);
        for c in 0..16 {
            assert_eq!(
                &st.conv[c * 3..c * 3 + 3],
                &[0.0, x1[c % 2], x2[c % 2]],
                "channel {c}"
            );
        }
    }

    #[test]
    fn a_token_after_a_prefix_differs_from_one_on_a_fresh_state() {
        let cfg = cfg();
        let w = weights(&cfg);
        let mut used = DeltaState::new(&cfg, 0);
        forward(&cfg, &w, &[0.4, -0.6], &mut used);
        let mut fresh = DeltaState::new(&cfg, 0);
        let x = [0.2f32, 0.3];
        assert_ne!(
            forward(&cfg, &w, &x, &mut used),
            forward(&cfg, &w, &x, &mut fresh)
        );
    }

    // -----------------------------------------------------------------------
    // Hand-computed cases: one key head, one value head, head width 2, hidden
    // 2, conv kernel 2, so every intermediate can be derived on paper.
    // -----------------------------------------------------------------------

    fn tiny_cfg() -> Qwen4Config {
        Qwen4Config {
            ssm_conv: 2,
            ssm_groups: 1,
            ssm_dt_rank: 1,
            ssm_inner: 2,
            ..cfg()
        }
    }

    /// q, k, v and the gate all read the input; the conv passes the current
    /// input; beta_alpha is zero (beta = 0.5, alpha = 0); the output is the
    /// identity.
    fn tiny_weights(cfg: &Qwen4Config) -> LinearAttn {
        let d = Dims::of(cfg);
        let mut conv = vec![0.0; d.conv_dim * d.conv_k];
        for c in 0..d.conv_dim {
            conv[c * d.conv_k + d.conv_k - 1] = 1.0;
        }
        let zero_ba = vec![0.0; 2 * d.n_v_heads * d.hidden];
        LinearAttn {
            qkv_gate: qt(
                2 * d.key_dim + 2 * d.value_dim,
                d.hidden,
                &stacked_identity(2 * d.key_dim + 2 * d.value_dim, d.hidden),
            ),
            conv1d: qt(d.conv_dim, d.conv_k, &conv),
            a: vec![-1.0],
            beta_alpha: qt(2 * d.n_v_heads, d.hidden, &zero_ba),
            dt_bias: vec![0.0],
            norm: vec![1.0, 1.0],
            out: qt(
                d.hidden,
                d.value_dim,
                &stacked_identity(d.value_dim, d.hidden),
            ),
        }
    }

    /// silu, written out rather than reused from `ops`.
    fn silu_ref(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// The output gate of the gated norm is a sigmoid (Qwen4 differs from
    /// Qwen3.5's GDN here).
    fn sigmoid_ref(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    #[test]
    fn matches_hand_computed_single_token_math() {
        let cfg = tiny_cfg();
        let w = tiny_weights(&cfg);
        let mut st = DeltaState::new(&cfg, 0);
        let x = [1.0f32, 2.0];
        let y = forward(&cfg, &w, &x, &mut st);

        // Conv passes the input, then SiLU: q = k = v = c.
        let c: Vec<f32> = x.iter().map(|&v| silu_ref(v)).collect();
        // q and k are L2-normalized per head; q is then scaled by 1/sqrt(2).
        let n = (c[0] * c[0] + c[1] * c[1]).sqrt();
        let u: Vec<f32> = c.iter().map(|v| v / n).collect();
        let q: Vec<f32> = u.iter().map(|v| v / 2f32.sqrt()).collect();
        // beta = sigmoid(0) = 0.5, decay = exp(-softplus(0)) = 0.5, S starts 0.
        let delta: Vec<f32> = c.iter().map(|v| 0.5 * v).collect();
        // S = k (x) delta, so S[i][j] = u[i] * delta[j] ...
        for j in 0..2 {
            for i in 0..2 {
                assert!(
                    (st.s[j * 2 + i] - u[i] * delta[j]).abs() < 1e-6,
                    "S[{i}][{j}]"
                );
            }
        }
        // ... and out[j] = sum_i S[i][j] q[i].
        let out: Vec<f32> = (0..2)
            .map(|j| (0..2).map(|i| u[i] * delta[j] * q[i]).sum::<f32>())
            .collect();
        // Gated RMS norm (weight 1, gate sigmoid(z) with z = x), identity ssm_out.
        let ms = (out[0] * out[0] + out[1] * out[1]) / 2.0;
        let inv = 1.0 / (ms + cfg.eps).sqrt();
        let expect: Vec<f32> = (0..2).map(|j| out[j] * inv * sigmoid_ref(x[j])).collect();
        for (g, e) in y.iter().zip(&expect) {
            assert!((g - e).abs() < 1e-5, "{g} != {e}");
        }
    }

    #[test]
    fn a_second_token_updates_the_state_additively() {
        let cfg = tiny_cfg();
        let mut w = tiny_weights(&cfg);
        w.a = vec![0.0]; // unit decay, so the update is the only change
        let x = [1.0f32, 2.0];
        let c: Vec<f32> = x.iter().map(|&v| silu_ref(v)).collect();
        let n = (c[0] * c[0] + c[1] * c[1]).sqrt();
        let u: Vec<f32> = c.iter().map(|v| v / n).collect();

        let mut st = DeltaState::new(&cfg, 0);
        forward(&cfg, &w, &x, &mut st);
        // Token 1: delta = 0.5 c, S = u (x) delta.
        let d1: Vec<f32> = c.iter().map(|v| 0.5 * v).collect();
        let y2 = forward(&cfg, &w, &x, &mut st);

        // Token 2: the state already predicts k^T S = delta_1, so
        // delta_2 = (c - delta_1) * 0.5 = 0.25 c, and S += u (x) delta_2.
        let d2: Vec<f32> = c.iter().map(|v| 0.25 * v).collect();
        for j in 0..2 {
            for i in 0..2 {
                let expect = u[i] * (d1[j] + d2[j]);
                assert!((st.s[j * 2 + i] - expect).abs() < 1e-6, "S[{i}][{j}]");
            }
        }
        // out_2[j] = (delta_1 + delta_2)[j] / sqrt(2), then the gated norm.
        let out2: Vec<f32> = (0..2).map(|j| (d1[j] + d2[j]) / 2f32.sqrt()).collect();
        let ms = (out2[0] * out2[0] + out2[1] * out2[1]) / 2.0;
        let inv = 1.0 / (ms + cfg.eps).sqrt();
        for j in 0..2 {
            let expect = out2[j] * inv * sigmoid_ref(x[j]);
            assert!(
                (y2[j] - expect).abs() < 1e-5,
                "y[{j}]: {} != {expect}",
                y2[j]
            );
        }
    }
}
