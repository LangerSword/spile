//! Hyper-connections: the low-rank mix that carries a block's residual stream
//! through its attention and feed-forward sublayers.
//!
//! The reference is `Qwen4ExpTextGatedResidual` in transformers' qwen4_exp
//! modeling. Instead of one hidden-sized residual vector, a block keeps
//! `hc_count` parallel streams, laid out stream-major: stream `s` occupies
//! `[s * hidden, (s + 1) * hidden)`. One hyper-connection
//!
//! 1. RMS-normalizes every stream on its own (grouped by `hidden`, the
//!    reference's `group_size`), scaled by the `[hc_count * hidden]` gamma;
//! 2. mixes the normalized streams into the single hidden vector a sublayer
//!    reads: `mean_s(sigmoid(up(silu(down(x_s) / hc))) * x_s)`;
//! 3. scatters the sublayer output back into every stream:
//!    `stream_s + 2 * sigmoid(inject(x_s) / hc) * sublayer_out`.
//!
//! `down` and `inject` share one input, so the checkpoint merges them row-wise
//! into `Hc::down_inject`: the first `lowrank` rows are `down`, the last
//! `hc_count` rows are `inject`. The widths are read from the bound tensors,
//! never assumed.

use crate::ops::{rmsnorm, silu};
use crate::qwen4::{Hc, Qwen4Config};
use std::cell::RefCell;

/// Host-glue timers, gated by `SPILE_GLUE_PROFILE=1`.
///
/// Each slot accumulates wall time spent in one piece of host code that the
/// device arms cannot hide: the hyper-connection's norm/projection/mix-tail
/// work and the CPU attention block's stages. Reported per 410 hyper-connection
/// mixes (41 decoder layers per token), so one line is one token's worth.
pub(crate) mod glue {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;
    use std::time::Instant;

    /// Qwen4-35B-A3B: 41 decoder layers (one mix per hyper-connection site) and
    /// 10 full-attention layers. Only used to turn per-call means into ms/token.
    pub const LAYERS: u64 = 41;
    pub const ATTN_LAYERS: u64 = 10;

    pub const MIX_NORM: usize = 0;
    pub const MIX_DOWN: usize = 1;
    pub const MIX_UP: usize = 2;
    pub const MIX_TAIL: usize = 3;
    pub const APPLY_NORM: usize = 4;
    pub const APPLY_INJ: usize = 5;
    pub const APPLY_SCATTER: usize = 6;
    pub const ATTN_PROJ: usize = 7;
    pub const ATTN_NORM_ROPE: usize = 8;
    /// Cache append, indexer pool and the sparse block selection.
    pub const ATTN_IDX_WRITE: usize = 9;
    pub const ATTN_CORE: usize = 10;
    pub const ATTN_O: usize = 11;
    /// Used only by the CUDA attention path's glue timer.
    #[allow(dead_code)]
    pub const ATTN_ROPE_TABLE: usize = 12;
    pub const SLOTS: usize = 13;
    const NAMES: [&str; SLOTS] = [
        "mix_norm",
        "mix_down",
        "mix_up",
        "mix_tail",
        "apply_norm",
        "apply_inj",
        "apply_scatter",
        "attn_proj",
        "attn_norm_rope",
        "attn_idx_write",
        "attn_core",
        "attn_o",
        "attn_rope_table",
    ];

    pub static NS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
    pub static MIX_CALLS: AtomicU64 = AtomicU64::new(0);
    pub static ATTN_CALLS: AtomicU64 = AtomicU64::new(0);
    static ON: OnceLock<bool> = OnceLock::new();

    /// Whether the timers are live. Cached: one relaxed read per call site.
    #[inline]
    pub fn on() -> bool {
        *ON.get_or_init(|| std::env::var_os("SPILE_GLUE_PROFILE").is_some())
    }

    #[inline]
    pub fn add(slot: usize, since: Instant) {
        NS[slot].fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
    }

    /// Count one hyper-connection mix; every 410 print the running means.
    pub fn tick_mix() {
        let n = MIX_CALLS.fetch_add(1, Relaxed) + 1;
        if !n.is_multiple_of(LAYERS) {
            return;
        }
        let attn = ATTN_CALLS.load(Relaxed);
        let mut line = format!("glue tokens={} ", n / LAYERS);
        let mut per_mix_ms = 0.0f64;
        let mut per_apply_ms = 0.0f64;
        let mut per_attn_ms = 0.0f64;
        for (slot, name) in NAMES.iter().enumerate() {
            let ns = NS[slot].load(Relaxed) as f64;
            if ns == 0.0 {
                continue;
            }
            // `n` mixes and `n` applies run per token set, so the mean over both
            // call sites is `ns / (1e6 * n)` milliseconds per call.
            let per_call_ms = ns / 1e6 / n as f64;
            line.push_str(&format!("{name}={:.1}us/call ", per_call_ms * 1e3));
            match slot {
                MIX_NORM..=MIX_TAIL => per_mix_ms += per_call_ms,
                APPLY_NORM..=APPLY_SCATTER => per_apply_ms += per_call_ms,
                _ if attn > 0 => per_attn_ms += per_call_ms,
                _ => {}
            }
        }
        let hc_ms = (per_mix_ms + per_apply_ms) * LAYERS as f64;
        let attn_ms = per_attn_ms * ATTN_LAYERS as f64;
        eprintln!(
            "{line}| hc {hc_ms:.2} ms/token (mix {:.2} + apply {:.2}), attn {attn_ms:.2} ms/token",
            per_mix_ms * LAYERS as f64,
            per_apply_ms * LAYERS as f64
        );
    }
}

thread_local! {
    /// Reused projection scratch, so one mix does not allocate four vectors.
    static XN: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static LO: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static GATE: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static LOGITS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// The width of the flattened stream vector: `hc_count` hidden-sized streams.
fn hc_dim(cfg: &Qwen4Config) -> usize {
    cfg.hc_count * cfg.hidden
}

/// Logistic sigmoid, the gate the reference applies to both mix weights.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The low-rank width of the mix, read from the bound tensors.
///
/// `Hc::up` turns `lowrank` values into the whole stream and `down_inject`
/// holds the `lowrank` down rows followed by the `hc_count` inject rows, so the
/// two must agree with each other and with the stream width.
fn lowrank(cfg: &Qwen4Config, hc: &Hc) -> usize {
    let hc_count = cfg.hc_count;
    let dim = hc_dim(cfg);
    assert_eq!(
        hc.up.rows(),
        dim,
        "hc up must produce one value per stream element"
    );
    assert_eq!(
        hc.down_inject.cols(),
        dim,
        "hc down_inject must read the whole stream"
    );
    let lowrank = hc.up.cols();
    let rows = hc.down_inject.rows();
    // A block's tensor carries the down rows followed by the inject rows; the
    // output mixer has no inject (the reference's use_combine = false).
    assert!(
        rows == lowrank || rows == lowrank + hc_count,
        "hc down_inject rows must be lowrank or lowrank + hc_count, got {rows} for lowrank {lowrank}"
    );
    lowrank
}

/// The grouped RMS norm over the streams.
///
/// Each hidden-sized stream is normalized on its own, then scaled by its slice
/// of the gamma. A gamma of `hidden` values (rather than `hc_count * hidden`)
/// is shared by every stream.
fn norm_streams(cfg: &Qwen4Config, hc: &Hc, stream: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; hc_dim(cfg)];
    norm_streams_into(cfg, hc, stream, &mut out);
    out
}

/// [`norm_streams`] into a caller-owned buffer (no allocation per mix).
fn norm_streams_into(cfg: &Qwen4Config, hc: &Hc, stream: &[f32], out: &mut [f32]) {
    let hidden = cfg.hidden;
    let dim = hc_dim(cfg);
    assert_eq!(
        stream.len(),
        dim,
        "hyper-connection stream has the wrong length"
    );
    assert!(
        hc.norm.len() == dim || hc.norm.len() == hidden,
        "hc norm gamma must be {hidden} or {dim} long, got {}",
        hc.norm.len()
    );
    for (s, (o, x)) in out
        .chunks_exact_mut(hidden)
        .zip(stream.chunks_exact(hidden))
        .enumerate()
    {
        let gamma = if hc.norm.len() == hidden {
            &hc.norm[..]
        } else {
            &hc.norm[s * hidden..(s + 1) * hidden]
        };
        rmsnorm(x, gamma, cfg.eps, o);
    }
}

/// The reference's gated reduction of the streams to one hidden vector.
///
/// This is what a sublayer reads: `mean_s(sigmoid(up(silu(down(x_s) / hc))) * x_s)`
/// over the normalized streams. The final output mixer is the same function
/// with the head's hyper-connection.
pub fn mix(cfg: &Qwen4Config, hc: &Hc, stream: &[f32]) -> Vec<f32> {
    let prof = glue::on();
    if prof {
        glue::tick_mix();
    }
    let hidden = cfg.hidden;
    let hc_count = cfg.hc_count;
    let dim = hc_dim(cfg);
    let inv = 1.0 / hc_count as f32;

    let lowrank = lowrank(cfg, hc);
    let mut out = vec![0.0; hidden];
    // One pass over the reused scratch buffers: the projection rows are read
    // exactly as before, only the per-call allocations are gone.
    XN.with(|xn_cell| {
        let mut xn = xn_cell.borrow_mut();
        xn.clear();
        xn.resize(dim, 0.0);
        let t = prof.then(std::time::Instant::now);
        norm_streams_into(cfg, hc, stream, &mut xn);
        if let Some(t) = t {
            glue::add(glue::MIX_NORM, t);
        }

        let t = prof.then(std::time::Instant::now);
        LO.with(|lo_cell| {
            let mut lo = lo_cell.borrow_mut();
            lo.clear();
            lo.resize(lowrank, 0.0);
            hc.down_inject.matvec_rows(0, &xn, &mut lo);
            for v in lo.iter_mut() {
                *v = silu(*v * inv);
            }
            if let Some(t) = t {
                glue::add(glue::MIX_DOWN, t);
            }

            let t = prof.then(std::time::Instant::now);
            GATE.with(|gate_cell| {
                let mut gate = gate_cell.borrow_mut();
                gate.clear();
                gate.resize(dim, 0.0);
                hc.up.matvec(&lo, &mut gate);
                if let Some(t) = t {
                    glue::add(glue::MIX_UP, t);
                }

                let t = prof.then(std::time::Instant::now);
                for (x, g) in xn.chunks_exact(hidden).zip(gate.chunks_exact(hidden)) {
                    for (o, (x, g)) in out.iter_mut().zip(x.iter().zip(g)) {
                        *o += sigmoid(*g) * x;
                    }
                }
                for v in out.iter_mut() {
                    *v *= inv;
                }
                if let Some(t) = t {
                    glue::add(glue::MIX_TAIL, t);
                }
            });
        });
    });
    out
}

/// [`mix`] with the two projections on CUDA: the same norm, silu and tail
/// arithmetic, only `down_inject`'s down rows and `up` run on the device.
///
/// `down` is the head of the `down_inject` row window (rows `0..lowrank`,
/// split out at placement so it is its own `Qt`) and `up` is `hc.up`. Returns
/// `None` on any launch failure so the caller can fall back to [`mix`]; the
/// device reduction tree is not the AVX2 dot order, so callers must treat a
/// GPU mix as potentially bit-drifting from the CPU one.
#[cfg(feature = "cuda")]
pub fn mix_cuda(
    cfg: &Qwen4Config,
    hc: &Hc,
    stream: &[f32],
    down: &mut crate::cuda::CudaHead,
    up: &mut crate::cuda::CudaHead,
) -> Option<Vec<f32>> {
    let prof = glue::on();
    if prof {
        glue::tick_mix();
    }
    let hidden = cfg.hidden;
    let hc_count = cfg.hc_count;
    let dim = hc_dim(cfg);
    let inv = 1.0 / hc_count as f32;
    let lowrank = lowrank(cfg, hc);

    // Take the thread-local scratch by value: the borrows must not be nested
    // across two device launches that both need it.
    let mut xn = XN.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let mut lo = LO.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let mut gate = GATE.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let restore = |xn: Vec<f32>, lo: Vec<f32>, gate: Vec<f32>| {
        XN.with(|c| *c.borrow_mut() = xn);
        LO.with(|c| *c.borrow_mut() = lo);
        GATE.with(|c| *c.borrow_mut() = gate);
    };

    xn.clear();
    xn.resize(dim, 0.0);
    let t = prof.then(std::time::Instant::now);
    norm_streams_into(cfg, hc, stream, &mut xn);
    if let Some(t) = t {
        glue::add(glue::MIX_NORM, t);
    }

    lo.clear();
    lo.resize(lowrank, 0.0);
    let t = prof.then(std::time::Instant::now);
    let ok = down.run(&xn, &mut lo);
    if let Some(t) = t {
        glue::add(glue::MIX_DOWN, t);
    }
    if !ok {
        restore(xn, lo, gate);
        return None;
    }
    for v in lo.iter_mut() {
        *v = silu(*v * inv);
    }

    gate.clear();
    gate.resize(dim, 0.0);
    let t = prof.then(std::time::Instant::now);
    let ok = up.run(&lo, &mut gate);
    if let Some(t) = t {
        glue::add(glue::MIX_UP, t);
    }
    if !ok {
        restore(xn, lo, gate);
        return None;
    }

    let mut out = vec![0.0; hidden];
    let t = prof.then(std::time::Instant::now);
    for (x, g) in xn.chunks_exact(hidden).zip(gate.chunks_exact(hidden)) {
        for (o, (x, g)) in out.iter_mut().zip(x.iter().zip(g)) {
            *o += sigmoid(*g) * x;
        }
    }
    for v in out.iter_mut() {
        *v *= inv;
    }
    if let Some(t) = t {
        glue::add(glue::MIX_TAIL, t);
    }
    restore(xn, lo, gate);
    Some(out)
}

/// Add a sublayer's output back into every stream.
///
/// `stream` holds `hc_count` hidden-sized streams, `sublayer_out` is the
/// sublayer's hidden-sized output, and the result is the updated streams
/// flattened (`hc_count * hidden`). A zero sublayer output leaves the streams
/// untouched, as the reference's plain residual add implies.
pub fn apply(cfg: &Qwen4Config, hc: &Hc, stream: &[f32], sublayer_out: &[f32]) -> Vec<f32> {
    let prof = glue::on();
    let hidden = cfg.hidden;
    let hc_count = cfg.hc_count;
    let dim = hc_dim(cfg);
    let inv = 1.0 / hc_count as f32;
    assert_eq!(
        sublayer_out.len(),
        hidden,
        "sublayer output has the wrong length"
    );
    let lowrank = lowrank(cfg, hc);
    assert_eq!(
        hc.down_inject.rows(),
        lowrank + hc_count,
        "this hyper-connection has no inject rows to weight the sublayer output with"
    );
    let mut out = stream.to_vec();
    XN.with(|xn_cell| {
        let mut xn = xn_cell.borrow_mut();
        xn.clear();
        xn.resize(dim, 0.0);
        let t = prof.then(std::time::Instant::now);
        norm_streams_into(cfg, hc, stream, &mut xn);
        if let Some(t) = t {
            glue::add(glue::APPLY_NORM, t);
        }

        let t = prof.then(std::time::Instant::now);
        LOGITS.with(|log_cell| {
            let mut logits = log_cell.borrow_mut();
            logits.clear();
            logits.resize(hc_count, 0.0);
            hc.down_inject.matvec_rows(lowrank, &xn, &mut logits);
            if let Some(t) = t {
                glue::add(glue::APPLY_INJ, t);
            }

            let t = prof.then(std::time::Instant::now);
            for (s, o) in out.chunks_exact_mut(hidden).enumerate() {
                let w = 2.0 * sigmoid(logits[s] * inv);
                for (o, b) in o.iter_mut().zip(sublayer_out) {
                    *o += w * b;
                }
            }
            if let Some(t) = t {
                glue::add(glue::APPLY_SCATTER, t);
            }
        });
    });
    out
}

/// [`mix`] for a chunk: `streams` holds `tokens` flattened streams, the result
/// holds `tokens` hidden rows.
///
/// The two projections (`down_inject`, then `up`) run as one matmul over the
/// chunk, so each weight row is read once per chunk. Every dot is the same
/// [`dot_row`](crate::quant::dot_row) the per-token [`mix`] uses, so the rows
/// are bit-identical to calling `mix` once per token.
pub fn mix_batch(cfg: &Qwen4Config, hc: &Hc, streams: &[f32], tokens: usize) -> Vec<f32> {
    let hidden = cfg.hidden;
    let hc_count = cfg.hc_count;
    let dim = hc_dim(cfg);
    let inv = 1.0 / hc_count as f32;
    assert_eq!(
        streams.len(),
        tokens * dim,
        "hyper-connection chunk has the wrong length"
    );
    let mut xn = vec![0.0; tokens * dim];
    for (row, x) in xn.chunks_exact_mut(dim).zip(streams.chunks_exact(dim)) {
        row.copy_from_slice(&norm_streams(cfg, hc, x));
    }

    let lowrank = lowrank(cfg, hc);
    let mut lo = vec![0.0; tokens * lowrank];
    hc.down_inject.matmul_rows(0, lowrank, &xn, tokens, &mut lo);
    for v in lo.iter_mut() {
        *v = silu(*v * inv);
    }
    let mut gate = vec![0.0; tokens * dim];
    hc.up.matmul(&lo, tokens, &mut gate);

    let mut out = vec![0.0; tokens * hidden];
    for (t, o) in out.chunks_exact_mut(hidden).enumerate() {
        let x = &xn[t * dim..(t + 1) * dim];
        let g = &gate[t * dim..(t + 1) * dim];
        for (x, g) in x.chunks_exact(hidden).zip(g.chunks_exact(hidden)) {
            for (o, (x, g)) in o.iter_mut().zip(x.iter().zip(g)) {
                *o += sigmoid(*g) * x;
            }
        }
        for v in o.iter_mut() {
            *v *= inv;
        }
    }
    out
}

/// [`apply`] for a chunk: `streams` and `sublayer_out` hold `tokens` rows, the
/// result holds the `tokens` updated streams.
pub fn apply_batch(
    cfg: &Qwen4Config,
    hc: &Hc,
    streams: &[f32],
    sublayer_out: &[f32],
    tokens: usize,
) -> Vec<f32> {
    let hidden = cfg.hidden;
    let hc_count = cfg.hc_count;
    let dim = hc_dim(cfg);
    let inv = 1.0 / hc_count as f32;
    let lowrank = lowrank(cfg, hc);
    assert_eq!(
        streams.len(),
        tokens * dim,
        "stream chunk has the wrong length"
    );
    assert_eq!(
        sublayer_out.len(),
        tokens * hidden,
        "sublayer chunk has the wrong length"
    );
    assert_eq!(
        hc.down_inject.rows(),
        lowrank + hc_count,
        "this hyper-connection has no inject rows to weight the sublayer output with"
    );
    let mut xn = vec![0.0; tokens * dim];
    for (row, x) in xn.chunks_exact_mut(dim).zip(streams.chunks_exact(dim)) {
        row.copy_from_slice(&norm_streams(cfg, hc, x));
    }
    // One matmul for the whole chunk's per-stream inject logits.
    let mut logits = vec![0.0; tokens * hc_count];
    hc.down_inject
        .matmul_rows(lowrank, hc_count, &xn, tokens, &mut logits);

    let mut out = streams.to_vec();
    for (t, o) in out.chunks_exact_mut(dim).enumerate() {
        for (s, row) in o.chunks_exact_mut(hidden).enumerate() {
            let w = 2.0 * sigmoid(logits[t * hc_count + s] * inv);
            let b = &sublayer_out[t * hidden..(t + 1) * hidden];
            for (o, b) in row.iter_mut().zip(b) {
                *o += w * b;
            }
        }
    }
    out
}

/// Collapse the streams to one hidden vector by their plain mean.
/// The reference's weighted reduction is [`mix`] (it needs the hyper-connection
/// weights); this mean is the collapse for a consumer that reads a single
/// hidden row per token, e.g. an exported layer input.
pub fn reduce(cfg: &Qwen4Config, stream: &[f32]) -> Vec<f32> {
    let hidden = cfg.hidden;
    assert_eq!(
        stream.len(),
        hc_dim(cfg),
        "hyper-connection stream has the wrong length"
    );
    let mut out = vec![0.0; hidden];
    for x in stream.chunks_exact(hidden) {
        for (o, v) in out.iter_mut().zip(x) {
            *o += v;
        }
    }
    let inv = 1.0 / cfg.hc_count as f32;
    for v in out.iter_mut() {
        *v *= inv;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use crate::tensor::Qt;

    /// A test config: only the fields the hyper-connection reads matter.
    /// `eps` is 0 so a stream of whole numbers normalizes exactly.
    fn cfg(hc_count: usize, hidden: usize) -> Qwen4Config {
        Qwen4Config {
            n_layers: 1,
            hidden,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: hidden,
            value_dim: hidden,
            rope_dim: 0,
            rope_sections: vec![],
            theta: 10_000.0,
            eps: 0.0,
            n_experts: 0,
            n_experts_used: 0,
            ffn_expert: 0,
            ffn_shared: 0,
            n_nextn: 0,
            ssm_conv: 0,
            ssm_state: 0,
            ssm_groups: 0,
            ssm_dt_rank: 0,
            ssm_inner: 0,
            recurrent: vec![],
            full_attn_interval: 0,
            hc_count,
            hc_lowrank: 1,
            indexer_heads: 0,
            indexer_key_dim: 0,
            indexer_top_k: 0,
            compress_ratios: vec![],
            ple_layers: vec![],
            ple_ngram: 0,
            ple_heads_per_ngram: 0,
            ple_conv: 0,
            ple_eos: 0,
            ple_embd: 0,
            ctx: 1,
            vocab: 1,
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            ple_layer_multipliers: Vec::new(),
        }
    }

    /// An F32 `Qt` from row-major values.
    fn qt(rows: usize, cols: usize, vals: &[f32]) -> Qt {
        assert_eq!(vals.len(), rows * cols);
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        Qt::from_parts(GgmlType::F32, rows, cols, bytes).expect("f32 tensor of the right shape")
    }

    /// A hyper-connection over `cfg` with a given lowrank and all-ones gammas.
    fn hc(cfg: &Qwen4Config, lowrank: usize) -> Hc {
        let dim = hc_dim(cfg);
        Hc {
            norm: vec![1.0; dim],
            up: qt(dim, lowrank, &vec![0.1; dim * lowrank]),
            down_inject: qt(
                lowrank + cfg.hc_count,
                dim,
                &vec![0.1; (lowrank + cfg.hc_count) * dim],
            ),
        }
    }

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }

    #[test]
    fn apply_and_mix_keep_one_stream_per_hidden_copy() {
        let c = cfg(3, 4);
        let h = hc(&c, 2);
        let stream = vec![0.5; 3 * 4];
        let out = apply(&c, &h, &stream, &[0.25; 4]);
        assert_eq!(out.len(), 3 * 4);
        assert_eq!(mix(&c, &h, &stream).len(), 4);
        assert_eq!(reduce(&c, &stream).len(), 4);
    }

    #[test]
    fn reduce_of_apply_is_one_hidden_vector() {
        let c = cfg(2, 3);
        let h = hc(&c, 1);
        let stream = [0.3, -0.5, 1.0, 2.0, 0.0, -1.0];
        let out = apply(&c, &h, &stream, &[1.0, -2.0, 0.5]);
        assert_eq!(out.len(), 6);
        assert_eq!(reduce(&c, &out).len(), c.hidden);
    }

    #[test]
    fn a_zero_sublayer_output_leaves_the_streams_unchanged() {
        let c = cfg(2, 3);
        let h = hc(&c, 1);
        let stream = [0.7, -1.2, 0.3, 2.0, 0.1, -0.5];
        let out = apply(&c, &h, &stream, &[0.0; 3]);
        // Every stream is exactly its old value, so every linear combination
        // of the streams (the mean, the gated mix) is unchanged too.
        assert_eq!(out, stream);
        assert_eq!(reduce(&c, &out), reduce(&c, &stream));
        assert_eq!(mix(&c, &h, &out), mix(&c, &h, &stream));
    }

    #[test]
    fn apply_scatters_with_two_sigmoid_weights() {
        // hc = 2, hidden = 2, lowrank = 1: the merged tensor is one down row
        // followed by the two inject rows.
        let c = cfg(2, 2);
        let h = Hc {
            norm: vec![1.0; 4],
            up: qt(4, 1, &[0.0; 4]),
            // down row: all nines (never read); inject rows: [2,0,0,0] and [0,3,0,0].
            down_inject: qt(
                3,
                4,
                &[9.0, 9.0, 9.0, 9.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
            ),
        };
        // Every stream normalizes to itself (rms 1).
        let stream = [1.0, 1.0, 1.0, 1.0];
        let sublayer = [1.0, -1.0];
        let out = apply(&c, &h, &stream, &sublayer);
        // inject logits are 2 and 3, halved (1/hc) then doubled by sigmoid.
        let w0 = 2.0 / (1.0 + (-1.0f32).exp());
        let w1 = 2.0 / (1.0 + (-1.5f32).exp());
        close(out[0], 1.0 + w0);
        close(out[1], 1.0 - w0);
        close(out[2], 1.0 + w1);
        close(out[3], 1.0 - w1);
    }

    #[test]
    fn mix_is_the_sigmoid_gated_mean_of_the_streams() {
        // hc = 2, hidden = 2, lowrank = 1.
        let c = cfg(2, 2);
        let h = Hc {
            norm: vec![1.0; 4],
            up: qt(4, 1, &[1.0, 2.0, 0.0, 0.0]),
            // down row: [2, 0, 0, 0]; inject rows are never read by the mix.
            down_inject: qt(
                3,
                4,
                &[2.0, 0.0, 0.0, 0.0, 7.0, 7.0, 7.0, 7.0, 9.0, 9.0, 9.0, 9.0],
            ),
        };
        let stream = [1.0, 1.0, 1.0, 1.0];
        let mixed = mix(&c, &h, &stream);
        // lo = 2; / hc = 1; silu(1); gate = up @ lo = [silu, 2 * silu, 0, 0].
        let lo = 1.0f32 / (1.0 + (-1.0f32).exp());
        let g0 = 1.0 / (1.0 + (-lo).exp());
        let g1 = 1.0 / (1.0 + (-2.0 * lo).exp());
        // (sigmoid(gate) * xn_0 + sigmoid(0) * xn_1) / 2, per hidden index.
        close(mixed[0], (g0 + 0.5) / 2.0);
        close(mixed[1], (g1 + 0.5) / 2.0);
    }

    #[test]
    fn the_norm_is_grouped_per_stream() {
        // A gamma that zeroes the second stream: the first stream's norm must
        // not depend on the second stream's magnitude.
        let c = cfg(2, 2);
        let h = Hc {
            norm: vec![1.0, 1.0, 0.0, 0.0],
            up: qt(4, 1, &[0.0; 4]),
            down_inject: qt(3, 4, &[0.0; 12]),
        };
        let a = [3.0, 4.0, 5.0, 6.0];
        let mut b = a;
        b[2] *= 100.0;
        b[3] *= 100.0;
        let xn_a = norm_streams(&c, &h, &a);
        let xn_b = norm_streams(&c, &h, &b);
        // Stream 0: rms = sqrt((9 + 16) / 2) = 5 / sqrt(2).
        close(xn_a[0], 3.0 / (12.5f32).sqrt());
        close(xn_a[1], 4.0 / (12.5f32).sqrt());
        assert_eq!(xn_a[..2], xn_b[..2]);
        assert_eq!(xn_a[2..], [0.0, 0.0]);
    }

    #[test]
    fn a_shared_gamma_scales_every_stream() {
        let c = cfg(2, 2);
        let h = Hc {
            norm: vec![2.0, 2.0],
            up: qt(4, 1, &[0.0; 4]),
            down_inject: qt(3, 4, &[0.0; 12]),
        };
        // Each stream is normalized on its own, then both by the shared gamma.
        let xn = norm_streams(&c, &h, &[3.0, 4.0, 6.0, 8.0]);
        close(xn[0], 2.0 * 3.0 / (12.5f32).sqrt());
        close(xn[1], 2.0 * 4.0 / (12.5f32).sqrt());
        close(xn[2], 2.0 * 6.0 / 50.0f32.sqrt());
        close(xn[3], 2.0 * 8.0 / 50.0f32.sqrt());
    }

    #[test]
    fn reduce_is_the_mean_over_streams() {
        let c = cfg(2, 2);
        assert_eq!(reduce(&c, &[1.0, 2.0, 3.0, 4.0]), [2.0, 3.0]);
    }

    #[test]
    fn the_lowrank_width_comes_from_the_tensors() {
        let c = cfg(2, 4);
        // up consumes 3 values even though the config's hc_lowrank says 1.
        let h = hc(&c, 3);
        assert_eq!(lowrank(&c, &h), 3);
        let stream = [0.1; 8];
        assert_eq!(mix(&c, &h, &stream).len(), 4);
        assert_eq!(apply(&c, &h, &stream, &[0.1; 4]).len(), 8);
    }

    #[test]
    fn repeats_are_bit_identical() {
        let c = cfg(3, 2);
        let h = hc(&c, 2);
        let stream: Vec<f32> = (0..6).map(|i| (i as f32 * 0.37).sin()).collect();
        let out = [0.2, -0.4];
        assert_eq!(apply(&c, &h, &stream, &out), apply(&c, &h, &stream, &out));
        assert_eq!(mix(&c, &h, &stream), mix(&c, &h, &stream));
        assert_eq!(reduce(&c, &stream), reduce(&c, &stream));
    }

    #[test]
    #[should_panic(expected = "stream has the wrong length")]
    fn apply_rejects_a_stream_of_the_wrong_length() {
        let c = cfg(2, 3);
        let h = hc(&c, 1);
        apply(&c, &h, &[0.0; 5], &[0.0; 3]);
    }

    #[test]
    #[should_panic(expected = "sublayer output has the wrong length")]
    fn apply_rejects_a_sublayer_output_of_the_wrong_length() {
        let c = cfg(2, 3);
        let h = hc(&c, 1);
        apply(&c, &h, &[0.0; 6], &[0.0; 2]);
    }

    #[test]
    #[should_panic(expected = "hc down_inject rows must be lowrank or lowrank + hc_count")]
    fn rejects_an_up_projection_that_does_not_match_the_merged_rows() {
        let c = cfg(2, 2);
        let h = Hc {
            norm: vec![1.0; 4],
            up: qt(4, 5, &[0.0; 20]),
            down_inject: qt(3, 4, &[0.0; 12]),
        };
        mix(&c, &h, &[0.0; 4]);
    }
}
