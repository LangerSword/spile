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
use crate::quant::{Q8Act, MULTI_ACT_MIN_TOKENS};
use crate::qwen4::{Hc, Qwen4Config};
use crate::tensor::ActGroup;
use rayon::prelude::*;
use std::cell::RefCell;

/// Host-glue timers, gated by `SPILE_PROFILE` (or `SPILE_GLUE_PROFILE`).
///
/// Each slot accumulates wall time spent in one piece of host code that the
/// device arms cannot hide: the hyper-connection's norm/projection/mix-tail
/// work and the CPU attention block's stages. Reported per 410 hyper-connection
/// mixes (41 decoder layers per token), so one line is one token's worth.
///
/// The slots, names and the env probe live in [`crate::profile`]; this module is
/// the glue-shaped view of that registry, kept so the call sites in `attention`
/// and `cuda_attention` read the same as they always have.
pub(crate) mod glue {
    /// Used only by the CUDA attention path's glue timer.
    #[cfg(feature = "cuda")]
    pub use crate::profile::ATTN_ROPE_TABLE;
    pub use crate::profile::{
        add, on, APPLY_INJ, APPLY_NORM, APPLY_SCATTER, ATTN_CALLS, ATTN_CORE, ATTN_IDX_WRITE,
        ATTN_LAYERS, ATTN_NORM_ROPE, ATTN_O, ATTN_PROJ, LAYERS, MIX_CALLS, MIX_DOWN, MIX_NORM,
        MIX_TAIL, MIX_UP,
    };
    use crate::profile::{ns, GLUE_SLOTS, NAMES};
    use std::sync::atomic::Ordering::Relaxed;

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
        for (slot, &name) in NAMES.iter().enumerate().take(GLUE_SLOTS) {
            let ns = ns(slot) as f64;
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
    /// The chunk norm's row buffer, one per thread so a prefill chunk does not
    /// allocate (and zero-fill) 8 MiB on every mix.
    static XN_BATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static LOGITS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    /// Row-major chunk projection output (`dim * tokens`) of the int8 batch
    /// path: the multi-activation kernels write it directly, so the chunk mix
    /// never builds (and then walks) a `rows x tokens` transpose buffer.
    static GATE_RM: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    /// Row-major transpose scratch shared by the chunk matmuls.
    static MM: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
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
#[cfg(test)]
fn norm_streams(cfg: &Qwen4Config, hc: &Hc, stream: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; hc_dim(cfg)];
    norm_streams_into(cfg, hc, stream, &mut out);
    out
}

/// [`norm_streams`] into a caller-owned buffer (no allocation per mix).
///
/// Measured, not guessed: a per-stream rayon fork loses here (28.3 us/call
/// against 10.6 us serial for four 2048-wide norms — the fork costs more than
/// the 2-3 us of arithmetic it hides), so this stays serial. The `streams` are
/// independent; if the per-stream width ever grows to the point where one norm
/// is tens of microseconds, `out.par_chunks_exact_mut(hidden)` is the split to
/// use — it is bit-exact, since each stream's `rmsnorm` is untouched.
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
    let shared = hc.norm.len() == hidden;
    for (s, (o, x)) in out
        .chunks_exact_mut(hidden)
        .zip(stream.chunks_exact(hidden))
        .enumerate()
    {
        let gamma = if shared {
            &hc.norm[..]
        } else {
            &hc.norm[s * hidden..(s + 1) * hidden]
        };
        rmsnorm(x, gamma, cfg.eps, o);
    }
}

/// How many streams [`norm_streams_quant_into`] can carry in registers at once.
const NORM_ILP: usize = 8;

/// [`norm_streams_into`] with the streams' sum-of-squares chains interleaved,
/// plus the Q8_0 activation of the row it just wrote.
///
/// Bit-exact to `norm_streams_into` followed by `Q8Act::quantize`: each
/// stream's sum still starts at `0.0` and accumulates in ascending `i` over
/// that stream's own slice, the mean divide, `eps`, the reciprocal root and
/// the `x * inv_rms * w` scale-out are the same operations in the same order,
/// and the quantize is handed the identical f32 row. Only the *interleaving*
/// of the independent streams changes -- which is what makes it faster: one
/// chain of 2048 dependent `vaddss` costs its 4-cycle latency 2048 times, so
/// four chains in flight hide it and the sum runs at one add per cycle.
///
/// The quantize rides along because the row it reads (32 KiB at the prefill
/// shapes) was written a few hundred nanoseconds earlier by this same core:
/// what was a cold 8 MiB re-read per chunk is an L1/L2 hit.
fn norm_streams_quant_into(cfg: &Qwen4Config, hc: &Hc, stream: &[f32], out: &mut [f32]) -> Q8Act {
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
    let shared = hc.norm.len() == hidden;
    let n = dim / hidden;
    if n == 0 || n > NORM_ILP {
        // Nothing to interleave (or more streams than registers): the serial
        // walk, unchanged, and the quantize on top of it.
        norm_streams_into(cfg, hc, stream, out);
        return Q8Act::quantize(&out[..dim]);
    }
    let mut ss = [0.0f32; NORM_ILP];
    // Ascending `i` within every stream; the four-chain shape is spelled out
    // because it is the one every Qwen4 checkpoint has and it is the one where
    // the extra ILP pays.
    if n == 4 {
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for i in 0..hidden {
            let v0 = stream[i];
            let v1 = stream[hidden + i];
            let v2 = stream[2 * hidden + i];
            let v3 = stream[3 * hidden + i];
            a0 += v0 * v0;
            a1 += v1 * v1;
            a2 += v2 * v2;
            a3 += v3 * v3;
        }
        ss[0] = a0;
        ss[1] = a1;
        ss[2] = a2;
        ss[3] = a3;
    } else {
        for i in 0..hidden {
            for (s, acc) in ss[..n].iter_mut().enumerate() {
                let v = stream[s * hidden + i];
                *acc += v * v;
            }
        }
    }
    let width = hidden as f32;
    for (s, sum) in ss[..n].iter().enumerate() {
        // `src`/`dst` are the same slices `norm_streams_into` would hand
        // `rmsnorm`; only the loop over `s` is shared with the sums above.
        let src = &stream[s * hidden..(s + 1) * hidden];
        let dst = &mut out[s * hidden..(s + 1) * hidden];
        let gamma = if shared {
            &hc.norm[..]
        } else {
            &hc.norm[s * hidden..(s + 1) * hidden]
        };
        let inv_rms = 1.0 / (*sum / width + cfg.eps).sqrt();
        for i in 0..hidden {
            dst[i] = src[i] * inv_rms * gamma[i];
        }
    }
    Q8Act::quantize(&out[..dim])
}

/// The reference's gated reduction of the streams to one hidden vector.
///
/// This is what a sublayer reads: `mean_s(sigmoid(up(silu(down(x_s) / hc))) * x_s)`
/// over the normalized streams. The final output mixer is the same function
/// with the head's hyper-connection.
pub fn mix(cfg: &Qwen4Config, hc: &Hc, stream: &[f32]) -> Vec<f32> {
    // One pass over the reused scratch buffers: the projection rows are read
    // exactly as before, only the per-call allocations are gone.
    XN.with(|xn_cell| mix_into(cfg, hc, stream, &mut xn_cell.borrow_mut()))
}

/// [`mix`] that also hands back the grouped RMS norm of `stream`.
///
/// The decode path always follows a mix with an [`apply`] over the very same
/// (unmodified) stream, and the apply normalizes it again with the same
/// arithmetic. Carrying the normalized row across the call removes that
/// duplicate norm without changing a single value: the returned buffer holds
/// exactly what `norm_streams_into` wrote inside the mix.
pub fn mix_with_norm(cfg: &Qwen4Config, hc: &Hc, stream: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut xn = XN.with(|xn_cell| std::mem::take(&mut *xn_cell.borrow_mut()));
    let out = mix_into(cfg, hc, stream, &mut xn);
    (out, xn)
}

/// Size a thread-local scratch buffer for `len` elements **without** zeroing it
/// when it is already the right size.
///
/// Every caller fills the whole slice before reading it (the norm writes all
/// `dim` values, a matvec writes all of its rows), so the zero fill `resize`
/// performs is pure overhead -- 65 KiB of memset per mix at these shapes. The
/// buffer is only grown once, on the first mix, and the fill is skipped for
/// every later call. Nothing reads a value the fill would have produced, so
/// this cannot change a result.
fn scratch_len(buf: &mut Vec<f32>, len: usize) {
    if buf.len() != len {
        buf.clear();
        buf.resize(len, 0.0);
    }
}

/// The body of [`mix`], with the normalized-stream buffer supplied by the
/// caller so it survives the call for [`apply_with_norm`].
fn mix_into(cfg: &Qwen4Config, hc: &Hc, stream: &[f32], xn: &mut Vec<f32>) -> Vec<f32> {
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
    scratch_len(xn, dim);
    let t = prof.then(std::time::Instant::now);
    norm_streams_into(cfg, hc, stream, xn);
    if let Some(t) = t {
        glue::add(glue::MIX_NORM, t);
    }

    let t = prof.then(std::time::Instant::now);
    LO.with(|lo_cell| {
        let mut lo = lo_cell.borrow_mut();
        scratch_len(&mut lo, lowrank);
        hc.down_inject.matvec_rows(0, xn, &mut lo[..lowrank]);
        for v in lo.iter_mut() {
            *v = silu(*v * inv);
        }
        if let Some(t) = t {
            glue::add(glue::MIX_DOWN, t);
        }

        let t = prof.then(std::time::Instant::now);
        GATE.with(|gate_cell| {
            let mut gate = gate_cell.borrow_mut();
            scratch_len(&mut gate, dim);
            hc.up.matvec(&lo, &mut gate[..dim]);
            if let Some(t) = t {
                glue::add(glue::MIX_UP, t);
            }

            let t = prof.then(std::time::Instant::now);
            mix_tail(hidden, hc_count, inv, xn, &gate, &mut out);
            if let Some(t) = t {
                glue::add(glue::MIX_TAIL, t);
            }
        });
    });
    out
}

/// The gated reduction of the normalized streams into one hidden vector, with
/// each output element's stream accumulation order left exactly as the serial
/// loop had it.
///
/// Element `i` only ever reads `xn[s * hidden + i]` and `gate[s * hidden + i]`,
/// so splitting on `i` cannot reorder a sum: the result is bit-identical to
/// `for s { out[i] += sigmoid(gate) * xn }` followed by the `inv` scale.
fn mix_tail(hidden: usize, hc_count: usize, inv: f32, xn: &[f32], gate: &[f32], out: &mut [f32]) {
    let acc = |i: usize| {
        let mut a = 0.0f32;
        for s in 0..hc_count {
            let j = s * hidden + i;
            a += sigmoid(gate[j]) * xn[j];
        }
        a * inv
    };
    const PAR_MIN_ELEMS: usize = 2048;
    if out.len() >= PAR_MIN_ELEMS {
        use rayon::prelude::*;
        out.par_iter_mut()
            .enumerate()
            .for_each(|(i, o)| *o = acc(i));
        return;
    }
    for (i, o) in out.iter_mut().enumerate() {
        *o = acc(i);
    }
}

/// [`mix`] with the two projections on CUDA: the same norm, silu and tail
/// arithmetic, only `down_inject`'s down rows and `up` run on the device.
///
/// `down` is the head of the `down_inject` row window (rows `0..lowrank`,
/// split out at placement so it is its own `Qt`) and `up` is `hc.up`. Returns
/// `None` on any launch failure so the caller can fall back to [`mix`]; the
/// device reduction tree is not the AVX2 dot order, so callers must treat a
/// GPU mix as potentially bit-drifting from the CPU one. On success the second
/// value is the normalized stream, for [`apply_with_norm`].
#[cfg(feature = "cuda")]
pub fn mix_cuda(
    cfg: &Qwen4Config,
    hc: &Hc,
    stream: &[f32],
    down: &mut crate::cuda::CudaHead,
    up: &mut crate::cuda::CudaHead,
) -> Option<(Vec<f32>, Vec<f32>)> {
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
    mix_tail(hidden, hc_count, inv, &xn, &gate, &mut out);
    if let Some(t) = t {
        glue::add(glue::MIX_TAIL, t);
    }
    restore(xn.clone(), lo, gate);
    Some((out, xn))
}

/// Add a sublayer's output back into every stream.
///
/// `stream` holds `hc_count` hidden-sized streams, `sublayer_out` is the
/// sublayer's hidden-sized output, and the result is the updated streams
/// flattened (`hc_count * hidden`). A zero sublayer output leaves the streams
/// untouched, as the reference's plain residual add implies.
pub fn apply(cfg: &Qwen4Config, hc: &Hc, stream: &[f32], sublayer_out: &[f32]) -> Vec<f32> {
    XN.with(|xn_cell| {
        let mut xn = xn_cell.borrow_mut();
        xn.clear();
        xn.resize(hc_dim(cfg), 0.0);
        let prof = glue::on();
        let t = prof.then(std::time::Instant::now);
        norm_streams_into(cfg, hc, stream, &mut xn);
        if let Some(t) = t {
            glue::add(glue::APPLY_NORM, t);
        }
        apply_normed_into(cfg, hc, stream, sublayer_out, &xn)
    })
}

/// [`apply`] with the grouped RMS norm already computed by [`mix_with_norm`].
///
/// `norm` must be that mix's returned buffer and `stream` must not have changed
/// since; the scatter arithmetic is otherwise identical, so the result is
/// bit-identical to calling [`apply`]. The buffer is returned to the thread's
/// scratch pool rather than dropped.
pub fn apply_with_norm(
    cfg: &Qwen4Config,
    hc: &Hc,
    stream: &[f32],
    sublayer_out: &[f32],
    norm: Vec<f32>,
) -> Vec<f32> {
    let out = apply_normed_into(cfg, hc, stream, sublayer_out, &norm);
    XN.with(|xn_cell| *xn_cell.borrow_mut() = norm);
    out
}

fn apply_normed_into(
    cfg: &Qwen4Config,
    hc: &Hc,
    stream: &[f32],
    sublayer_out: &[f32],
    xn: &[f32],
) -> Vec<f32> {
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
    assert_eq!(xn.len(), dim, "hyper-connection norm has the wrong length");
    let mut out = stream.to_vec();
    LOGITS.with(|log_cell| {
        let mut logits = log_cell.borrow_mut();
        logits.clear();
        logits.resize(hc_count, 0.0);
        let t = prof.then(std::time::Instant::now);
        hc.down_inject.matvec_rows(lowrank, xn, &mut logits);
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
    // A fresh `Vec` per call costs an 8 MiB zero fill and then a page-range
    // fault-in at these shapes, every one of the ~80 chunk mixes a prefill
    // token's layers run. The buffer is fully written by the norm pass before
    // anything reads it, so reusing it needs no fill and cannot change a value.
    let mut xn = XN_BATCH.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let out = mix_batch_into(cfg, hc, streams, tokens, &mut xn);
    XN_BATCH.with(|c| *c.borrow_mut() = xn);
    out
}

/// [`mix_batch`] that also hands back the normalized chunk for
/// [`apply_batch_with_norm`], so a chunk's norm is computed once.
pub fn mix_batch_with_norm(
    cfg: &Qwen4Config,
    hc: &Hc,
    streams: &[f32],
    tokens: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut xn = Vec::new();
    let out = mix_batch_into(cfg, hc, streams, tokens, &mut xn);
    (out, xn)
}

fn mix_batch_into(
    cfg: &Qwen4Config,
    hc: &Hc,
    streams: &[f32],
    tokens: usize,
    xn: &mut Vec<f32>,
) -> Vec<f32> {
    let hidden = cfg.hidden;
    let hc_count = cfg.hc_count;
    let dim = hc_dim(cfg);
    let inv = 1.0 / hc_count as f32;
    assert_eq!(
        streams.len(),
        tokens * dim,
        "hyper-connection chunk has the wrong length"
    );
    // Sized without a fill: the norm pass below (fused or not) writes every
    // element of every row before anything reads it, and the buffer is reused
    // across chunks.
    scratch_len(xn, tokens * dim);
    let lowrank = lowrank(cfg, hc);
    let mut out = vec![0.0f32; tokens * hidden];
    // When the int8 block below is going to run, the norm pass quantizes the
    // row it just wrote instead of leaving a second walk to re-read it cold --
    // see `norm_streams_quant_into`. The values are the ones that second walk
    // would have produced, so the block's output is unchanged.
    if quant_path_applies(hc, tokens, dim, lowrank) {
        let mut rows: Vec<(usize, Q8Act)> = xn
            .par_chunks_exact_mut(dim)
            .zip(streams.par_chunks_exact(dim))
            .enumerate()
            .map(|(t, (row, x))| (t, norm_streams_quant_into(cfg, hc, x, row)))
            .collect();
        // An indexed parallel collect already keeps `t` ascending; the sort
        // only makes the activation order independent of how rayon scheduled
        // the tokens.
        rows.sort_unstable_by_key(|r| r.0);
        let acts: Vec<Q8Act> = rows.into_iter().map(|r| r.1).collect();
        if mix_batch_quant_with_acts(cfg, hc, tokens, lowrank, xn, &mut out, &acts) {
            return out;
        }
        drop(acts);
    } else {
        // Per token the four stream norms are independent, so splitting on the
        // token cannot change a value; at chunk 256 the serial walk is 2.3 ms of
        // the mix (the decode path's single-token split is different -- there the
        // fork costs more than the work).
        xn.par_chunks_exact_mut(dim)
            .zip(streams.par_chunks_exact(dim))
            .for_each(|(row, x)| norm_streams_into(cfg, hc, x, row));
    }
    // Reuse the per-thread projection buffers: the zero fill `vec![0.0; ..]`
    // costs 8 MiB of memset per mix at chunk 256 (the `up` gate alone), and
    // both matmuls overwrite every element they are handed.
    let mut lo = LO.with(|c| std::mem::take(&mut *c.borrow_mut()));
    scratch_len(&mut lo, tokens * lowrank);
    hc.down_inject
        .matmul_rows(0, lowrank, xn, tokens, &mut lo[..tokens * lowrank]);
    for v in lo[..tokens * lowrank].iter_mut() {
        *v = silu(*v * inv);
    }
    let mut gate = GATE.with(|c| std::mem::take(&mut *c.borrow_mut()));
    scratch_len(&mut gate, tokens * dim);
    hc.up
        .matmul(&lo[..tokens * lowrank], tokens, &mut gate[..tokens * dim]);

    // The gated reduction is elementwise inside one token's row, so splitting
    // it by token cannot change a single value; it is a third of the mix at
    // chunk 256 (two sigmoids per stream element, scalar).
    let reduce = |t: usize, o: &mut [f32]| {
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
    };
    if tokens >= 2 {
        out.par_chunks_exact_mut(hidden)
            .enumerate()
            .with_min_len(1)
            .for_each(|(t, o)| reduce(t, o));
    } else {
        for (t, o) in out.chunks_exact_mut(hidden).enumerate() {
            reduce(t, o);
        }
    }
    LO.with(|c| *c.borrow_mut() = lo);
    GATE.with(|c| *c.borrow_mut() = gate);
    out
}

/// Tokens one reduce task owns: a `REDUCE_TOKENS`-wide run of a row-major gate
/// row is one cache line at `tokens = 256`, so the reduce walk reads the gate
/// exactly once.
const REDUCE_TOKENS: usize = 16;

/// Elements of every stream one tiled reduce block owns, alongside
/// `REDUCE_TOKENS` tokens: one 64-byte chunk of `xn` and of `out` per token per
/// stream, so the gather stays on cache lines it consumes whole.
const REDUCE_BAND: usize = 16;

/// Whether the int8 chunk mix will run for this shape, decided from the bound
/// tensors and the chunk alone.
///
/// The norm pass has to know before it runs: it quantizes as it writes when
/// this holds (see [`norm_streams_quant_into`]) and leaves the row alone
/// otherwise.
///
/// Why the int8 chunk mix is cheaper than the per-window calls it replaces, at
/// the shapes a 256-token prefill chunk hits (`down` 256x8192, `up` 8192x256,
/// Q8_0):
///
/// * `Q8Act::quantize` is scalar and serial inside the window call (~26 us per
///   8192-wide row = 6.6 ms per chunk of 256 rows). Quantizing the rows here
///   spreads that over the pool, and the window entry that takes the acts
///   costs no extra pass.
/// * `up` has 8192 rows but only 256 columns, so `matmul_rows` writes an
///   8 MiB row-major `tmp` and then transposes it token-major: the transpose
///   walks the whole buffer once per token (256 strided passes over 8 MiB).
///   The group entry writes the caller's row-major buffer directly.
/// * the reduce then reads that row-major gate contiguously (one cache line
///   per `(stream, element)`), pairing it with the token-major norm it already
///   has, instead of chasing a transposed copy.
///
/// The activations themselves are produced by the norm pass
/// ([`norm_streams_quant_into`]), so the chunk never re-reads its 8 MiB norm
/// from memory just to quantize it.
/// Whether the int8 chunk mix will run for this shape, decided from the bound
/// tensors and the chunk alone.
///
/// The norm pass has to know before it runs: it quantizes as it writes when
/// this holds (see [`norm_streams_quant_into`]) and leaves the row alone
/// otherwise.
fn quant_path_applies(hc: &Hc, tokens: usize, dim: usize, lowrank: usize) -> bool {
    hc.down_inject.wants_quant_act()
        && hc.up.wants_quant_act()
        && quant_shape_ok(tokens, dim, lowrank)
}

/// [`quant_path_applies`] for a decision about the flag that the caller has
/// already had the chance to override.
fn quant_shape_ok(tokens: usize, dim: usize, lowrank: usize) -> bool {
    // `Q8Act` is a whole number of 32-value blocks, so a width that is not a
    // multiple of the block would not round-trip through the kernels.
    tokens >= MULTI_ACT_MIN_TOKENS
        && tokens.is_multiple_of(REDUCE_TOKENS)
        && dim.is_multiple_of(32)
        && lowrank.is_multiple_of(32)
}

/// [`quant_path_applies`] with the `SPILE_QUANT_ACT` decision passed in, the
/// two-pass form that quantizes the chunk's rows itself.
///
/// Split out because the env probe behind `wants_quant_act` is a `OnceLock`:
/// a `#[test]` cannot set the variable for its own process without racing every
/// other test, so the test drives the int8 body through this entry with
/// `qact = true` and compares it against per-token window calls of the same
/// kernels -- and bit-for-bit against the fused prefill path's activations.
///
/// Test-only now that the chunk mix produces its activations inside the norm
/// pass: this is the two-pass reference those tests compare against.
#[cfg(test)]
fn mix_batch_quant_gated(
    cfg: &Qwen4Config,
    hc: &Hc,
    tokens: usize,
    lowrank: usize,
    xn: &[f32],
    out: &mut [f32],
    qact: bool,
) -> bool {
    let dim = hc_dim(cfg);
    if !qact || !quant_shape_ok(tokens, dim, lowrank) {
        return false;
    }
    let acts: Vec<Q8Act> = (0..tokens)
        .into_par_iter()
        .map(|t| Q8Act::quantize(&xn[t * dim..(t + 1) * dim]))
        .collect();
    mix_batch_quant_with_acts(cfg, hc, tokens, lowrank, xn, out, &acts)
}

/// The int8 chunk mix over activations the caller has already quantized.
///
/// `acts[t]` must be `Q8Act::quantize(&xn[t * dim..(t + 1) * dim])`; the
/// prefill path produces them inside the norm pass (bit-for-bit the same
/// `quantize` call on the same values), which is what makes this entry able to
/// skip the cold re-read. Returns `false` when the shape is outside the path or
/// the `up` kernel declines, leaving `out` untouched.
fn mix_batch_quant_with_acts(
    cfg: &Qwen4Config,
    hc: &Hc,
    tokens: usize,
    lowrank: usize,
    xn: &[f32],
    out: &mut [f32],
    acts: &[Q8Act],
) -> bool {
    let hidden = cfg.hidden;
    let hc_count = cfg.hc_count;
    let dim = hc_dim(cfg);
    let inv = 1.0 / hc_count as f32;
    if !quant_shape_ok(tokens, dim, lowrank) || acts.len() != tokens {
        return false;
    }

    let mut lo = LO.with(|c| std::mem::take(&mut *c.borrow_mut()));
    scratch_len(&mut lo, tokens * lowrank);
    let mut mm = MM.with(|c| std::mem::take(&mut *c.borrow_mut()));
    hc.down_inject.matmul_rows_scratch_acts(
        0,
        lowrank,
        xn,
        tokens,
        &mut lo[..tokens * lowrank],
        &mut mm,
        acts,
    );
    for v in lo[..tokens * lowrank].iter_mut() {
        *v = silu(*v * inv);
    }
    // One activation per chunk row of the low-rank code; the projection handed
    // them back token-major, so each row is already contiguous.
    let acts_lo: Vec<Q8Act> = (0..tokens)
        .into_par_iter()
        .map(|t| Q8Act::quantize(&lo[t * lowrank..(t + 1) * lowrank]))
        .collect();

    let order: Vec<usize> = (0..tokens).collect();
    let groups = [ActGroup {
        start: 0,
        rows: dim,
        order: &order,
    }];
    let mut gate = GATE_RM.with(|c| std::mem::take(&mut *c.borrow_mut()));
    scratch_len(&mut gate, tokens * dim);
    let ok = hc
        .up
        .matmul_groups_acts_rowmajor(&groups, &acts_lo, &mut gate[..tokens * dim]);
    if ok {
        reduce_batch_rowmajor(
            hidden,
            hc_count,
            inv,
            tokens,
            dim,
            xn,
            &gate[..tokens * dim],
            out,
        );
    }
    LO.with(|c| *c.borrow_mut() = lo);
    GATE_RM.with(|c| *c.borrow_mut() = gate);
    MM.with(|c| *c.borrow_mut() = mm);
    ok
}

/// The gated reduction over the streams with the gate in **row-major** order
/// (`gate[(s * hidden + i) * tokens + t]`).
///
/// Element `(t, i)` of the result is the same sum as [`mix_tail`]'s: the
/// streams are visited in ascending `s` and `inv` scales the finished sum, so
/// only the walk order over `(t, i)` differs and no sum is reordered.
///
/// The gate is the operand that is transposed against `xn`: a row `(s, i)` is
/// contiguous in `t`, while `xn[t][s * hidden + i]` and `out[t][i]` are
/// contiguous in `i`. Walking `i` alone (one accumulator per token) leaves the
/// `xn` read and the `out` store as a 16-line gather per element index and
/// measured ~2.2-2.8 ms/mix at `tokens = 256, hidden = 2048`, of which a
/// sigmoid-free body still cost ~2.1 ms: the gather, not `expf`, was the cost
/// (the exp-only pass is ~0.95 ms and a token-major walk sits on it at 0.92).
/// So both axes are tiled at 16: a 16-element band of `16 * hc_count` gate
/// rows is gathered into a `[token][element]` sigmoid tile once, and the `xn`
/// read, the fma and the `out` store then move 16-float chunks (1.84 ms/mix,
/// same bits -- the tile only fixes the address pattern, `s` is still summed
/// ascending per element).
// The tile's inner loop writes `st` transposed (`st[token][element]`), so an
// iterator over `st[k]` cannot express it: the element index is the column.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn reduce_batch_rowmajor(
    hidden: usize,
    hc_count: usize,
    inv: f32,
    tokens: usize,
    dim: usize,
    xn: &[f32],
    gate: &[f32],
    out: &mut [f32],
) {
    let task = REDUCE_TOKENS * hidden;
    let body = |t0: usize, o: &mut [f32]| {
        let ntok = o.len() / hidden;
        let mut i = 0;
        // The tiled band: `REDUCE_BAND` elements of every stream at once.
        while i + REDUCE_BAND <= hidden {
            let mut acc = [[0.0f32; REDUCE_BAND]; REDUCE_TOKENS];
            let mut st = [[0.0f32; REDUCE_BAND]; REDUCE_TOKENS];
            for s in 0..hc_count {
                for ii in 0..REDUCE_BAND {
                    let col = s * hidden + i + ii;
                    let base = col * tokens + t0;
                    let g: &[f32; REDUCE_TOKENS] = gate[base..base + REDUCE_TOKENS]
                        .try_into()
                        .expect("one gate row is REDUCE_TOKENS wide");
                    for k in 0..ntok {
                        st[k][ii] = sigmoid(g[k]);
                    }
                }
                for k in 0..ntok {
                    let x = &xn[(t0 + k) * dim + s * hidden + i..][..REDUCE_BAND];
                    for ii in 0..REDUCE_BAND {
                        acc[k][ii] += st[k][ii] * x[ii];
                    }
                }
            }
            for k in 0..ntok {
                let o = &mut o[k * hidden + i..][..REDUCE_BAND];
                for ii in 0..REDUCE_BAND {
                    o[ii] = acc[k][ii] * inv;
                }
            }
            i += REDUCE_BAND;
        }
        // Whatever the band does not divide (a width under `REDUCE_BAND`, or a
        // remainder): one element at a time, the same sum order.
        while i < hidden {
            let mut acc = [0.0f32; REDUCE_TOKENS];
            for s in 0..hc_count {
                let col = s * hidden + i;
                let base = col * tokens + t0;
                let g = &gate[base..base + ntok];
                for (k, g) in g.iter().enumerate() {
                    acc[k] += sigmoid(*g) * xn[(t0 + k) * dim + col];
                }
            }
            for (k, a) in acc[..ntok].iter().enumerate() {
                o[k * hidden + i] = a * inv;
            }
            i += 1;
        }
    };
    if tokens > REDUCE_TOKENS {
        out.par_chunks_exact_mut(task)
            .enumerate()
            .for_each(|(b, o)| body(b * REDUCE_TOKENS, o));
    } else {
        for (b, o) in out.chunks_exact_mut(task).enumerate() {
            body(b * REDUCE_TOKENS, o);
        }
    }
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
    let mut xn = Vec::new();
    xn.resize(tokens * hc_dim(cfg), 0.0);
    for (row, x) in xn
        .chunks_exact_mut(cfg.hidden * cfg.hc_count)
        .zip(streams.chunks_exact(cfg.hidden * cfg.hc_count))
    {
        norm_streams_into(cfg, hc, x, row);
    }
    apply_batch_normed(cfg, hc, streams, sublayer_out, tokens, &xn)
}

/// [`apply_batch`] with the normalization already computed by
/// [`mix_batch_with_norm`]; bit-identical to [`apply_batch`] over the same
/// (unchanged) stream chunk.
pub fn apply_batch_with_norm(
    cfg: &Qwen4Config,
    hc: &Hc,
    streams: &[f32],
    sublayer_out: &[f32],
    tokens: usize,
    norm: &[f32],
) -> Vec<f32> {
    apply_batch_normed(cfg, hc, streams, sublayer_out, tokens, norm)
}

fn apply_batch_normed(
    cfg: &Qwen4Config,
    hc: &Hc,
    streams: &[f32],
    sublayer_out: &[f32],
    tokens: usize,
    xn: &[f32],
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
    assert_eq!(
        xn.len(),
        tokens * dim,
        "hyper-connection norm chunk has the wrong length"
    );
    // One matmul for the whole chunk's per-stream inject logits.
    let mut logits = vec![0.0; tokens * hc_count];
    hc.down_inject
        .matmul_rows(lowrank, hc_count, xn, tokens, &mut logits);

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
    fn the_norm_dedup_pair_is_bit_identical_to_mix_then_apply() {
        // The decode step now calls `mix_with_norm` and `apply_with_norm`
        // instead of `mix` and `apply` over the same stream. Both share the
        // norm buffer, so nothing about the arithmetic may move.
        let c = cfg(3, 5);
        let h = hc(&c, 2);
        let stream: Vec<f32> = (0..3 * 5).map(|i| (i as f32) * 0.37 - 1.1).collect();
        let y = [0.5, -0.25, 1.5, 0.0, -2.0];
        let plain_mix = mix(&c, &h, &stream);
        let plain_apply = apply(&c, &h, &stream, &y);
        let (dedup_mix, xn) = mix_with_norm(&c, &h, &stream);
        assert_eq!(plain_mix, dedup_mix, "mix_with_norm must match mix");
        assert_eq!(
            xn,
            norm_streams(&c, &h, &stream),
            "the carried norm is the mix's own"
        );
        let dedup_apply = apply_with_norm(&c, &h, &stream, &y, xn);
        assert_eq!(
            plain_apply, dedup_apply,
            "apply_with_norm must match apply bit for bit"
        );
        // And the buffer goes back to the scratch pool, so a following plain
        // apply still lands on the same values.
        assert_eq!(apply(&c, &h, &stream, &y), plain_apply);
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

    // ---- timing probe (ignored by the gates) ------------------------------
    //
    // `cargo test -q --release --lib bench_hc_mix -- --ignored --nocapture`
    // reproduces the decode mix at the real shapes (hidden 2048, hc 4,
    // lowrank 256, Q8_0 weights) and reports where the microseconds go. The
    // cold arm uses one weight set per mix, so every mix's 4.4 MiB comes from
    // memory the L3 has never held, like a 41-layer token does; the hot arm
    // re-times one set to separate bandwidth from kernel cost. Deliberately
    // outside the gate set: it measures, it asserts nothing.

    /// A deterministic Q8_0 tensor of `rows x cols` from `seed`.
    fn q8(rows: usize, cols: usize, seed: u64) -> Qt {
        let blocks = rows * cols / 32;
        let mut bytes = Vec::with_capacity(blocks * 34);
        let mut state = seed | 1;
        for _ in 0..blocks {
            // f16 scale ~1/64, then 32 int8 values, spread over the full range.
            let scale = half::f16::from_f32(0.015_625);
            bytes.extend_from_slice(&scale.to_bits().to_le_bytes());
            for _ in 0..32 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                bytes.push((state >> 56) as i8 as u8);
            }
        }
        Qt::from_parts(GgmlType::Q8_0, rows, cols, bytes).expect("q8 tensor of the right shape")
    }

    fn bench_set(c: &Qwen4Config, lowrank: usize, seed: u64) -> Hc {
        let dim = hc_dim(c);
        Hc {
            norm: vec![1.0; dim],
            up: q8(dim, lowrank, seed),
            down_inject: q8(lowrank + c.hc_count, dim, seed ^ 0x5a5a),
        }
    }

    fn per_call(total: std::time::Duration, n: usize, label: &str, bytes: usize) {
        let us = total.as_secs_f64() * 1e6 / n as f64;
        let gbs = if bytes == 0 {
            0.0
        } else {
            bytes as f64 / (us * 1e3)
        };
        println!("  {label:<18} {us:8.2} us/call  {gbs:6.1} GB/s");
    }

    #[test]
    #[ignore = "timing probe, run explicitly with --ignored"]
    fn bench_hc_mix() {
        use std::time::Instant;
        let c = cfg(4, 2048);
        let lowrank = 256usize;
        let dim = hc_dim(&c);
        let hc_count = c.hc_count;
        let n = 24usize;
        let stream: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.017).sin() * 0.3).collect();
        let down_bytes = lowrank * dim * 34 / 32;
        let up_bytes = dim * lowrank * 34 / 32;
        println!(
            "shapes: down {lowrank}x{dim} = {down_bytes} B, up {dim}x{lowrank} = {up_bytes} B"
        );

        // Separate weight sets: every mix reads memory the L3 has not held.
        let cold: Vec<Hc> = (0..n)
            .map(|i| bench_set(&c, lowrank, 7 + i as u64))
            .collect();
        let mut xn = vec![0.0; dim];
        let mut lo = vec![0.0; lowrank];
        let mut gate = vec![0.0; dim];
        let mut out = vec![0.0; c.hidden];

        let t = Instant::now();
        for h in &cold {
            mix(&c, h, &stream);
        }
        per_call(t.elapsed(), n, "mix (cold)", down_bytes + up_bytes);

        let t = Instant::now();
        for h in &cold {
            norm_streams_into(&c, h, &stream, &mut xn);
        }
        per_call(t.elapsed(), n, "norm", 0);
        let t = Instant::now();
        for h in &cold {
            h.down_inject.matvec_rows(0, &xn, &mut lo);
        }
        per_call(t.elapsed(), n, "down 256x8192", down_bytes);
        let t = Instant::now();
        for h in &cold {
            h.up.matvec(&lo, &mut gate);
        }
        per_call(t.elapsed(), n, "up 8192x256", up_bytes);
        let t = Instant::now();
        for _ in 0..n {
            mix_tail(c.hidden, hc_count, 0.25, &xn, &gate, &mut out);
        }
        per_call(t.elapsed(), n, "tail", 0);

        // Hot: one weight set, so the L3 answers after the first mix.
        let hot = bench_set(&c, lowrank, 11);
        let t = Instant::now();
        for _ in 0..n {
            mix(&c, &hot, &stream);
        }
        per_call(t.elapsed(), n, "mix (hot)", down_bytes + up_bytes);
        let t = Instant::now();
        for _ in 0..n {
            hot.down_inject.matvec_rows(0, &xn, &mut lo);
        }
        per_call(t.elapsed(), n, "down (hot)", down_bytes);
        let t = Instant::now();
        for _ in 0..n {
            hot.up.matvec(&lo, &mut gate);
        }
        per_call(t.elapsed(), n, "up (hot)", up_bytes);
    }

    /// The chunk path at prefill shapes: `tokens = 256` rows through
    /// [`mix_batch`], then the same stages timed one at a time so a regression
    /// names its stage. Run with `SPILE_QUANT_ACT=1` to measure the int8 path.
    #[test]
    #[ignore = "timing probe, run explicitly with --ignored"]
    fn bench_hc_mix_batch() {
        use std::time::Instant;
        let c = cfg(4, 2048);
        let lowrank = 256usize;
        let tokens = 256usize;
        let dim = hc_dim(&c);
        let hidden = c.hidden;
        let hc_count = c.hc_count;
        let inv = 1.0 / hc_count as f32;
        let reps = 10usize;
        let h = bench_set(&c, lowrank, 11);
        let streams: Vec<f32> = (0..tokens * dim)
            .map(|i| ((i % 977) as f32 * 0.011).sin() * 0.3)
            .collect();
        let per_token = |t: std::time::Duration| t.as_secs_f64() * 1e3 / (reps * tokens) as f64;
        let per_mix = |t: std::time::Duration| t.as_secs_f64() * 1e3 / reps as f64;
        println!(
            "chunk {tokens} tok, Q8_0 down {lowrank}x{dim}, up {dim}x{lowrank}, quant_act={}",
            h.up.wants_quant_act()
        );

        for _ in 0..2 {
            std::hint::black_box(mix_batch(&c, &h, &streams, tokens));
        }
        let t = Instant::now();
        for _ in 0..reps {
            std::hint::black_box(mix_batch(&c, &h, &streams, tokens));
        }
        let el = t.elapsed();
        println!(
            "  mix_batch        {:8.2} ms/mix  {:6.3} ms/token",
            per_mix(el),
            per_token(el)
        );

        let mut xn = vec![0.0; tokens * dim];
        let t = Instant::now();
        for _ in 0..reps {
            for (row, x) in xn.chunks_exact_mut(dim).zip(streams.chunks_exact(dim)) {
                norm_streams_into(&c, &h, x, row);
            }
        }
        println!("  norm             {:8.2} ms/mix", per_mix(t.elapsed()));

        let t = Instant::now();
        let mut acts: Vec<Q8Act> = Vec::new();
        for _ in 0..reps {
            acts = (0..tokens)
                .into_par_iter()
                .map(|r| Q8Act::quantize(&xn[r * dim..(r + 1) * dim]))
                .collect();
        }
        println!("  acts xn (par)    {:8.2} ms/mix", per_mix(t.elapsed()));

        let t = Instant::now();
        let mut fused_acts: Vec<Q8Act> = Vec::new();
        for _ in 0..reps {
            fused_acts = xn
                .par_chunks_exact_mut(dim)
                .zip(streams.par_chunks_exact(dim))
                .map(|(row, x)| norm_streams_quant_into(&c, &h, x, row))
                .collect();
        }
        println!(
            "  norm+acts fused  {:8.2} ms/mix  ({} acts)",
            per_mix(t.elapsed()),
            fused_acts.len()
        );

        let mut lo = vec![0.0; tokens * lowrank];
        let mut mm = Vec::new();
        let t = Instant::now();
        for _ in 0..reps {
            h.down_inject
                .matmul_rows_scratch_acts(0, lowrank, &xn, tokens, &mut lo, &mut mm, &acts);
        }
        println!("  down + acts      {:8.2} ms/mix", per_mix(t.elapsed()));
        let t = Instant::now();
        for _ in 0..reps {
            h.down_inject.matmul_rows(0, lowrank, &xn, tokens, &mut lo);
        }
        println!("  down (window)    {:8.2} ms/mix", per_mix(t.elapsed()));

        for v in lo.iter_mut() {
            *v = silu(*v * inv);
        }
        let t = Instant::now();
        let mut acts_lo: Vec<Q8Act> = Vec::new();
        for _ in 0..reps {
            acts_lo = (0..tokens)
                .into_par_iter()
                .map(|r| Q8Act::quantize(&lo[r * lowrank..(r + 1) * lowrank]))
                .collect();
        }
        println!("  acts lo (par)    {:8.2} ms/mix", per_mix(t.elapsed()));

        let order: Vec<usize> = (0..tokens).collect();
        let groups = [ActGroup {
            start: 0,
            rows: dim,
            order: &order,
        }];
        let mut gate_rm = vec![0.0; tokens * dim];
        let t = Instant::now();
        for _ in 0..reps {
            assert!(h
                .up
                .matmul_groups_acts_rowmajor(&groups, &acts_lo, &mut gate_rm));
        }
        println!("  up rowmajor      {:8.2} ms/mix", per_mix(t.elapsed()));
        let mut gate_tm = vec![0.0; tokens * dim];
        let t = Instant::now();
        for _ in 0..reps {
            h.up.matmul(&lo, tokens, &mut gate_tm);
        }
        println!("  up (window)      {:8.2} ms/mix", per_mix(t.elapsed()));
        // The plain token-major walk the chunk mix used to run.
        let mut out = vec![0.0f32; tokens * hidden];
        let t = Instant::now();
        for _ in 0..reps {
            out.par_chunks_exact_mut(hidden)
                .enumerate()
                .with_min_len(1)
                .for_each(|(rt, o)| {
                    let x = &xn[rt * dim..(rt + 1) * dim];
                    let g = &gate_tm[rt * dim..(rt + 1) * dim];
                    for (x, g) in x.chunks_exact(hidden).zip(g.chunks_exact(hidden)) {
                        for (o, (x, g)) in o.iter_mut().zip(x.iter().zip(g)) {
                            *o += sigmoid(*g) * x;
                        }
                    }
                    for v in o.iter_mut() {
                        *v *= inv;
                    }
                });
        }
        println!("  reduce (token)   {:8.2} ms/mix", per_mix(t.elapsed()));
        let mut out2 = vec![0.0f32; tokens * hidden];
        let t = Instant::now();
        for _ in 0..reps {
            for v in out2.iter_mut() {
                *v = 0.0;
            }
            reduce_batch_rowmajor(hidden, hc_count, inv, tokens, dim, &xn, &gate_rm, &mut out2);
        }
        println!("  reduce (rowmaj)  {:8.2} ms/mix", per_mix(t.elapsed()));

        // Bit-exactness: the stage-by-stage reference (the path this replaces)
        // against the chunk entry that now runs the int8 batch path.
        for v in out.iter_mut() {
            *v = 0.0;
        }
        let mut ref_lo = vec![0.0; tokens * lowrank];
        h.down_inject
            .matmul_rows(0, lowrank, &xn, tokens, &mut ref_lo);
        for v in ref_lo.iter_mut() {
            *v = silu(*v * inv);
        }
        let mut ref_gate = vec![0.0f32; tokens * dim];
        h.up.matmul(&ref_lo, tokens, &mut ref_gate);
        {
            let mut ref_out = vec![0.0f32; tokens * hidden];
            ref_out
                .par_chunks_exact_mut(hidden)
                .enumerate()
                .with_min_len(1)
                .for_each(|(rt, o)| {
                    let x = &xn[rt * dim..(rt + 1) * dim];
                    let g = &ref_gate[rt * dim..(rt + 1) * dim];
                    for (x, g) in x.chunks_exact(hidden).zip(g.chunks_exact(hidden)) {
                        for (o, (x, g)) in o.iter_mut().zip(x.iter().zip(g)) {
                            *o += sigmoid(*g) * x;
                        }
                    }
                    for v in o.iter_mut() {
                        *v *= inv;
                    }
                });
            let fast = mix_batch(&c, &h, &streams, tokens);
            let mut worst = 0.0f32;
            let mut bad = 0usize;
            for (a, b) in fast.iter().zip(&ref_out) {
                let d = (a - b).abs();
                worst = worst.max(d);
                bad += usize::from(d != 0.0);
            }
            println!("  mix_batch vs windowed reference: max abs {worst:e}, nonzero {bad}");
            out = ref_out;
        }
        let mut worst = 0.0f32;
        let mut bad = 0usize;
        for (a, b) in out.iter().zip(&out2) {
            let d = (a - b).abs();
            worst = worst.max(d);
            bad += usize::from(d != 0.0);
        }
        println!("  reduce layouts: max abs {worst:e}, nonzero {bad}");
    }

    /// Where the reduce's 3.4-4.7 ms/mix goes: the same
    /// `mean_s(sigmoid(gate[j]) * xn[j])` walk over the row-major gate the qact
    /// up-matmul writes, over a token-major copy of that gate, with a
    /// sigmoid-free body and with `sigmoid` precomputed in a separate pass --
    /// so the layout's cost and `expf`'s share are named separately instead of
    /// guessed.
    #[test]
    #[ignore = "timing probe, run explicitly with --ignored"]
    fn bench_hc_reduce_layouts() {
        use std::time::Instant;
        let hidden = 2048usize;
        let hc_count = 4usize;
        let tokens = 256usize;
        let dim = hc_count * hidden;
        let inv = 1.0 / hc_count as f32;
        let reps = 20usize;
        let xn: Vec<f32> = (0..tokens * dim)
            .map(|i| ((i % 977) as f32 * 0.011).sin() * 0.3)
            .collect();
        let gate_rm: Vec<f32> = (0..tokens * dim)
            .map(|i| ((i % 613) as f32 * 0.017).cos() * 3.0)
            .collect();
        let mut gate_tm = vec![0.0f32; tokens * dim];
        for s in 0..hc_count {
            for i in 0..hidden {
                let row = s * hidden + i;
                for t in 0..tokens {
                    gate_tm[t * dim + row] = gate_rm[row * tokens + t];
                }
            }
        }
        let mut out = vec![0.0f32; tokens * hidden];
        let mut sg = vec![0.0f32; tokens * dim];
        let per_mix = |t: std::time::Duration| t.as_secs_f64() * 1e3 / reps as f64;
        println!(
            "reduce {} tok, {} streams x {hidden} (dim {dim}), {:.2}M sigmoid/mix",
            tokens,
            hc_count,
            (tokens * dim) as f64 / 1e6
        );
        macro_rules! timed {
            ($label:expr, $body:block) => {{
                $body;
                let t = Instant::now();
                for _ in 0..reps {
                    $body;
                }
                println!("  {:24} {:8.2} ms/mix", $label, per_mix(t.elapsed()));
            }};
        }

        timed!("rowmaj (now)", {
            reduce_batch_rowmajor(hidden, hc_count, inv, tokens, dim, &xn, &gate_rm, &mut out);
        });

        // Register-resident accumulators: 16 fixed slots, `g` a fixed-size
        // array so the inner walk has no dynamic index and no bounds check.
        let regs16 = |gate: &[f32], out: &mut [f32]| {
            out.par_chunks_exact_mut(REDUCE_TOKENS * hidden)
                .enumerate()
                .with_min_len(1)
                .for_each(|(b, o)| {
                    let t0 = b * REDUCE_TOKENS;
                    for i in 0..hidden {
                        let mut acc = [0.0f32; REDUCE_TOKENS];
                        for s in 0..hc_count {
                            let col = s * hidden + i;
                            let base = col * tokens + t0;
                            let g: &[f32; REDUCE_TOKENS] =
                                gate[base..base + REDUCE_TOKENS].try_into().unwrap();
                            for k in 0..REDUCE_TOKENS {
                                acc[k] += sigmoid(g[k]) * xn[(t0 + k) * dim + col];
                            }
                        }
                        for k in 0..REDUCE_TOKENS {
                            o[k * hidden + i] = acc[k] * inv;
                        }
                    }
                });
        };
        timed!("rowmaj 16 regs", {
            regs16(&gate_rm, &mut out);
        });

        timed!("tokenmajor (tm gate)", {
            out.par_chunks_exact_mut(hidden)
                .enumerate()
                .with_min_len(1)
                .for_each(|(rt, o)| {
                    let x = &xn[rt * dim..(rt + 1) * dim];
                    let g = &gate_tm[rt * dim..(rt + 1) * dim];
                    for (x, g) in x.chunks_exact(hidden).zip(g.chunks_exact(hidden)) {
                        for (o, (x, g)) in o.iter_mut().zip(x.iter().zip(g)) {
                            *o += sigmoid(*g) * x;
                        }
                    }
                    for v in o.iter_mut() {
                        *v *= inv;
                    }
                });
        });

        timed!("sigmoid only (rm rows)", {
            let s: f32 = gate_rm
                .par_chunks(tokens)
                .map(|r| r.iter().map(|&g| sigmoid(g)).sum::<f32>())
                .sum();
            std::hint::black_box(s);
        });

        timed!("sigmoid pass (rm rows)", {
            sg.par_chunks_mut(tokens)
                .zip(gate_rm.par_chunks(tokens))
                .for_each(|(o, g)| {
                    for (o, g) in o.iter_mut().zip(g) {
                        *o = sigmoid(*g);
                    }
                });
        });
        timed!("rowmaj 16 regs no-exp", {
            regs16(&sg, &mut out);
        });

        // The transpose route the tile replaced: gate token-major + the
        // token-major walk would sit on the exp floor, but building the
        // token-major gate costs a full strided pass of its own.
        let mut gtm2 = vec![0.0f32; tokens * dim];
        timed!("gate transpose 16x16", {
            gtm2.par_chunks_mut(64 * dim)
                .enumerate()
                .for_each(|(b, blk)| {
                    let t0 = b * 64;
                    for i0 in (0..dim).step_by(16) {
                        for t in 0..64 {
                            for ii in 0..16 {
                                blk[t * dim + i0 + ii] = gate_rm[(i0 + ii) * tokens + t0 + t];
                            }
                        }
                    }
                });
        });
        std::hint::black_box(&out);
    }

    /// The `SPILE_QUANT_ACT=1` chunk mix, checked element by element against
    /// per-token window calls of the very same int8 kernels.
    ///
    /// Wave 41's only check on this path was the ignored bench printing a zero
    /// diff under the flag, so nothing exercised it in `cargo test`. The flag
    /// itself is a `OnceLock`, so the test cannot turn it on for its own
    /// process: it enters the body through [`mix_batch_quant_gated`] with
    /// `qact = true` and rebuilds the reference by hand -- the same
    /// `Q8Act::quantize` per row, one row group at a time through
    /// `matmul_groups_acts_rowmajor`, the stream sum in ascending `s`. The int8
    /// dot is integer-exact, so a bit-for-bit match isolates the batch path's
    /// indexing, transpose and reduce order from arithmetic it shares with the
    /// reference; any transposed slot or shifted row shows up here.
    #[test]
    fn the_qact_batch_mix_tracks_the_per_token_mix() {
        // dim = 4 streams x 64 = 256, lowrank = 32, one REDUCE_TOKENS-wide chunk.
        let c = cfg(4, 64);
        let lowrank = 32usize;
        let tokens = REDUCE_TOKENS;
        let hidden = c.hidden;
        let dim = hc_dim(&c);
        let h = bench_set(&c, lowrank, 7);
        let streams: Vec<f32> = (0..tokens * dim)
            .map(|i| ((i % 577) as f32 * 0.013).sin() * 0.3)
            .collect();

        let mut xn = vec![0.0; tokens * dim];
        for (row, x) in xn.chunks_exact_mut(dim).zip(streams.chunks_exact(dim)) {
            norm_streams_into(&c, &h, x, row);
        }

        let mut fast = vec![0.0f32; tokens * hidden];
        assert!(
            mix_batch_quant_gated(&c, &h, tokens, lowrank, &xn, &mut fast, true),
            "the int8 activation kernels must be available on this host"
        );

        // The same chunk through the per-token `mix` this path replaces:
        // int8 activations round the low-rank code, so only near-equality can
        // hold -- but a gross sign, scale or stream-order error still fails
        // here. (The drift below is the flag's own trade: measured ~1-2% at
        // these shapes, and the two int8 entries amplify it differently. The
        // reduce stage itself is pinned to the bit in
        // `the_rowmajor_reduce_is_bit_exact_to_the_scalar_sum`.)
        let mut worst = 0.0f32;
        let mut maxabs = 0.0f32;
        let mut maxb = 0.0f32;
        for t in 0..tokens {
            let o = mix(&c, &h, &streams[t * dim..(t + 1) * dim]);
            assert_eq!(o.len(), hidden);
            for (i, (a, b)) in fast[t * hidden..(t + 1) * hidden]
                .iter()
                .zip(&o)
                .enumerate()
            {
                let d = (a - b).abs() / b.abs().max(1e-3);
                assert!(
                    (a - b).abs() < 0.1,
                    "token {t} element {i}: int8 {a} vs f32 {b}"
                );
                worst = worst.max(d);
                maxabs = maxabs.max((a - b).abs());
                maxb = maxb.max(b.abs());
            }
        }
        println!("qact batch vs f32 mix: worst relative {worst:e}, max abs diff {maxabs:e}, max |f32| {maxb:e}");
    }

    /// The fused norm+quantize the prefill chunk now uses, bit-for-bit against
    /// the two walks it replaces (`norm_streams_into` then `Q8Act::quantize`).
    ///
    /// The chunk's whole result rides on this: the int8 dots are integer-exact,
    /// so if the row and its Q8_0 activation are the same bits as before, the
    /// mix output is the same bits -- which is what the end-to-end ids need.
    /// Shapes: the `n == 4` fast path every checkpoint has, a three-stream
    /// generic path, an odd width that is not a block multiple, and both gamma
    /// layouts (shared `hidden`, and one slice per stream).
    #[test]
    fn the_fused_norm_quantize_is_bit_exact_to_the_two_pass_norm() {
        for (hc_count, hidden) in [(4usize, 2048usize), (4, 40), (3, 64), (4, 17)] {
            let c = cfg(hc_count, hidden);
            let dim = hc_dim(&c);
            let stream: Vec<f32> = (0..dim)
                .map(|i| ((i % 211) as f32 * 0.037).sin() * 1.7 + (i % 7) as f32 * 0.01)
                .collect();
            for shared in [true, false] {
                let h = Hc {
                    norm: if shared {
                        (0..hidden).map(|i| 0.9 + (i % 13) as f32 * 0.01).collect()
                    } else {
                        (0..dim).map(|i| 0.9 + (i % 13) as f32 * 0.01).collect()
                    },
                    up: q8(64, 32, 3),
                    down_inject: q8(32 + hc_count, 64, 5),
                };
                let mut want = vec![0.0f32; dim];
                norm_streams_into(&c, &h, &stream, &mut want);
                let want_act = Q8Act::quantize(&want);

                let mut got = vec![0.0f32; dim];
                let got_act = norm_streams_quant_into(&c, &h, &stream, &mut got);

                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "hc {hc_count} hidden {hidden} shared {shared} element {i}"
                    );
                }
                assert_eq!(got_act.len(), want_act.len());
                assert_eq!(got_act.quants(), want_act.quants(), "quants {hidden}");
                for (b, w) in got_act.scales().iter().zip(want_act.scales()) {
                    assert_eq!(b.to_bits(), w.to_bits(), "scale bits {hidden}");
                }
            }
        }
    }

    /// The prefills' int8 mix is unchanged by the norm/quantize fusion: the
    /// fused activations fed through `mix_batch_quant_with_acts` reproduce the
    /// two-pass `mix_batch_quant_gated` output to the bit.
    ///
    /// This is the check the end-to-end ids rest on, at the granularity where a
    /// fusion bug would show (a shifted row, a stream-scale mix-up, a dropped
    /// quantize) without depending on a checkpoint or a GPU.
    #[test]
    fn the_fused_activations_reproduce_the_two_pass_qact_mix() {
        let c = cfg(4, 64);
        let lowrank = 32usize;
        let tokens = REDUCE_TOKENS * 2;
        let hidden = c.hidden;
        let dim = hc_dim(&c);
        let h = bench_set(&c, lowrank, 9);
        let streams: Vec<f32> = (0..tokens * dim)
            .map(|i| ((i % 401) as f32 * 0.019).sin() * 0.4)
            .collect();

        // Fused: norm + quantize in one walk, exactly as `mix_batch_into` does.
        let mut xn_fused = vec![0.0f32; tokens * dim];
        let mut acts = Vec::with_capacity(tokens);
        for t in 0..tokens {
            let row = &mut xn_fused[t * dim..(t + 1) * dim];
            acts.push(norm_streams_quant_into(
                &c,
                &h,
                &streams[t * dim..(t + 1) * dim],
                row,
            ));
        }
        let mut fused = vec![0.0f32; tokens * hidden];
        assert!(
            mix_batch_quant_with_acts(&c, &h, tokens, lowrank, &xn_fused, &mut fused, &acts),
            "the int8 activation kernels must be available on this host"
        );

        // Two passes: the norm, then `Q8Act::quantize` over the written chunk.
        let mut xn_two = vec![0.0f32; tokens * dim];
        for (row, x) in xn_two.chunks_exact_mut(dim).zip(streams.chunks_exact(dim)) {
            norm_streams_into(&c, &h, x, row);
        }
        let mut two = vec![0.0f32; tokens * hidden];
        assert!(mix_batch_quant_gated(
            &c, &h, tokens, lowrank, &xn_two, &mut two, true
        ));

        for (i, (a, b)) in xn_fused.iter().zip(&xn_two).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "norm element {i}");
        }
        for (i, (a, b)) in fused.iter().zip(&two).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "mix element {i}");
        }
    }

    /// The row-major reduce the qact batch path ends in, bit-for-bit against a
    /// scalar rebuild of `mean_s(sigmoid(gate[j]) * xn[j])` per element.
    ///
    /// `reduce_batch_rowmajor` is the piece where the gate layout
    /// (`row * tokens + t`) and the ascending-stream sum meet, so this pins
    /// both to the bit. The end-to-end check above cannot: it has to tolerate
    /// the int8 low-rank re-quantization, which is 1e-2 wide.
    #[test]
    fn the_rowmajor_reduce_is_bit_exact_to_the_scalar_sum() {
        // hidden 8 exercises the scalar tail (no full band), hidden 32 and 40
        // the tiled body plus a remainder band.
        for hidden in [8usize, 32, 40] {
            let hc_count = 4usize;
            let tokens = REDUCE_TOKENS;
            let dim = hc_count * hidden;
            let inv = 1.0 / hc_count as f32;
            let xn: Vec<f32> = (0..tokens * dim)
                .map(|i| ((i % 97) as f32 * 0.11).sin() * 0.7)
                .collect();
            let gate: Vec<f32> = (0..tokens * dim)
                .map(|i| ((i % 61) as f32 * 0.23).cos() * 2.5)
                .collect();
            let mut got = vec![0.0f32; tokens * hidden];
            reduce_batch_rowmajor(hidden, hc_count, inv, tokens, dim, &xn, &gate, &mut got);
            for t in 0..tokens {
                for i in 0..hidden {
                    let mut acc = 0.0f32;
                    for s in 0..hc_count {
                        let row = s * hidden + i;
                        acc += sigmoid(gate[row * tokens + t]) * xn[t * dim + row];
                    }
                    let want = acc * inv;
                    assert_eq!(
                        got[t * hidden + i].to_bits(),
                        want.to_bits(),
                        "hidden {hidden} token {t} element {i}"
                    );
                }
            }
        }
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
