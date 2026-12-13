//! CUDA full-attention block core with a resident KV cache (feature `cuda`).
//!
//! One Qwen4 full-attention layer, device-resident: the packed q/k/v/o weights
//! and the whole `ctx`-row K/V cache live in VRAM for the life of the
//! sequence, and one token step moves only the block input and the block
//! output across the bus. The softmax and the weighted value sum (GQA) run in
//! `spile_attn_core`, compiled from `cuda_attention.cu` by NVRTC at
//! construction, so no `nvcc` is needed at build time.
//!
//! Device/host split, per step:
//!
//! | phase | where |
//! |---|---|
//! | `q`/`k`/`v` matvecs (F32/F16/Q4_0/Q8_0/Q6_K/Q5_K) | device, resident weights |
//! | per-head centred RMS norm of q and k | device (`spile_attn_prep`) |
//! | partial rotary cos/sin table | device, resident for every `pos < ctx` |
//! | rotary rotation of q and k | device (`spile_attn_prep`) |
//! | K/V row append | device-to-device (`spile_attn_append`) |
//! | GQA softmax + weighted V sum + sigmoid gate | device (`spile_attn_core`) |
//! | `o` matvec | device, resident weights |
//! | block input `x` up, block output `y` down | host bus |
//!
//! The rotary table is built on the host and uploaded once per construction,
//! not once per step. `theta.powf(...)` then `cos`/`sin` has no bit-identical
//! device twin, so the table has to come from the host; building all `ctx`
//! rows at `new` and indexing row `pos` through a `CudaView` keeps the exact
//! `f32` values the per-step upload used to carry (same expression, same
//! order) while removing two stream-ordered copies from every step. The cost
//! is `2 * ctx * rope_dim/2 * 4` bytes per layer, charged in
//! [`CudaAttn::bytes`] so placement stays honest.
//!
//! Out of scope: nothing. Two paths, chosen per step exactly where the CPU
//! reference chooses between them:
//!
//! - **Dense** when the indexer's budget covers every complete block
//!   (`visible / ratio <= indexer_top_k / ratio`), which is every step of a
//!   `compress_ratios = [1]` config with `indexer_top_k >= ctx`: the core reads
//!   the contiguous rows `0..len`, as it always did.
//! - **Sparse** otherwise: the pooled block keys live on the device, the scores
//!   and the top-block selection run on the device, and the core reads the
//!   selected cache rows through an index list (no gather, no copy). The
//!   indexer query is only projected on the steps that need it, mirroring
//!   `qwen4/attention.rs`'s lazy `q_idx`.

use crate::quant::GgmlType;
use crate::qwen4::hc::glue;
use crate::qwen4::{FullAttn, LayerKind, Qwen4Config};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, LaunchConfig, PinnedHostSlice, PushKernelArg,
};
use std::sync::Arc;

/// The kernel source, embedded so the binary is self-contained.
const SOURCE: &str = include_str!("cuda_attention.cu");

/// Threads per projection block: one warp-reduction tree over strided lanes,
/// same as `cuda.rs`.
const BLOCK: u32 = 256;
/// Grid is capped so a row count above the 2^31-1 block limit still runs; the
/// kernel strides over rows.
const MAX_GRID: u32 = 65535;
/// The core kernel keeps one score per visible row, plus the reduction tree.
/// The first [`SHARED_SCORES`] of them live in static shared memory (8192 + 256
/// slots = 33 KiB, inside the portable 48 KiB static limit); past that the
/// kernel reads and writes a per-head global scratch row instead, so the
/// softmax stays single-pass and the arithmetic is identical. Only VRAM
/// (`2 * ctx * kv_row * 4` bytes of K/V per layer) and the 32-bit token indices
/// bound a plan now, not the scratch.
const MAX_CTX: usize = 65536;
/// Visible rows whose scores fit the core kernel's static shared array.
const SHARED_SCORES: usize = 8192;

/// The core kernel's global score scratch: `n_heads` rows of `ctx` floats once
/// the visible rows outgrow the static array, otherwise a single placeholder
/// float the kernel never touches (`len <= ctx <= SHARED_SCORES`).
fn srow_len(c: &Qwen4Config, ctx: usize) -> usize {
    if ctx > SHARED_SCORES {
        c.n_heads * ctx
    } else {
        1
    }
}

/// Which `spile_weight` arm the kernel should take.
fn kind_of(t: GgmlType) -> Result<i32, String> {
    Ok(match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::Q4_0 => 2,
        GgmlType::Q8_0 => 3,
        GgmlType::Q6_K => 4,
        GgmlType::Q5_K => 5,
        t => return Err(format!("unsupported weight type {t:?}")),
    })
}

/// Per-phase wall milliseconds accumulated by [`CudaAttn::step`]. Indices:
/// 0 projections, 1 norm+rope, 2 KV append, 3 attention core, 4 o_proj,
/// 5 transfers (upload + readback).
pub type Phases = [f64; 6];

/// The resident sparse indexer of one attention block: the two indexer
/// projections, the pooled block keys, the scoring scratch and the selection
/// scratch.
///
/// Present only when the shape can actually go sparse, i.e. when some step's
/// complete-block count exceeds `indexer_top_k / ratio`. A dense config builds
/// none of it and pays nothing.
struct Indexer {
    w_q: CudaSlice<u8>,
    w_k: CudaSlice<u8>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    /// The raw indexer key of the current token, then the running block sum.
    key_raw: CudaSlice<f32>,
    pending: CudaSlice<f32>,
    /// One pooled key per complete block: `blocks * hd` floats.
    pooled: CudaSlice<f32>,
    /// The current indexer query, raw then normed and rotated.
    q_raw: CudaSlice<f32>,
    q: CudaSlice<f32>,
    /// Per-block scores, the selection bitmap, the ascending token list.
    scores: CudaSlice<f32>,
    mark: CudaSlice<i32>,
    tokens: CudaSlice<i32>,
    add: CudaFunction,
    pool: CudaFunction,
    score: CudaFunction,
    /// Parallel top-k: one thread per block ranks it, then a one-thread pass
    /// emits the ascending token list. `None` on an image without them, which
    /// keeps the single-thread `select` below.
    rank: Option<CudaFunction>,
    emit: Option<CudaFunction>,
    select: CudaFunction,
    core_sel: CudaFunction,
    q_row_bytes: i64,
    q_kind: i32,
    k_row_bytes: i64,
    k_kind: i32,
    heads: usize,
    hd: usize,
    /// `min(rope_dim/2, hd/2)`: how many indexer values the rotary turns.
    rope_half: usize,
    /// `indexer_top_k / ratio` complete blocks may be kept.
    budget: usize,
}

/// The compress ratio a resident plan must serve, and whether its indexer can
/// ever bite, from the config alone.
///
/// One plan serves one full-attention layer but `new` is not told which, so
/// every attention layer must agree on the ratio (a mixed model falls back to
/// CPU placement rather than running one layer with another's pooling).
/// `None` when the layers disagree or an indexer dimension is unusable.
fn index_ratio(c: &Qwen4Config) -> Option<usize> {
    if c.n_layers == 0 || c.indexer_key_dim == 0 || c.indexer_heads == 0 {
        return None;
    }
    let mut ratio = None;
    for i in 0..c.n_layers.saturating_sub(c.n_nextn) {
        if c.layer_kind(i) != LayerKind::Attention {
            continue;
        }
        let r = c.compress_ratios.get(i).copied().unwrap_or(0) as usize;
        match ratio {
            None => ratio = Some(r),
            Some(p) if p == r => {}
            Some(_) => return None,
        }
    }
    ratio
}

/// Does a plan with this ratio ever leave the dense path? The CPU keeps every
/// token while `visible / ratio <= indexer_top_k / ratio`, so the indexer only
/// matters when the *context* can exceed that budget.
fn needs_index(c: &Qwen4Config, ratio: usize, ctx: usize) -> bool {
    ratio != 0 && ctx / ratio > c.indexer_top_k / ratio
}

/// The whole rotary table for every position the plan can reach, as two
/// row-major `ctx x table` arrays: row `pos` holds the `(cos, sin)` pair that
/// position turns with.
///
/// The per-element expression is the one `step` used to run for a single
/// position (`theta.powf(-i/table)`, then `pos * freq` and `cos`/`sin` in
/// `f32`), so a resident row is bit-identical to the row that used to be
/// built and uploaded on the token that needed it. Hoisting the frequency out
/// of the position loop only removes redundant `powf` calls, not arithmetic.
fn rope_all(theta: f32, table: usize, ctx: usize) -> (Vec<f32>, Vec<f32>) {
    let mut freq = Vec::with_capacity(table);
    for i in 0..table {
        freq.push(theta.powf(-(i as f32) / table as f32));
    }
    let mut cos = Vec::with_capacity(ctx * table);
    let mut sin = Vec::with_capacity(ctx * table);
    for pos in 0..ctx {
        for &f in &freq {
            let angle = pos as f32 * f;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    (cos, sin)
}

/// One full-attention layer resident on the device.
pub struct CudaAttn {
    stream: Arc<CudaStream>,
    matvec: CudaFunction,
    prep: CudaFunction,
    append: CudaFunction,
    core: CudaFunction,
    /// Packed resident weights: q (optionally with gate rows), k, v, o.
    q_w: CudaSlice<u8>,
    k_w: CudaSlice<u8>,
    v_w: CudaSlice<u8>,
    o_w: CudaSlice<u8>,
    /// Block input, then the raw q projection (`q_row` or `2*q_row` wide).
    x: CudaSlice<f32>,
    qraw: CudaSlice<f32>,
    /// Normed and rotated queries, `n_heads * head_dim`.
    q: CudaSlice<f32>,
    /// The new key row raw, then normed and rotated: `n_kv_heads * head_dim`.
    krow: CudaSlice<f32>,
    kout: CudaSlice<f32>,
    /// The new value row, `n_kv_heads * head_dim`.
    vrow: CudaSlice<f32>,
    /// The resident cache: `ctx` rows of `n_kv_heads * head_dim`.
    kc: CudaSlice<f32>,
    vc: CudaSlice<f32>,
    /// Attention output before `o_proj`, then the block output.
    attn: CudaSlice<f32>,
    y: CudaSlice<f32>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    /// The whole rotary table, row-major `ctx x rope_table`: row `pos` is the
    /// `(cos, sin)` pair the step at that position turns with. Uploaded once
    /// per construction, so a step costs no rotary copy at all; the kernels
    /// read it through an offset view (`CudaView`), which keeps their indexing
    /// (`cos[i]` for `i < rope_half`) and therefore their arithmetic exactly
    /// as it was when the row was staged fresh every token.
    cos: CudaSlice<f32>,
    sin: CudaSlice<f32>,
    /// Pinned staging for the per-token host rows.
    ///
    /// A pageable htod/dtoh is not a plain async copy: the driver bounces it
    /// through an internal staging buffer and drains the stream before it
    /// starts, and the dtoh blocks until the copy lands. At ten attention
    /// steps per token this file used to do four such copies per step (block
    /// input, cos, sin, output row), each one a stream-wide bubble between
    /// kernels. The rotary pair is resident now; the block input and the
    /// output row stay pinned, so the only drain left is the explicit one the
    /// returned row requires.
    x_host: PinnedHostSlice<f32>,
    y_host: PinnedHostSlice<f32>,
    /// The core kernel's score row when `len` outgrows the static shared array:
    /// `n_heads` rows of `ctx` floats, one per query head.
    srow: CudaSlice<f32>,
    hidden: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_row: usize,
    ctx: usize,
    len: usize,
    /// Pairs of values the rotary actually turns: `min(rope_dim, head_dim)/2`.
    rope_half: usize,
    /// Length of the rotary table the reference builds: `rope_dim / 2`. The
    /// frequency denominator is this, never the (possibly smaller) pair count.
    rope_table: usize,
    eps: f32,
    q_rows: usize,
    q_row_bytes: i64,
    k_rows: usize,
    k_row_bytes: i64,
    v_rows: usize,
    v_row_bytes: i64,
    o_rows: usize,
    o_row_bytes: i64,
    q_kind: i32,
    k_kind: i32,
    v_kind: i32,
    o_kind: i32,
    block_dim: u32,
    /// The compress ratio this plan pools with (0 = no indexer at all).
    ratio: usize,
    /// `None` when the shape stays dense for every step: no indexer memory.
    idx: Option<Indexer>,
    /// Accumulated per-phase milliseconds; see [`Phases`].
    phases: Phases,
    /// When set, `step` synchronizes at every phase boundary so the phase
    /// numbers are execution time rather than submit time. Slower.
    sync_phases: bool,
    /// `SPILE_ATTN_TRACE` at construction: print the step's phase banners. Read
    /// once instead of three times per step.
    trace: bool,
    failed: bool,
}

impl std::fmt::Debug for CudaAttn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaAttn")
            .field("hidden", &self.hidden)
            .field("n_heads", &self.n_heads)
            .field("n_kv_heads", &self.n_kv_heads)
            .field("head_dim", &self.head_dim)
            .field("ctx", &self.ctx)
            .field("len", &self.len)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

/// Printed once per process: device identity and how long NVRTC took.
static ANNOUNCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Printed once per process: the resident rotary table's shape and cost, so a
/// run's log proves the per-step upload is gone rather than assuming it.
static ROPE_ANNOUNCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Host-side split of one `step`, gated by `SPILE_ATTN_HOST=1`.
///
/// `Phases` keeps one bucket for the whole device window, which cannot say
/// whether a millisecond went to a launch submit, a copy the driver made
/// synchronous, or the wait for the device. These four slots are the host
/// wall clock per step:
///
/// - `upload`: the block activation's htod copy;
/// - `rot`: the rotary table's htod copies - zero now that the table is
///   resident (the slot stays so the line's shape, and the A/B, do not move);
/// - `submit`: everything between the copies and the readback - pure submit
///   cost while `sync_phases` is off, which is the production setting;
/// - `readback`: dtoh plus the stream drain that makes the row valid.
///
/// One line per token's worth of attention steps, printed every
/// `ATTN_LAYERS` calls.
mod hostprof {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;
    use std::time::Instant;

    pub const UPLOAD: usize = 0;
    pub const ROT: usize = 1;
    pub const SUBMIT: usize = 2;
    pub const READBACK: usize = 3;
    pub const SLOTS: usize = 4;
    const NAMES: [&str; SLOTS] = ["upload", "rot", "submit", "readback"];
    /// Attention layers per token in Qwen4-35B-A3B; one report per token.
    const LAYERS: u64 = 10;

    static NS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static ON: OnceLock<bool> = OnceLock::new();

    #[inline]
    pub fn on() -> bool {
        *ON.get_or_init(|| std::env::var_os("SPILE_ATTN_HOST").is_some())
    }

    #[inline]
    pub fn add(slot: usize, since: Instant) {
        NS[slot].fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
    }

    /// Count one step; every `LAYERS` steps print the running per-token means.
    pub fn tick() {
        let n = CALLS.fetch_add(1, Relaxed) + 1;
        if !n.is_multiple_of(LAYERS) {
            return;
        }
        let mut line = format!("attn.host tokens={} ", n / LAYERS);
        let mut total = 0.0f64;
        for (slot, name) in NAMES.iter().enumerate() {
            let us = NS[slot].load(Relaxed) as f64 / 1e3 / (n / LAYERS) as f64;
            total += us;
            line.push_str(&format!("{name}={us:.2}us/token "));
        }
        eprintln!("{line}total={total:.2}us/token");
    }
}

/// Split the host wall clock into the four [`hostprof`] slots.
struct HostSplit {
    live: bool,
    at: std::time::Instant,
}

impl HostSplit {
    fn new() -> Self {
        Self {
            live: hostprof::on(),
            at: std::time::Instant::now(),
        }
    }

    /// Charge the time since the last call to `slot` and restart the clock.
    #[inline]
    fn charge(&mut self, slot: usize) {
        if self.live {
            hostprof::add(slot, self.at);
            self.at = std::time::Instant::now();
        }
    }
}

/// One PTX image per architecture: a model builds one of these per
/// full-attention layer and NVRTC is the expensive half, so the image and its
/// loaded module are shared process-wide through [`crate::cuda_common`].
impl CudaAttn {
    /// The bytes the layer would own: four packed projections, the resident
    /// KV cache and every scratch buffer.
    ///
    /// The cache term is the number that prices the design:
    /// `2 * n_kv_heads * head_dim * ctx * 4` bytes per layer.
    pub fn bytes(c: &Qwen4Config, w: &FullAttn, ctx: usize) -> Option<usize> {
        let hd = c.head_dim;
        let kv_row = c.n_kv_heads * hd;
        let q_row = c.n_heads * hd;
        if hd == 0
            || c.n_heads == 0
            || c.n_kv_heads == 0
            || !c.n_heads.is_multiple_of(c.n_kv_heads)
            || !ctx.is_power_of_two()
            || !(2..=MAX_CTX).contains(&ctx)
            || c.hidden == 0
            || hd > 4096
            || kv_row > 65535
            || q_row > 65535
            || !c.eps.is_finite()
            || c.eps <= 0.
        {
            return None;
        }
        // Sparse indexer / QSA: a config that pools blocks or keeps fewer than
        // `ctx` tokens is supported as long as the indexer is representable and
        // every attention layer agrees on the ratio, because the device now
        // reproduces `select_tokens` instead of attending densely.
        let ratio = index_ratio(c)?;
        let sparse = needs_index(c, ratio, ctx);
        if sparse {
            let idx_hd = c.indexer_key_dim;
            if idx_hd > 4096
                || c.indexer_heads == 0
                || w.idx_q.rows() != c.indexer_heads * idx_hd
                || w.idx_k.rows() != idx_hd
                || w.idx_q.cols() != c.hidden
                || w.idx_k.cols() != c.hidden
                || w.idx_q_norm.len() != idx_hd
                || w.idx_k_norm.len() != idx_hd
                || ratio == 0
            {
                return None;
            }
        }
        if w.q.cols() != c.hidden
            || w.k.cols() != c.hidden
            || w.v.cols() != c.hidden
            || w.o.cols() != q_row
            || w.o.rows() != c.hidden
            || w.k.rows() != kv_row
            || w.v.rows() != kv_row
            || !(w.q.rows() == q_row || w.q.rows() == 2 * q_row)
            || w.q_norm.len() != hd
            || w.k_norm.len() != hd
        {
            return None;
        }
        let mut weights = w.q.data().len().next_multiple_of(4)
            + w.k.data().len().next_multiple_of(4)
            + w.v.data().len().next_multiple_of(4)
            + w.o.data().len().next_multiple_of(4);
        // x + qraw + q + krow + vrow + kc + vc + attn + y + norms + rope + srow
        //
        // The rotary term is the *whole* `ctx x rope_table` pair, not one row:
        // both tables are resident from construction so no step uploads one.
        let table = (c.rope_dim / 2).max(1);
        let mut floats = c.hidden
            + 2 * q_row
            + 2 * kv_row
            + kv_row
            + 2 * ctx * kv_row
            + 2 * q_row
            + 2 * hd
            + 2 * ctx * table
            + srow_len(c, ctx);
        if sparse {
            let idx_hd = c.indexer_key_dim;
            let blocks = ctx / ratio;
            weights +=
                w.idx_q.data().len().next_multiple_of(4) + w.idx_k.data().len().next_multiple_of(4);
            // key_raw + pending + pooled + q_raw + q + scores
            // (the block-start rotary row is a view of the resident table)
            floats += idx_hd + idx_hd + blocks * idx_hd + 2 * c.indexer_heads * idx_hd + blocks;
            // mark (blocks i32) + tokens (ctx + 1 i32)
            floats += blocks + ctx + 1;
        }
        (4 * floats).checked_add(weights)
    }

    pub fn new(cfg: &Qwen4Config, w: &FullAttn, ctx: usize, budget: usize) -> Result<Self, String> {
        let need = Self::bytes(cfg, w, ctx).ok_or("unsupported attention shape")?;
        if need > budget {
            return Err("attention block exceeds CUDA budget".into());
        }
        let hd = cfg.head_dim;
        let q_row = cfg.n_heads * hd;
        let kv_row = cfg.n_kv_heads * hd;
        let q_rows = w.q.rows();
        let block_dim = hd.next_power_of_two().clamp(32, BLOCK as usize) as u32;
        let rope_half = (cfg.rope_dim / 2).min(hd / 2);
        let rope_table = (cfg.rope_dim / 2).max(1);
        let (q_kind, k_kind, v_kind, o_kind) = (
            kind_of(w.q.ty())?,
            kind_of(w.k.ty())?,
            kind_of(w.v.ty())?,
            kind_of(w.o.ty())?,
        );

        // One device for the whole process: every attention block shares the
        // context and the loaded image instead of paying its own NVRTC compile.
        let shared = crate::cuda_common::shared()?;
        let dev = &shared.ctx;
        let (maj, min) = shared.cc;
        // Created stream, not the legacy default: capture on the null stream
        // fails CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, and this block issues
        // ~10 kernels per token (the obvious graph-capture target). The factory
        // also disables cudarc's per-slice event tracking: one stream owns
        // every slice in this block, so the tracking only produces waits on
        // events recorded before `begin_capture`, which the driver rejects as
        // CUDA_ERROR_STREAM_CAPTURE_ISOLATION on the first captured launch.
        //
        // `SPILE_DEVICE_TOKEN_MB` swaps that per-component stream for the one
        // process-wide token stream, so this block serializes on the same
        // stream as the output heads instead of racing a second queue onto a
        // device that only ever runs one block at a time.
        let stream = crate::cuda::token_stream(dev)?;
        let (module, compiled) = crate::cuda_common::module_cached(
            SOURCE,
            dev,
            shared.cc,
            &[],
            &crate::cuda_common::archs(shared.cc),
        )?;
        let func = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| format!("CUDA symbol {name}: {e}"))
        };
        let matvec = func("spile_attn_matvec")?;
        let prep = func("spile_attn_prep")?;
        let append = func("spile_attn_append")?;
        let core = func("spile_attn_core")?;
        let ratio = index_ratio(cfg).ok_or("unsupported indexer shape")?;
        let sparse = needs_index(cfg, ratio, ctx);

        let upload = |bytes: &[u8]| {
            stream
                .clone_htod(bytes)
                .map_err(|e| format!("CUDA weights: {e}"))
        };
        let floats = |v: &[f32]| {
            stream
                .clone_htod(v)
                .map_err(|e| format!("CUDA params: {e}"))
        };
        let zeros = |n: usize| {
            stream
                .alloc_zeros::<f32>(n)
                .map_err(|e| format!("CUDA buffer: {e}"))
        };
        let q_w = upload(w.q.data())?;
        let k_w = upload(w.k.data())?;
        let v_w = upload(w.v.data())?;
        let o_w = upload(w.o.data())?;
        let x = zeros(cfg.hidden)?;
        let qraw = zeros(q_rows)?;
        let q = zeros(q_row)?;
        let krow = zeros(kv_row)?;
        let kout = zeros(kv_row)?;
        let vrow = zeros(kv_row)?;
        let kc = zeros(ctx * kv_row)?;
        let vc = zeros(ctx * kv_row)?;
        let attn = zeros(q_row)?;
        let y = zeros(cfg.hidden)?;
        let q_norm = floats(&w.q_norm)?;
        let k_norm = floats(&w.k_norm)?;
        // The rotary table is resident for the whole context: built here once
        // (same `f32` expression the per-token path used) and uploaded once
        // per layer, so a step reads the row it needs through a view.
        let (cos_tab, sin_tab) = rope_all(cfg.theta, rope_table, ctx);
        let cos = floats(&cos_tab)?;
        let sin = floats(&sin_tab)?;
        drop((cos_tab, sin_tab));
        let srow = zeros(srow_len(cfg, ctx))?;
        // Pinned staging: plain (not write-combined) so the dtoh readback is
        // not slowed by the WC mapping, matching the DeltaNet block.
        let pinned = |n: usize| crate::cuda_common::pinned_f32(dev, n);
        let x_host = pinned(cfg.hidden)?;
        let y_host = pinned(cfg.hidden)?;

        // The sparse indexer, only when some step can overflow its budget.
        let idx = if sparse {
            let ihd = cfg.indexer_key_dim;
            let heads = cfg.indexer_heads;
            let blocks = ctx / ratio;
            let rh = (cfg.rope_dim / 2).min(ihd / 2);
            let (iq, ik) = (&w.idx_q, &w.idx_k);
            let izeros = |n: usize| {
                stream
                    .clone()
                    .alloc_zeros::<i32>(n)
                    .map_err(|e| format!("CUDA buffer: {e}"))
            };
            Some(Indexer {
                w_q: upload(iq.data())?,
                w_k: upload(ik.data())?,
                q_norm: floats(&w.idx_q_norm)?,
                k_norm: floats(&w.idx_k_norm)?,
                key_raw: zeros(ihd)?,
                pending: zeros(ihd)?,
                pooled: zeros(blocks * ihd)?,
                q_raw: zeros(heads * ihd)?,
                q: zeros(heads * ihd)?,
                scores: zeros(blocks)?,
                mark: izeros(blocks)?,
                tokens: izeros(ctx + 1)?,
                add: func("spile_attn_idx_add")?,
                pool: func("spile_attn_idx_pool")?,
                score: func("spile_attn_idx_score")?,
                rank: module.load_function("spile_attn_idx_rank").ok(),
                emit: module.load_function("spile_attn_idx_emit").ok(),
                select: func("spile_attn_idx_select")?,
                core_sel: func("spile_attn_core_sel")?,
                q_row_bytes: (iq.data().len() / iq.rows()) as i64,
                q_kind: kind_of(iq.ty())?,
                k_row_bytes: (ik.data().len() / ik.rows()) as i64,
                k_kind: kind_of(ik.ty())?,
                heads,
                hd: ihd,
                rope_half: rh,
                budget: cfg.indexer_top_k / ratio,
            })
        } else {
            None
        };

        if !ANNOUNCED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let name = dev.name().unwrap_or_else(|_| "unknown CUDA device".into());
            match compiled {
                Some(ms) => eprintln!(
                    "CUDA attention: {name} (sm_{maj}{min}), NVRTC {ms:.0} ms, hidden {}, {}q/{}kv heads, ctx {ctx}",
                    cfg.hidden, cfg.n_heads, cfg.n_kv_heads
                ),
                None => eprintln!(
                    "CUDA attention: {name} (sm_{maj}{min}), PTX cached, hidden {}, {}q/{}kv heads, ctx {ctx}",
                    cfg.hidden, cfg.n_heads, cfg.n_kv_heads
                ),
            }
        }

        if !ROPE_ANNOUNCED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "CUDA attention: rotary table resident, {ctx} positions x {rope_table} entries, {:.2} MB per layer, no per-step rotary upload",
                (2 * ctx * rope_table * 4) as f64 / (1 << 20) as f64
            );
        }

        Ok(Self {
            stream,
            matvec,
            prep,
            append,
            core,
            q_w,
            k_w,
            v_w,
            o_w,
            x,
            qraw,
            q,
            krow,
            kout,
            vrow,
            kc,
            vc,
            attn,
            y,
            q_norm,
            k_norm,
            cos,
            sin,
            x_host,
            y_host,
            srow,
            hidden: cfg.hidden,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: hd,
            kv_row,
            ctx,
            len: 0,
            rope_half,
            rope_table,
            eps: cfg.eps,
            q_rows,
            q_row_bytes: (w.q.data().len() / q_rows) as i64,
            k_rows: w.k.rows(),
            k_row_bytes: (w.k.data().len() / w.k.rows()) as i64,
            v_rows: w.v.rows(),
            v_row_bytes: (w.v.data().len() / w.v.rows()) as i64,
            o_rows: w.o.rows(),
            o_row_bytes: (w.o.data().len() / w.o.rows()) as i64,
            q_kind,
            k_kind,
            v_kind,
            o_kind,
            block_dim,
            ratio,
            idx,
            phases: [0.; 6],
            sync_phases: false,
            trace: std::env::var("SPILE_ATTN_TRACE").is_ok(),
            failed: false,
        })
    }

    /// Positions held: the next [`step`](Self::step) must run at exactly this
    /// position.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The per-phase milliseconds accumulated so far. See [`Phases`].
    pub fn phases(&self) -> Phases {
        self.phases
    }

    /// Synchronize at every phase boundary so [`phases`](Self::phases) is
    /// execution time instead of submit time. Off by default: it serializes
    /// the stream and costs a few hundred microseconds per token.
    pub fn set_sync_phases(&mut self, on: bool) {
        self.sync_phases = on;
    }

    /// Zero the position counter. The cached rows are not cleared - they are
    /// overwritten before they are read, exactly as the CPU cache's are.
    pub fn reset(&mut self) {
        self.len = 0;
        // The pooled rows past the rewound length are overwritten before they
        // are read, but the running block sum is not: clear it so the first
        // block of the new sequence is the mean of its own keys only.
        if let Some(ix) = &mut self.idx {
            let _ = self.stream.memset_zeros(&mut ix.pending);
        }
    }

    /// One token through the block. `None` on a CUDA error, a non-finite row,
    /// or a position that is not the next one - the caller's signal to fall
    /// back to `qwen4::attention::forward` on the CPU.
    pub fn step(&mut self, x: &[f32], pos: usize) -> Option<Vec<f32>> {
        if self.failed || x.len() != self.hidden || pos != self.len || pos >= self.ctx {
            return None;
        }
        // A driver-level panic must not take the generation loop down with it.
        let attempt =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.attempt(x, pos)));
        match attempt {
            Ok(Ok(y)) => {
                self.len = pos + 1;
                Some(y)
            }
            Ok(Err(e)) => {
                eprintln!("CUDA attention failed: {e}");
                self.failed = true;
                None
            }
            Err(_) => {
                eprintln!("CUDA attention panicked");
                self.failed = true;
                None
            }
        }
    }

    fn attempt(&mut self, x: &[f32], pos: usize) -> Result<Vec<f32>, String> {
        let stream = self.stream.clone();
        let len = pos + 1;
        let mut now = std::time::Instant::now();
        let mut hs = HostSplit::new();

        // 0. Upload the block input and run the three projections. All four
        //    matvecs read the same resident `x`; nothing round-trips.
        if self.trace {
            eprintln!("attn step {pos}: upload");
        }
        // Pinned staging write, then one async copy: pageable htod would drain
        // the stream (and wait out the previous layer's kernels) before it
        // even started.
        self.x_host
            .as_mut_slice()
            .map_err(|e| format!("CUDA pinned x: {e}"))?
            .copy_from_slice(x);
        stream
            .memcpy_htod(&self.x_host, &mut self.x)
            .map_err(|e| format!("CUDA upload: {e}"))?;
        hs.charge(hostprof::UPLOAD);
        if self.sync_phases {
            stream
                .synchronize()
                .map_err(|e| format!("CUDA sync: {e}"))?;
        }
        self.phases[5] += now.elapsed().as_secs_f64() * 1e3;
        now = std::time::Instant::now();

        {
            let cols = self.hidden as i32;
            let (qr, kr, vr) = (self.q_rows as i32, self.k_rows as i32, self.v_rows as i32);
            let (qrb, krb, vrb) = (self.q_row_bytes, self.k_row_bytes, self.v_row_bytes);
            let (qk, kk, vk) = (self.q_kind, self.k_kind, self.v_kind);
            let mut l = stream.launch_builder(&self.matvec);
            l.arg(&self.q_w)
                .arg(&self.x)
                .arg(&mut self.qraw)
                .arg(&cols)
                .arg(&qrb)
                .arg(&qk)
                .arg(&qr);
            // SAFETY: grid, block and every argument match the kernel
            // signature and the buffers were sized from the same shapes.
            unsafe { l.launch(cfg_for(qr)) }.map_err(|e| format!("CUDA launch: {e}"))?;
            let mut l = stream.launch_builder(&self.matvec);
            l.arg(&self.k_w)
                .arg(&self.x)
                .arg(&mut self.krow)
                .arg(&cols)
                .arg(&krb)
                .arg(&kk)
                .arg(&kr);
            unsafe { l.launch(cfg_for(kr)) }.map_err(|e| format!("CUDA launch: {e}"))?;
            let mut l = stream.launch_builder(&self.matvec);
            l.arg(&self.v_w)
                .arg(&self.x)
                .arg(&mut self.vrow)
                .arg(&cols)
                .arg(&vrb)
                .arg(&vk)
                .arg(&vr);
            unsafe { l.launch(cfg_for(vr)) }.map_err(|e| format!("CUDA launch: {e}"))?;
        }
        if self.sync_phases {
            stream
                .synchronize()
                .map_err(|e| format!("CUDA sync: {e}"))?;
        }
        if self.trace {
            eprintln!("attn step {pos}: projections ok");
        }
        self.phases[0] += now.elapsed().as_secs_f64() * 1e3;
        now = std::time::Instant::now();

        // 1. Rotary: the table is resident, so this step only takes the two offset
        //    views of row `pos` and runs the device-side per-head norm and
        //    rotation of q and k. The table is `rope_dim / 2` entries wide;
        //    `rope_half` of them turn (`min(rope_dim, head_dim) / 2`).
        let table = self.rope_table;
        let half = self.rope_half;
        let prof = glue::on();
        let t_rope = prof.then(std::time::Instant::now);
        let off = pos * table;
        let cos = self.cos.slice(off..off + table);
        let sin = self.sin.slice(off..off + table);
        if let Some(t) = t_rope {
            glue::add(glue::ATTN_ROPE_TABLE, t);
        }
        hs.charge(hostprof::ROT);
        {
            let hd = self.head_dim as i32;
            let rh = half as i32;
            let eps = self.eps;
            let gate_stride = if self.q_rows == 2 * self.n_heads * self.head_dim {
                2 * hd
            } else {
                hd
            };
            let qcfg = LaunchConfig {
                grid_dim: (self.n_heads as u32, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l = stream.launch_builder(&self.prep);
            l.arg(&self.qraw)
                .arg(&gate_stride)
                .arg(&self.q_norm)
                .arg(&cos)
                .arg(&sin)
                .arg(&mut self.q)
                .arg(&hd)
                .arg(&hd)
                .arg(&rh)
                .arg(&eps);
            unsafe { l.launch(qcfg) }.map_err(|e| format!("CUDA launch q prep: {e}"))?;
            let kcfg = LaunchConfig {
                grid_dim: (self.n_kv_heads as u32, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l = stream.launch_builder(&self.prep);
            l.arg(&self.krow)
                .arg(&hd)
                .arg(&self.k_norm)
                .arg(&cos)
                .arg(&sin)
                .arg(&mut self.kout)
                .arg(&hd)
                .arg(&hd)
                .arg(&rh)
                .arg(&eps);
            unsafe { l.launch(kcfg) }.map_err(|e| format!("CUDA launch k prep: {e}"))?;
        }
        if self.sync_phases {
            stream
                .synchronize()
                .map_err(|e| format!("CUDA sync: {e}"))?;
        }
        if self.trace {
            eprintln!("attn step {pos}: prep ok");
        }
        self.phases[1] += now.elapsed().as_secs_f64() * 1e3;
        now = std::time::Instant::now();

        // 2. Append the new rows to the resident cache.
        {
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            let pos64 = pos as i64;
            let kv_row = self.kv_row as i32;
            let mut l = stream.launch_builder(&self.append);
            l.arg(&self.kout)
                .arg(&self.vrow)
                .arg(&mut self.kc)
                .arg(&mut self.vc)
                .arg(&pos64)
                .arg(&kv_row);
            unsafe { l.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        }
        // 2b. Sparse indexer. Pool the block key when this token completes a block,
        //     and project the indexer query only when the visible blocks exceed
        //     the budget - the CPU reference's lazy `q_idx`.
        let mut sparse = false;
        let mut n_sel = len;
        if let Some(ix) = self.idx.as_mut() {
            let matvec = self.matvec.clone();
            let prep = self.prep.clone();
            let cols = self.hidden as i32;
            let ihd = ix.hd as i32;
            {
                let rows = ix.hd as i32;
                let mut l = stream.launch_builder(&matvec);
                l.arg(&ix.w_k)
                    .arg(&self.x)
                    .arg(&mut ix.key_raw)
                    .arg(&cols)
                    .arg(&ix.k_row_bytes)
                    .arg(&ix.k_kind)
                    .arg(&rows);
                unsafe { l.launch(cfg_for(rows)) }.map_err(|e| format!("CUDA launch: {e}"))?;
            }
            {
                let cfg = LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut l = stream.launch_builder(&ix.add);
                l.arg(&mut ix.pending).arg(&ix.key_raw).arg(&ihd);
                unsafe { l.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
            }
            if len.is_multiple_of(self.ratio) {
                // The pooled key turns at the block-start position, not at this
                // token's: the same resident table, one row earlier.
                let half = ix.rope_half;
                let start = len - self.ratio;
                let boff = start * table;
                let bcos = self.cos.slice(boff..boff + table);
                let bsin = self.sin.slice(boff..boff + table);
                let cfg = LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                };
                let block = (len / self.ratio - 1) as i64;
                let rh = half as i32;
                let ratio = self.ratio as f32;
                let eps = self.eps;
                let mut l = stream.launch_builder(&ix.pool);
                l.arg(&mut ix.pending)
                    .arg(&ix.k_norm)
                    .arg(&bcos)
                    .arg(&bsin)
                    .arg(&mut ix.pooled)
                    .arg(&block)
                    .arg(&ihd)
                    .arg(&rh)
                    .arg(&ratio)
                    .arg(&eps);
                unsafe { l.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
            }
            let blocks = len / self.ratio;
            sparse = blocks > ix.budget;
            if sparse {
                let rows = (ix.heads * ix.hd) as i32;
                let mut l = stream.launch_builder(&matvec);
                l.arg(&ix.w_q)
                    .arg(&self.x)
                    .arg(&mut ix.q_raw)
                    .arg(&cols)
                    .arg(&ix.q_row_bytes)
                    .arg(&ix.q_kind)
                    .arg(&rows);
                unsafe { l.launch(cfg_for(rows)) }.map_err(|e| format!("CUDA launch: {e}"))?;
                let qcfg = LaunchConfig {
                    grid_dim: (ix.heads as u32, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                };
                let rh = ix.rope_half as i32;
                let eps = self.eps;
                let mut l = stream.launch_builder(&prep);
                l.arg(&ix.q_raw)
                    .arg(&ihd)
                    .arg(&ix.q_norm)
                    .arg(&cos)
                    .arg(&sin)
                    .arg(&mut ix.q)
                    .arg(&ihd)
                    .arg(&ihd)
                    .arg(&rh)
                    .arg(&eps);
                unsafe { l.launch(qcfg) }.map_err(|e| format!("CUDA launch: {e}"))?;

                // The selection always keeps exactly `budget` blocks plus the
                // incomplete tail, so the visible count is known here; only the
                // identity of the blocks is decided on the device.
                n_sel = ix.budget * self.ratio + len % self.ratio;
                let nb = blocks as i32;
                let scfg = LaunchConfig {
                    grid_dim: (blocks.div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let heads = ix.heads as i32;
                let mut l = stream.launch_builder(&ix.score);
                l.arg(&ix.q)
                    .arg(&ix.pooled)
                    .arg(&mut ix.scores)
                    .arg(&nb)
                    .arg(&ihd)
                    .arg(&heads);
                unsafe { l.launch(scfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
                let sel_cfg = LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                };
                let budget = ix.budget as i32;
                let ratio = self.ratio as i32;
                let visible = len as i32;
                if let (Some(rank), Some(emit)) = (ix.rank.as_ref(), ix.emit.as_ref()) {
                    let rcfg = LaunchConfig {
                        grid_dim: (blocks.div_ceil(256) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut l = stream.launch_builder(rank);
                    l.arg(&ix.scores).arg(&mut ix.mark).arg(&nb).arg(&budget);
                    unsafe { l.launch(rcfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
                    let mut l = stream.launch_builder(emit);
                    l.arg(&ix.mark)
                        .arg(&mut ix.tokens)
                        .arg(&nb)
                        .arg(&ratio)
                        .arg(&visible);
                    unsafe { l.launch(sel_cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
                } else {
                    let mut l = stream.launch_builder(&ix.select);
                    l.arg(&mut ix.scores)
                        .arg(&mut ix.mark)
                        .arg(&mut ix.tokens)
                        .arg(&nb)
                        .arg(&budget)
                        .arg(&ratio)
                        .arg(&visible);
                    unsafe { l.launch(sel_cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
                }
            }
        }
        if self.sync_phases {
            stream
                .synchronize()
                .map_err(|e| format!("CUDA sync: {e}"))?;
        }
        self.phases[2] += now.elapsed().as_secs_f64() * 1e3;
        now = std::time::Instant::now();

        // 3. GQA softmax over the visible rows, value sum, sigmoid gate. Sparse
        //    steps read the rows named by the device-built token list; dense
        //    steps read the contiguous prefix, as before.
        {
            let n = if sparse { n_sel } else { len };
            let cfg = LaunchConfig {
                grid_dim: (self.n_heads as u32, 1, 1),
                block_dim: (self.block_dim, 1, 1),
                shared_mem_bytes: 0,
            };
            let has_gate = self.q_rows == 2 * self.n_heads * self.head_dim;
            let gate_off = if has_gate { self.head_dim as i32 } else { -1 };
            let gate_stride = if has_gate {
                2 * self.head_dim as i32
            } else {
                0
            };
            let (nh, nk, hd) = (
                self.n_heads as i32,
                self.n_kv_heads as i32,
                self.head_dim as i32,
            );
            let kv_row = self.kv_row as i32;
            let n = n as i32;
            let scale = 1.0 / (self.head_dim as f32).sqrt();
            match &self.idx {
                Some(ix) if sparse => {
                    let mut l = stream.launch_builder(&ix.core_sel);
                    l.arg(&self.q)
                        .arg(&self.kc)
                        .arg(&self.vc)
                        .arg(&self.qraw)
                        .arg(&gate_off)
                        .arg(&gate_stride)
                        .arg(&mut self.attn)
                        .arg(&nh)
                        .arg(&nk)
                        .arg(&hd)
                        .arg(&kv_row)
                        .arg(&n)
                        .arg(&scale)
                        .arg(&ix.tokens)
                        .arg(&mut self.srow);
                    unsafe { l.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
                }
                _ => {
                    let mut l = stream.launch_builder(&self.core);
                    l.arg(&self.q)
                        .arg(&self.kc)
                        .arg(&self.vc)
                        .arg(&self.qraw)
                        .arg(&gate_off)
                        .arg(&gate_stride)
                        .arg(&mut self.attn)
                        .arg(&nh)
                        .arg(&nk)
                        .arg(&hd)
                        .arg(&kv_row)
                        .arg(&n)
                        .arg(&scale)
                        .arg(&mut self.srow);
                    unsafe { l.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
                }
            }
        }
        if self.sync_phases {
            stream
                .synchronize()
                .map_err(|e| format!("CUDA sync: {e}"))?;
        }
        self.phases[3] += now.elapsed().as_secs_f64() * 1e3;
        now = std::time::Instant::now();

        // 4. y = o @ attn, then read the block output back.
        {
            let cols = (self.n_heads * self.head_dim) as i32;
            let rows = self.o_rows as i32;
            let row_bytes = self.o_row_bytes;
            let kind = self.o_kind;
            let mut l = stream.launch_builder(&self.matvec);
            l.arg(&self.o_w)
                .arg(&self.attn)
                .arg(&mut self.y)
                .arg(&cols)
                .arg(&row_bytes)
                .arg(&kind)
                .arg(&rows);
            unsafe { l.launch(cfg_for(rows)) }.map_err(|e| format!("CUDA launch: {e}"))?;
        }
        self.phases[4] += now.elapsed().as_secs_f64() * 1e3;
        now = std::time::Instant::now();
        hs.charge(hostprof::SUBMIT);

        stream
            .memcpy_dtoh(&self.y, &mut self.y_host)
            .map_err(|e| format!("CUDA readback: {e}"))?;
        // The one drain a step actually needs: the row is not valid on the host
        // until the copy lands. Pinned on both sides keeps it a single async
        // copy plus this wait, instead of a bounce buffer plus a stream drain
        // before the copy could even start.
        stream
            .synchronize()
            .map_err(|e| format!("CUDA readback: {e}"))?;
        hs.charge(hostprof::READBACK);
        hostprof::tick();
        self.phases[5] += now.elapsed().as_secs_f64() * 1e3;
        let _ = now;

        let y = self
            .y_host
            .as_slice()
            .map_err(|e| format!("CUDA readback: {e}"))?;
        debug_assert_eq!(y.len(), self.hidden);

        if y.iter().all(|v| v.is_finite()) {
            Ok(y.to_vec())
        } else {
            Err("non-finite output".into())
        }
    }
}

/// A projection launch: one block per row, strided past the block limit.
fn cfg_for(rows: i32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((rows as usize).min(MAX_GRID as usize) as u32, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::attention::{self, AttnCache};
    use crate::tensor::Qt;

    fn qt(rows: usize, cols: usize, vals: Vec<f32>) -> Qt {
        assert_eq!(vals.len(), rows * cols);
        let bytes = vals.iter().flat_map(|f| f.to_le_bytes()).collect();
        Qt::from_parts(GgmlType::F32, rows, cols, bytes).unwrap()
    }

    /// Deterministic pseudo-random weights in `[-0.5, 0.5)`.
    fn fill(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32) - 0.5
            })
            .collect()
    }

    /// A dense-attention config: one compress block per token and a top-k at
    /// least the context, so the CPU indexer keeps every key and
    /// `attention::forward` *is* dense attention.
    fn cfg_at(
        hidden: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        idx_dim: usize,
        ctx: usize,
    ) -> Qwen4Config {
        Qwen4Config {
            n_layers: 1,
            hidden,
            n_heads,
            n_kv_heads,
            head_dim,
            value_dim: head_dim,
            rope_dim: head_dim,
            rope_sections: vec![1, 1, 0, 0],
            theta: 10_000.0,
            eps: 1e-6,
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
            recurrent: vec![false],
            full_attn_interval: 1,
            hc_count: 1,
            hc_lowrank: 1,
            indexer_heads: 1,
            indexer_key_dim: idx_dim,
            indexer_top_k: ctx,
            compress_ratios: vec![1],
            ple_layers: vec![],
            ple_ngram: 0,
            ple_heads_per_ngram: 0,
            ple_conv: 0,
            ple_embd: 0,
            ple_eos: 0,
            ctx,
            vocab: 2,
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            ple_layer_multipliers: Vec::new(),
        }
    }

    fn weights(c: &Qwen4Config, gate: bool, seed: u32) -> FullAttn {
        let q_row = c.n_heads * c.head_dim;
        let kv_row = c.n_kv_heads * c.head_dim;
        let q_rows = if gate { 2 * q_row } else { q_row };
        FullAttn {
            q: qt(q_rows, c.hidden, fill(q_rows * c.hidden, seed)),
            k: qt(kv_row, c.hidden, fill(kv_row * c.hidden, seed + 1)),
            v: qt(kv_row, c.hidden, fill(kv_row * c.hidden, seed + 2)),
            o: qt(c.hidden, q_row, fill(c.hidden * q_row, seed + 3)),
            // Centred norms: 1 + w with w near zero, so 1 + w is near 1.
            q_norm: fill(c.head_dim, seed + 4).iter().map(|v| v * 0.1).collect(),
            k_norm: fill(c.head_dim, seed + 5).iter().map(|v| v * 0.1).collect(),
            idx_q: qt(
                c.indexer_key_dim,
                c.hidden,
                fill(c.indexer_key_dim * c.hidden, seed + 6),
            ),
            idx_k: qt(
                c.indexer_key_dim,
                c.hidden,
                fill(c.indexer_key_dim * c.hidden, seed + 7),
            ),
            idx_q_norm: vec![0.; c.indexer_key_dim],
            idx_k_norm: vec![0.; c.indexer_key_dim],
        }
    }

    fn input(pos: usize, hidden: usize) -> Vec<f32> {
        (0..hidden)
            .map(|j| ((pos as f32) * 0.37 + (j as f32) * 0.11).sin())
            .collect()
    }

    fn medians(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    }

    /// 8 tokens through both paths, then a 20-token residency run whose last
    /// output must match a fresh CPU pass over the same 20 tokens.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_attention_matches_cpu() {
        let c = cfg_at(128, 4, 2, 32, 8, 64);
        let w = weights(&c, true, 11);
        let mut gpu = CudaAttn::new(&c, &w, c.ctx, 64 << 20).expect("CudaAttn::new");
        gpu.set_sync_phases(std::env::var("SPILE_ATTN_TRACE").is_ok());
        let mut cpu = AttnCache::new(&c, c.ctx);

        let mut worst_rel = 0.0f64;
        let mut worst_abs = 0.0f64;
        for pos in 0..8 {
            let x = input(pos, c.hidden);
            let want = attention::forward(&c, &w, &x, pos, &mut cpu);
            let got = gpu.step(&x, pos).expect("step");
            assert_eq!(got.len(), c.hidden);
            assert!(got.iter().all(|v| v.is_finite()));
            for (a, b) in got.iter().zip(&want) {
                worst_abs = worst_abs.max((a - b).abs() as f64);
                worst_rel = worst_rel.max(((a - b).abs() / (1.0 + b.abs())) as f64);
            }
        }
        println!("8-token max abs {worst_abs:.3e}  max rel/large {worst_rel:.3e}");
        assert!(worst_rel < 1e-4, "8-token divergence {worst_rel:.3e}");
        assert!(
            worst_abs < 1e-3,
            "8-token absolute divergence {worst_abs:.3e}"
        );

        // Residency: one CudaAttn fed 20 tokens must agree with a CPU cache
        // that saw the same 20 tokens in one uninterrupted pass.
        let mut gpu = CudaAttn::new(&c, &w, c.ctx, 64 << 20).expect("CudaAttn::new");
        let mut last = Vec::new();
        let mut worst_20 = 0.0f64;
        let mut fresh = AttnCache::new(&c, c.ctx);
        let mut want_last = Vec::new();
        for pos in 0..20 {
            let x = input(pos, c.hidden);
            last = gpu.step(&x, pos).expect("step");
            assert_eq!(gpu.len(), pos + 1);
            let want = attention::forward(&c, &w, &x, pos, &mut fresh);
            for (a, b) in last.iter().zip(&want) {
                worst_20 = worst_20.max(((a - b).abs() / (1.0 + b.abs())) as f64);
            }
            if pos == 19 {
                want_last = want;
            }
        }
        let d = last
            .iter()
            .zip(&want_last)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("20-token residency: max abs {d:.3e}, worst rel/large {worst_20:.3e}");
        assert!(worst_20 < 1e-4, "20-token divergence {worst_20:.3e}");
        assert_eq!(gpu.len(), 20);

        // reset() rewinds to an empty cache and repeats position 0 exactly.
        let first = {
            let x = input(0, c.hidden);
            let mut fresh = CudaAttn::new(&c, &w, c.ctx, 64 << 20).expect("CudaAttn::new");
            fresh.step(&x, 0).expect("step")
        };
        gpu.reset();
        assert!(gpu.is_empty());
        let again = gpu.step(&input(0, c.hidden), 0).expect("step after reset");
        assert_eq!(again, first, "reset must reproduce position 0");
    }

    /// The fixture config has `rope_dim == head_dim` and a gated q_proj, so it
    /// cannot catch an assumption about either. This one is partial rotary
    /// (16 of 24 values), a q_proj with no gate rows, and a 3:1 group.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_attention_partial_rope_no_gate() {
        let mut c = cfg_at(96, 6, 2, 24, 8, 16);
        c.rope_dim = 16;
        let w = weights(&c, false, 31);
        assert_eq!(
            w.q.rows(),
            c.n_heads * c.head_dim,
            "q_proj must have no gate rows"
        );
        let mut gpu = CudaAttn::new(&c, &w, c.ctx, 32 << 20).expect("CudaAttn::new");
        let mut cpu = AttnCache::new(&c, c.ctx);
        let mut worst = 0.0f64;
        for pos in 0..12 {
            let x = input(pos, c.hidden);
            let want = attention::forward(&c, &w, &x, pos, &mut cpu);
            let got = gpu.step(&x, pos).expect("step");
            for (a, b) in got.iter().zip(&want) {
                worst = worst.max(((a - b).abs() / (1.0 + b.abs())) as f64);
            }
        }
        println!("partial-rope/no-gate 12-token worst rel/large {worst:.3e}");
        assert!(worst < 1e-4, "divergence {worst:.3e}");
    }

    /// The shape gate now admits the sparse indexer and still refuses what the
    /// kernels cannot run: shapes outside the bounds, a mixed-ratio model (one
    /// resident plan serves one pooling ratio), and indexer weights that do not
    /// match the config.
    #[test]
    fn sparse_indexer_shapes_are_supported() {
        let mut c = cfg_at(128, 4, 2, 32, 8, 64);
        let w = weights(&c, true, 13);
        assert!(CudaAttn::bytes(&c, &w, c.ctx).is_some(), "dense");
        for (ratio, top_k) in [(8u32, 16usize), (4, 8), (2, 4), (1, 16)] {
            c.compress_ratios = vec![ratio];
            c.indexer_top_k = top_k;
            assert!(
                CudaAttn::bytes(&c, &w, c.ctx).is_some(),
                "ratio {ratio} top_k {top_k} must be placeable"
            );
        }
        // A budget that still covers every block stays the dense fast path.
        c.compress_ratios = vec![8];
        c.indexer_top_k = c.ctx;
        assert!(CudaAttn::bytes(&c, &w, c.ctx).is_some(), "dense ratio 8");

        // Mixed ratios: one plan cannot serve two pooling ratios.
        c.indexer_top_k = 8;
        c.n_layers = 2;
        c.recurrent = vec![false, false];
        c.compress_ratios = vec![4, 8];
        assert!(CudaAttn::bytes(&c, &w, c.ctx).is_none(), "mixed ratios");
        c.n_layers = 1;
        c.recurrent = vec![false];
        c.compress_ratios = vec![8];

        // Indexer weights that disagree with the config.
        let mut bad = weights(&c, true, 13);
        bad.idx_q = qt(4, c.hidden, fill(4 * c.hidden, 5));
        assert!(CudaAttn::bytes(&c, &bad, c.ctx).is_none(), "idx_q rows");

        // The dense-path bounds still apply.
        c.compress_ratios = vec![8];
        assert!(
            CudaAttn::bytes(&c, &w, 48).is_none(),
            "non-power-of-two ctx"
        );
        assert!(CudaAttn::bytes(&c, &w, 2 * MAX_CTX).is_none(), "ctx bound");
    }

    /// Host mirror of the device indexer internals: pooled keys, scores, and the
    /// selected token list must agree before the attention outputs can.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn sparse_indexer_internals_match_host() {
        fn sdot(a: &[f32], b: &[f32]) -> f32 {
            a.iter().zip(b).map(|(x, y)| x * y).sum()
        }
        fn norm(x: &mut [f32], w: &[f32], eps: f32) {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for (v, wi) in x.iter_mut().zip(w) {
                *v = *v * inv * (1.0 + wi);
            }
        }
        fn rot(x: &mut [f32], hd: usize, cos: &[f32], sin: &[f32]) {
            let half = cos.len().min(hd / 2);
            for head in x.chunks_exact_mut(hd) {
                let (lo, hi) = head.split_at_mut(half);
                for ((c, s), (x0, x1)) in cos.iter().zip(sin).zip(lo.iter_mut().zip(hi)) {
                    let (a, b) = (*x0, *x1);
                    *x0 = a * c - b * s;
                    *x1 = b * c + a * s;
                }
            }
        }
        fn tables(rot_n: usize, theta: f32, pos: usize) -> (Vec<f32>, Vec<f32>) {
            let half = rot_n / 2;
            (0..half)
                .map(|i| {
                    let f = theta.powf(-(i as f32) / half as f32);
                    (pos as f32 * f).cos()
                })
                .zip((0..half).map(|i| {
                    let f = theta.powf(-(i as f32) / half as f32);
                    (pos as f32 * f).sin()
                }))
                .unzip()
        }

        let ratio = 4usize;
        let top_k = 8usize;
        let mut c = cfg_at(128, 4, 2, 32, 8, 64);
        c.compress_ratios = vec![ratio as u32];
        c.indexer_top_k = top_k;
        let w = weights(&c, true, 45);
        let ihd = c.indexer_key_dim;
        let mut gpu = CudaAttn::new(&c, &w, c.ctx, 64 << 20).expect("CudaAttn::new");

        let mut pending = vec![0.0f32; ihd];
        let mut pooled: Vec<f32> = Vec::new();
        let steps = 12;
        for pos in 0..steps {
            let x = input(pos, c.hidden);
            gpu.step(&x, pos).expect("step");
            let mut key = vec![0.0f32; ihd];
            w.idx_k.matvec(&x, &mut key);
            for (p, k) in pending.iter_mut().zip(&key) {
                *p += k;
            }
            let len = pos + 1;
            if len % ratio == 0 {
                for v in &mut pending {
                    *v /= ratio as f32;
                }
                norm(&mut pending, &w.idx_k_norm, c.eps);
                let (bc, bs) = tables(c.rope_dim, c.theta, len - ratio);
                rot(&mut pending, ihd, &bc, &bs);
                pooled.extend_from_slice(&pending);
                pending.fill(0.0);
            }
            let blocks = len / ratio;
            let budget = top_k / ratio;
            if blocks <= budget {
                continue;
            }
            let mut q_idx = vec![0.0f32; c.indexer_heads * ihd];
            w.idx_q.matvec(&x, &mut q_idx);
            for h in q_idx.chunks_exact_mut(ihd) {
                norm(h, &w.idx_q_norm, c.eps);
            }
            let (qc, qs) = tables(c.rope_dim, c.theta, pos);
            rot(&mut q_idx, ihd, &qc, &qs);

            let mut scores = vec![0.0f32; blocks];
            for (b, s) in scores.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for qh in q_idx.chunks_exact(ihd) {
                    acc += sdot(qh, &pooled[b * ihd..(b + 1) * ihd]).max(0.0);
                }
                *s = acc / (ihd as f32).sqrt();
            }
            let mut order: Vec<usize> = (0..blocks).collect();
            let (kept, _, _) = order.select_nth_unstable_by(budget, |&a, &b| {
                scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
            });
            let mut want: Vec<usize> = kept
                .iter()
                .flat_map(|&b| b * ratio..(b + 1) * ratio)
                .collect();
            want.extend(blocks * ratio..len);

            // The device's own view of the same step.
            let ix = gpu.idx.as_ref().expect("indexer");
            let mut dtok = vec![0i32; want.len()];
            let mut dsc = vec![0.0f32; blocks];
            let mut dpool = vec![0.0f32; blocks * ihd];
            let stream = gpu.stream.clone();
            stream
                .memcpy_dtoh(&ix.tokens.slice(..want.len()), &mut dtok)
                .expect("tokens");
            {
                let src = ix.scores.slice(..blocks);
                stream.memcpy_dtoh(&src, &mut dsc).expect("scores");
            }
            let src = ix.pooled.slice(..blocks * ihd);
            stream.memcpy_dtoh(&src, &mut dpool).expect("pooled");
            let mut dq = vec![0.0f32; c.indexer_heads * ihd];
            let src = ix.q.slice(..c.indexer_heads * ihd);
            stream.memcpy_dtoh(&src, &mut dq).expect("q");

            let d: Vec<usize> = dtok.iter().map(|&t| t as usize).collect();
            println!("pos {pos} len {len} blocks {blocks} budget {budget}");
            println!("  host tokens {want:?}\n  dev  tokens {d:?}");
            println!(
                "  host pooled {:?}\n  dev  pooled {:?}",
                &pooled[..blocks * ihd],
                &dpool[..blocks * ihd]
            );
            println!("  host scores {scores:?}\n  dev  scores {dsc:?}");
            println!(
                "  host q[0..4] {:?}\n  dev  q[0..4] {:?}",
                &q_idx[..4],
                &dq[..4]
            );
            assert_eq!(d, want, "pos {pos}: selected token list");
        }
    }

    /// The parallel top-k (`idx_rank` + `idx_emit`) against the original
    /// single-thread scan, on fixtures where only five distinct scores appear
    /// over 300 blocks: the selected block set and the ascending token list must
    /// be identical, tie-breaking by lowest block index included. (A NaN score
    /// is not in the fixture: the old kernel returns an empty token list when a
    /// NaN block is the last one standing, so it has no meaningful reference
    /// behaviour there; the parallel path skips NaN and keeps the real set.)
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn sparse_index_select_parallel_matches_reference() {
        let mut c = cfg_at(128, 4, 2, 32, 8, 64);
        c.compress_ratios = vec![4];
        c.indexer_top_k = 8;
        let w = weights(&c, true, 53);
        let gpu = CudaAttn::new(&c, &w, c.ctx, 64 << 20).expect("CudaAttn::new");
        let (rank, emit, select) = {
            let ix = gpu.idx.as_ref().expect("indexer");
            (
                ix.rank.as_ref().expect("rank kernel").clone(),
                ix.emit.as_ref().expect("emit kernel").clone(),
                ix.select.clone(),
            )
        };
        let stream = gpu.stream.clone();
        let blocks = 300usize; // more blocks than one rank launch covers thinly
        let ratio = 4i32;
        let visible = blocks as i32 * ratio + 3;
        let nb = blocks as i32;
        for (case, budget) in [(0u32, 40i32), (1, 1), (2, 299)] {
            let mut s = 0x9e37_79b9u32 ^ case;
            for _ in 0..8 {
                let scores: Vec<f32> = (0..blocks)
                    .map(|_| {
                        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                        // Five distinct values over 300 blocks: ties are the
                        // common case, and 0.0 is a real score, not a hole.
                        ((s >> 28) % 5) as f32 * 0.25 - 0.5
                    })
                    .collect();
                let mut dsc = stream.clone_htod(&scores).unwrap();
                let mut dmark = stream.clone_htod(&vec![0i32; blocks]).unwrap();
                let mut dtok = stream.clone_htod(&vec![0i32; visible as usize]).unwrap();
                let cfgs = |n: u32| LaunchConfig {
                    grid_dim: (n, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                // Reference: one thread.
                let mut l = stream.launch_builder(&select);
                l.arg(&mut dsc)
                    .arg(&mut dmark)
                    .arg(&mut dtok)
                    .arg(&nb)
                    .arg(&budget)
                    .arg(&ratio)
                    .arg(&visible);
                unsafe { l.launch(cfgs(1)) }.expect("select");
                let mut rmark = vec![0i32; blocks];
                let mut rtok = vec![0i32; visible as usize];
                stream.memcpy_dtoh(&dmark, &mut rmark).unwrap();
                stream.memcpy_dtoh(&dtok, &mut rtok).unwrap();
                // Parallel: rank, then emit. Fresh scores, fresh marks.
                let psc = stream.clone_htod(&scores).unwrap();
                let mut pmark = stream.clone_htod(&vec![0i32; blocks]).unwrap();
                let mut ptok = stream.clone_htod(&vec![0i32; visible as usize]).unwrap();
                let mut l = stream.launch_builder(&rank);
                l.arg(&psc).arg(&mut pmark).arg(&nb).arg(&budget);
                unsafe { l.launch(cfgs(blocks.div_ceil(256) as u32)) }.expect("rank");
                let single = LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut l = stream.launch_builder(&emit);
                l.arg(&pmark)
                    .arg(&mut ptok)
                    .arg(&nb)
                    .arg(&ratio)
                    .arg(&visible);
                unsafe { l.launch(single) }.expect("emit");
                let mut gmark = vec![0i32; blocks];
                let mut gtok = vec![0i32; visible as usize];
                stream.memcpy_dtoh(&pmark, &mut gmark).unwrap();
                stream.memcpy_dtoh(&ptok, &mut gtok).unwrap();
                assert_eq!(gmark, rmark, "budget {budget}: selected set");
                if gtok != rtok {
                    let i = gtok
                        .iter()
                        .zip(&rtok)
                        .position(|(a, b)| a != b)
                        .unwrap_or(0);
                    let nz = |v: &Vec<i32>| v.iter().take_while(|&&t| t != 0 || false).count();
                    println!(
                        "budget {budget}: token list differs at {i}: par {:?} ref {:?} (len-first-zero {})",
                        &gtok[i.saturating_sub(4)..(i + 5).min(gtok.len())],
                        &rtok[i.saturating_sub(4)..(i + 5).min(rtok.len())],
                        nz(&rtok)
                    );
                }
                assert_eq!(gtok, rtok, "budget {budget}: token list");
            }
        }
    }

    /// Latency of the selection itself at the serve shape: 8192 pooled blocks
    /// (ctx 65536, ratio 8) and a budget of 64, the scan `laneB` flagged as the
    /// large-ctx ceiling. Times the old one-thread scan against `idx_rank` +
    /// `idx_emit`.
    #[test]
    #[ignore = "perf bench, requires CUDA hardware"]
    fn sparse_index_select_latency() {
        let mut c = cfg_at(128, 4, 2, 32, 8, 65536);
        c.compress_ratios = vec![8];
        c.indexer_top_k = 512;
        let w = weights(&c, true, 59);
        let gpu = CudaAttn::new(&c, &w, c.ctx, 512 << 20).expect("CudaAttn::new");
        let (rank, emit, select) = {
            let ix = gpu.idx.as_ref().expect("indexer");
            (
                ix.rank.as_ref().expect("rank kernel").clone(),
                ix.emit.as_ref().expect("emit kernel").clone(),
                ix.select.clone(),
            )
        };
        let stream = gpu.stream.clone();
        let blocks = 8192usize;
        let budget = 64i32;
        let ratio = 8i32;
        let visible = blocks as i32 * ratio;
        let nb = blocks as i32;
        let scores: Vec<f32> = (0..blocks)
            .map(|b| ((b * 2654435761) % 1000) as f32 * 1e-3)
            .collect();
        let mut dsc = stream.clone_htod(&scores).unwrap();
        let mut dmark = stream.clone_htod(&vec![0i32; blocks]).unwrap();
        let mut dtok = stream.clone_htod(&vec![0i32; visible as usize]).unwrap();
        let mut pmark = stream.clone_htod(&vec![0i32; blocks]).unwrap();
        let mut ptok = stream.clone_htod(&vec![0i32; visible as usize]).unwrap();
        let rcfg = LaunchConfig {
            grid_dim: (blocks.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let single = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut old = Vec::new();
        let mut new = Vec::new();
        for _ in 0..10 {
            stream.synchronize().unwrap();
            let t = std::time::Instant::now();
            let mut l = stream.launch_builder(&select);
            l.arg(&mut dsc)
                .arg(&mut dmark)
                .arg(&mut dtok)
                .arg(&nb)
                .arg(&budget)
                .arg(&ratio)
                .arg(&visible);
            unsafe { l.launch(single) }.unwrap();
            stream.synchronize().unwrap();
            old.push(t.elapsed().as_secs_f64() * 1e6);
            let t = std::time::Instant::now();
            let mut l = stream.launch_builder(&rank);
            l.arg(&dsc).arg(&mut pmark).arg(&nb).arg(&budget);
            unsafe { l.launch(rcfg) }.unwrap();
            let mut l = stream.launch_builder(&emit);
            l.arg(&pmark)
                .arg(&mut ptok)
                .arg(&nb)
                .arg(&ratio)
                .arg(&visible);
            unsafe { l.launch(single) }.unwrap();
            stream.synchronize().unwrap();
            new.push(t.elapsed().as_secs_f64() * 1e6);
        }
        let om = medians(old);
        let nm = medians(new);
        println!(
            "idx_select {blocks} blocks, budget {budget}: serial {om:.1} us, rank+emit {nm:.1} us, {:.1}x",
            om / nm
        );
        assert!(nm < om);
    }

    /// Sparse indexer against the CPU reference: pooled block keys, the top-block
    /// budget and the incomplete tail. `ratio` 4 and 8, budgets that bite after
    /// one block and after several, and runs long enough to cross many blocks
    /// and end inside a partial one.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_attention_sparse_matches_cpu() {
        for (ratio, top_k, ctx, steps) in [
            (4u32, 8usize, 64usize, 50usize),
            (4, 4, 64, 40),
            (8, 16, 64, 50),
            (8, 4, 32, 30),
        ] {
            let mut c = cfg_at(128, 4, 2, 32, 8, ctx);
            c.compress_ratios = vec![ratio];
            c.indexer_top_k = top_k;
            let w = weights(&c, true, 41 + ratio);
            assert!(
                CudaAttn::bytes(&c, &w, ctx).is_some(),
                "ratio {ratio} top_k {top_k} must be placeable"
            );
            let mut gpu = CudaAttn::new(&c, &w, ctx, 64 << 20).expect("CudaAttn::new");
            let mut cpu = AttnCache::new(&c, ctx);
            let mut worst = 0.0f64;
            let mut worst_abs = 0.0f64;
            let mut sparse_from = None;
            for pos in 0..steps {
                let x = input(pos, c.hidden);
                let want = attention::forward(&c, &w, &x, pos, &mut cpu);
                let got = gpu.step(&x, pos).expect("step");
                assert_eq!(got.len(), c.hidden);
                if sparse_from.is_none() && (pos + 1) / ratio as usize > top_k / ratio as usize {
                    sparse_from = Some(pos + 1);
                }
                for (a, b) in got.iter().zip(&want) {
                    worst_abs = worst_abs.max((a - b).abs() as f64);
                    worst = worst.max(((a - b).abs() / (1.0 + b.abs())) as f64);
                }
            }
            println!(
                "sparse ratio {ratio} top_k {top_k} ctx {ctx}: {steps} tokens, sparse from len {sparse_from:?}, max abs {worst_abs:.3e}, max rel/large {worst:.3e}"
            );
            assert!(
                sparse_from.is_some(),
                "ratio {ratio} top_k {top_k} never left the dense path"
            );
            assert!(worst < 1e-3, "ratio {ratio} divergence {worst:.3e}");
            assert!(
                worst_abs < 1e-3,
                "ratio {ratio} absolute divergence {worst_abs:.3e}"
            );
        }
    }

    /// A reset must rewind the indexer too: the running block sum and the pooled
    /// rows. Replaying the first tokens after a reset must reproduce the first
    /// pass exactly, and still match the CPU.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_attention_sparse_reset_replays() {
        let ratio = 4u32;
        let mut c = cfg_at(128, 4, 2, 32, 8, 64);
        c.compress_ratios = vec![ratio];
        c.indexer_top_k = 8;
        let w = weights(&c, true, 47);
        let mut gpu = CudaAttn::new(&c, &w, c.ctx, 64 << 20).expect("CudaAttn::new");
        let mut cpu = AttnCache::new(&c, c.ctx);
        let mut first = Vec::new();
        for pos in 0..12 {
            let x = input(pos, c.hidden);
            let want = attention::forward(&c, &w, &x, pos, &mut cpu);
            let got = gpu.step(&x, pos).expect("step");
            for (a, b) in got.iter().zip(&want) {
                assert!(
                    (a - b).abs() < 1e-3,
                    "pos {pos} diverged by {:.3e}",
                    (a - b).abs()
                );
            }
            first.push(got);
        }
        gpu.reset();
        assert!(gpu.is_empty());
        for (pos, want) in first.iter().enumerate() {
            let got = gpu
                .step(&input(pos, c.hidden), pos)
                .expect("step after reset");
            assert_eq!(&got, want, "reset must reproduce position {pos}");
        }
    }

    /// Sparse step latency against the dense path and the CPU reference, at a
    /// realistic width. Both device runs are the same shape and weights; only
    /// the indexer config differs, so the delta is the indexer's cost plus the
    /// cores' different visible-row counts.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_attention_sparse_vs_dense_latency() {
        let ctx = 2048;
        let base = cfg_at(2048, 8, 4, 128, 32, ctx);
        let w = weights(&base, true, 21);
        let mut dense = base.clone();
        dense.compress_ratios = vec![1];
        dense.indexer_top_k = ctx;
        let mut sparse = base.clone();
        sparse.compress_ratios = vec![8];
        sparse.indexer_top_k = 512;
        assert!(CudaAttn::bytes(&dense, &w, ctx).is_some());
        assert!(CudaAttn::bytes(&sparse, &w, ctx).is_some());

        let run = |c: &Qwen4Config| -> (f64, [f64; 6]) {
            let mut gpu = CudaAttn::new(c, &w, ctx, 512 << 20).expect("CudaAttn::new");
            gpu.set_sync_phases(true);
            let mut ms = Vec::new();
            for pos in 0..ctx {
                let x = input(pos, c.hidden);
                let t = std::time::Instant::now();
                assert!(gpu.step(&x, pos).is_some());
                if pos + 20 >= ctx {
                    ms.push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
            let p = gpu.phases();
            let per = std::array::from_fn(|i| p[i] / ctx as f64);
            (medians(ms), per)
        };
        let (d_ms, d_ph) = run(&dense);
        let (s_ms, s_ph) = run(&sparse);

        let mut cpu = AttnCache::new(&sparse, ctx);
        let mut cpu_ms = Vec::new();
        for pos in 0..ctx {
            let x = input(pos, sparse.hidden);
            let t = std::time::Instant::now();
            assert!(attention::forward(&sparse, &w, &x, pos, &mut cpu)
                .iter()
                .all(|v| v.is_finite()));
            if pos + 10 >= ctx {
                cpu_ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let c_ms = medians(cpu_ms);
        println!(
            "ctx {ctx} hidden {}: dense {d_ms:.3} ms/token, sparse(ratio 8, top_k 512) {s_ms:.3} ms/token, CPU sparse {c_ms:.3} ms/token",
            base.hidden
        );
        println!("dense phases (ms/token): {d_ph:?}\nsparse phases (ms/token): {s_ph:?}");
        assert!(d_ms.is_finite() && s_ms.is_finite());
        assert!(s_ms < c_ms, "sparse device must beat the CPU reference");
    }

    /// Median latency of one token step at a realistic shape, plus the phase
    /// split, against `attention::forward` on the same shapes.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_attention_latency() {
        let c = cfg_at(2048, 8, 4, 128, 32, 512);
        let w = weights(&c, true, 21);
        let need = CudaAttn::bytes(&c, &w, c.ctx).expect("shape");
        println!(
            "resident bytes: {need} = {:.1} MiB",
            need as f64 / (1 << 20) as f64
        );
        let kv = 2 * c.n_kv_heads * c.head_dim * c.ctx * 4;
        println!("KV term: {kv} = {:.2} MiB", kv as f64 / (1 << 20) as f64);

        // Warmup is the prefill; the timed window is the last 50 steps, so the
        // cache is full and `len` runs 462..=511.
        let mut gpu = CudaAttn::new(&c, &w, c.ctx, 256 << 20).expect("CudaAttn::new");
        let mut gpu_ms = Vec::new();
        for pos in 0..c.ctx {
            let x = input(pos, c.hidden);
            let t = std::time::Instant::now();
            assert!(gpu.step(&x, pos).is_some());
            if pos + 50 >= c.ctx {
                gpu_ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }

        // The same instance again with a phase-boundary sync, so the split is
        // execution time rather than submit time.
        let mut prof = CudaAttn::new(&c, &w, c.ctx, 256 << 20).expect("CudaAttn::new");
        prof.set_sync_phases(true);
        let mut phase_ms = [0.0f64; 6];
        let mut prof_total = Vec::new();
        for pos in 0..c.ctx {
            let x = input(pos, c.hidden);
            let t = std::time::Instant::now();
            assert!(prof.step(&x, pos).is_some());
            if pos + 20 >= c.ctx {
                prof_total.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let p = prof.phases();
        for i in 0..6 {
            phase_ms[i] = p[i] / c.ctx as f64;
        }

        let mut cpu = AttnCache::new(&c, c.ctx);
        let mut cpu_ms = Vec::new();
        for pos in 0..c.ctx {
            let x = input(pos, c.hidden);
            let t = std::time::Instant::now();
            let y = attention::forward(&c, &w, &x, pos, &mut cpu);
            if pos + 10 >= c.ctx {
                cpu_ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
            assert!(y.iter().all(|v| v.is_finite()));
        }

        let g = medians(gpu_ms.clone());
        let cp = medians(cpu_ms.clone());
        println!(
            "hidden {} ctx {} len {}..{}: GPU median {g:.3} ms/token ({} iters), CPU median {cp:.3} ms/token ({} iters), speedup {:.2}x",
            c.hidden,
            c.ctx,
            c.ctx - 50,
            c.ctx - 1,
            gpu_ms.len(),
            cpu_ms.len(),
            cp / g
        );
        println!(
            "phase split (ms/token): projections {:.4}, norm+rope {:.4}, kv append {:.4}, core {:.4}, o_proj {:.4}, transfers {:.4}, sum {:.4}",
            phase_ms[0],
            phase_ms[1],
            phase_ms[2],
            phase_ms[3],
            phase_ms[4],
            phase_ms[5],
            phase_ms.iter().sum::<f64>()
        );
        println!(
            "sync-phase total median {:.3} ms/token ({} iters)",
            medians(prof_total),
            c.ctx
        );
        assert!(g.is_finite() && g < cp);
    }

    /// Test hook: declare `len` positions held without stepping them, so one
    /// step at a large `len` reads a cache of exactly that length. Only the
    /// dense case uses this, after seeding the resident rows directly: 65536
    /// real steps cost minutes, and the case under test is the length of the
    /// score row, not the append.
    impl CudaAttn {
        fn prime_len(&mut self, len: usize) {
            assert!(len <= self.ctx, "prime_len past ctx");
            self.len = len;
        }
    }

    /// Host f32 reference for one step of the core kernel, computed straight
    /// off the resident cache: same max, exp, normalise, weighted sum and
    /// sigmoid gate, over `rows` (dense: `0..len`; sparse: the device's own
    /// selected token list). `O(len * hd)`, so it stays cheap at ctx 65536
    /// where a full CPU pass would be `O(ctx^2)`.
    fn core_reference(gpu: &CudaAttn, rows: &[usize], scale: f32) -> Vec<f32> {
        let (nh, hd, kv_row, nkv) = (gpu.n_heads, gpu.head_dim, gpu.kv_row, gpu.n_kv_heads);
        let stream = gpu.stream.clone();
        let mut q = vec![0.0f32; nh * hd];
        stream
            .memcpy_dtoh(&gpu.q.slice(..nh * hd), &mut q)
            .expect("q readback");
        let hi = rows.iter().copied().max().map_or(1, |m| m + 1);
        let mut kc = vec![0.0f32; hi * kv_row];
        stream
            .memcpy_dtoh(&gpu.kc.slice(..hi * kv_row), &mut kc)
            .expect("kc readback");
        let mut vc = vec![0.0f32; hi * kv_row];
        stream
            .memcpy_dtoh(&gpu.vc.slice(..hi * kv_row), &mut vc)
            .expect("vc readback");
        let has_gate = gpu.q_rows == 2 * nh * hd;
        let mut graw = vec![0.0f32; gpu.q_rows];
        stream
            .memcpy_dtoh(&gpu.qraw.slice(..gpu.q_rows), &mut graw)
            .expect("qraw readback");

        let group = nh / nkv;
        let mut out = vec![0.0f32; nh * hd];
        for h in 0..nh {
            let kb = (h / group) * hd;
            let qh = &q[h * hd..][..hd];
            let mut sc = Vec::with_capacity(rows.len());
            let mut mx = -3.0e38f32;
            for &r in rows {
                let kp = &kc[r * kv_row + kb..][..hd];
                let mut acc = 0.0f32;
                for (a, b) in qh.iter().zip(kp) {
                    acc += a * b;
                }
                acc *= scale;
                mx = mx.max(acc);
                sc.push(acc);
            }
            let mut sum = 0.0f32;
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            for d in 0..hd {
                let mut acc = 0.0f32;
                for (i, &r) in rows.iter().enumerate() {
                    acc += sc[i] * inv * vc[r * kv_row + kb + d];
                }
                if has_gate {
                    acc *= 1.0 / (1.0 + (-graw[h * 2 * hd + hd + d]).exp());
                }
                out[h * hd + d] = acc;
            }
        }
        out
    }

    /// The device's `attn` buffer after the last step, relative to `want`.
    fn attn_error(gpu: &CudaAttn, want: &[f32]) -> (f64, f64) {
        let n = gpu.n_heads * gpu.head_dim;
        let mut got = vec![0.0f32; n];
        gpu.stream
            .memcpy_dtoh(&gpu.attn.slice(..n), &mut got)
            .expect("attn readback");
        let mut abs = 0.0f64;
        let mut rel = 0.0f64;
        for (a, b) in got.iter().zip(want) {
            abs = abs.max((a - b).abs() as f64);
            rel = rel.max(((a - b).abs() / (1.0 + b.abs())) as f64);
        }
        (abs, rel)
    }

    fn scale_of(c: &Qwen4Config) -> f32 {
        1.0 / (c.head_dim as f32).sqrt()
    }

    /// ctx 16384, dense, every step against `attention::forward`. The last
    /// 8192 of these steps read a score row longer than the kernel's static
    /// shared array, so this is the crossing that used to be impossible.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_attention_ctx16384_dense_matches_cpu() {
        let ctx = 16384;
        let c = cfg_at(128, 2, 1, 64, 8, ctx);
        assert_eq!(c.indexer_top_k, ctx, "dense: top_k covers every block");
        let w = weights(&c, true, 61);
        assert!(
            CudaAttn::bytes(&c, &w, ctx).is_some(),
            "ctx 16384 must be placeable"
        );
        let mut gpu = CudaAttn::new(&c, &w, ctx, 1 << 30).expect("CudaAttn::new");
        let mut cpu = AttnCache::new(&c, ctx);
        let (mut abs, mut rel) = (0.0f64, 0.0f64);
        let t = std::time::Instant::now();
        for pos in 0..ctx {
            let x = input(pos, c.hidden);
            let want = attention::forward(&c, &w, &x, pos, &mut cpu);
            let got = gpu.step(&x, pos).expect("step");
            assert_eq!(got.len(), c.hidden);
            for (a, b) in got.iter().zip(&want) {
                abs = abs.max((a - b).abs() as f64);
                rel = rel.max(((a - b).abs() / (1.0 + b.abs())) as f64);
            }
        }
        println!(
            "ctx {ctx} dense, {} steps vs attention::forward in {:.1}s: max abs {abs:.3e}, max rel/large {rel:.3e}",
            ctx,
            t.elapsed().as_secs_f64()
        );
        assert_eq!(gpu.len(), ctx);
        assert!(rel < 1e-4, "ctx {ctx} divergence {rel:.3e}");
        assert!(abs < 1e-3, "ctx {ctx} absolute divergence {abs:.3e}");
    }

    /// ctx 16384, dense, at a serving width: the whole sequence on the device,
    /// then the final step checked against the host reference over all 16384
    /// resident rows (a full CPU pass would be `O(ctx^2)`).
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_attention_ctx16384_wide_dense_vs_host() {
        let ctx = 16384;
        let c = cfg_at(512, 4, 2, 128, 16, ctx);
        let w = weights(&c, true, 62);
        let need = CudaAttn::bytes(&c, &w, ctx).expect("placeable");
        println!(
            "ctx {ctx} hidden {} 4q/2kv heads: {} MiB resident",
            c.hidden,
            need >> 20
        );
        let mut gpu = CudaAttn::new(&c, &w, ctx, 1 << 30).expect("CudaAttn::new");
        let t = std::time::Instant::now();
        for pos in 0..ctx {
            let x = input(pos, c.hidden);
            assert!(gpu.step(&x, pos).is_some(), "step {pos}");
        }
        let run = t.elapsed().as_secs_f64();
        let rows: Vec<usize> = (0..ctx).collect();
        let want = core_reference(&gpu, &rows, scale_of(&c));
        let (abs, rel) = attn_error(&gpu, &want);
        println!(
            "ctx {ctx} dense: {run:.1}s for {ctx} steps ({:.3} ms/token), core vs host ref: max abs {abs:.3e}, rel/large {rel:.3e}",
            run * 1e3 / ctx as f64
        );
        assert!(rel < 2e-4, "core divergence {rel:.3e}");
        assert!(abs < 1e-3, "core absolute divergence {abs:.3e}");
    }

    /// ctx 65536 — the serve context. Sparse takes the whole sequence through
    /// the block (cheap: ~2176 visible rows), then the last step is checked
    /// against the host reference over the device's own selected token list.
    /// Dense seeds the resident cache with a deterministic pattern, declares
    /// 65535 positions held, and steps once: the core then reads all 65536
    /// rows, which is the case the old score row could not hold.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_attention_ctx65536_dense_and_sparse() {
        let ctx = 65536usize;
        let base = cfg_at(256, 2, 1, 128, 16, ctx);
        let mut sparse = base.clone();
        sparse.compress_ratios = vec![8];
        sparse.indexer_top_k = 2048;

        // --- sparse, end to end over the whole context ---------------------
        {
            let c = &sparse;
            let w = weights(c, true, 71);
            let need = CudaAttn::bytes(c, &w, ctx).expect("ctx 65536 sparse must be placeable");
            println!(
                "ctx {ctx} sparse r8 top_k 2048: {} MiB resident, hidden {}, {}q/{}kv heads",
                need >> 20,
                c.hidden,
                c.n_heads,
                c.n_kv_heads
            );
            let mut gpu = CudaAttn::new(c, &w, ctx, 1 << 31).expect("CudaAttn::new");
            // Seed every row so the block keys and the core see varied data
            // beyond the 2048 steps below: the selection scan and the core are
            // what this checks, and the first 2048 rows get overwritten by the
            // real steps either way.
            let kv_row = gpu.kv_row;
            let kfill: Vec<f32> = (0..ctx * kv_row)
                .map(|i| ((i as f32) * 0.017).sin() * 0.5)
                .collect();
            gpu.stream
                .memcpy_htod(&kfill, &mut gpu.kc)
                .expect("seed kc");
            let vfill: Vec<f32> = (0..ctx * kv_row)
                .map(|i| ((i as f32) * 0.011).cos() * 0.5)
                .collect();
            gpu.stream
                .memcpy_htod(&vfill, &mut gpu.vc)
                .expect("seed vc");

            let mut cpu = AttnCache::new(c, 2048);
            let (mut abs, mut rel) = (0.0f64, 0.0f64);
            for pos in 0..2048 {
                let x = input(pos, c.hidden);
                let want = attention::forward(c, &w, &x, pos, &mut cpu);
                let got = gpu.step(&x, pos).expect("step");
                for (a, b) in got.iter().zip(&want) {
                    abs = abs.max((a - b).abs() as f64);
                    rel = rel.max(((a - b).abs() / (1.0 + b.abs())) as f64);
                }
            }
            // Declare the context full and take one more step: 8192 pooled
            // blocks to score, `budget` of them to keep, 2048 rows to attend.
            gpu.prime_len(ctx - 1);
            let t = std::time::Instant::now();
            assert!(gpu.step(&input(ctx - 1, c.hidden), ctx - 1).is_some());
            let step_ms = t.elapsed().as_secs_f64() * 1e3;
            let n = 2048 + ctx % 8;
            let ix = gpu.idx.as_ref().expect("indexer");
            let mut toks = vec![0i32; n];
            gpu.stream
                .memcpy_dtoh(&ix.tokens.slice(..n), &mut toks)
                .expect("tokens");
            let rows: Vec<usize> = toks.iter().map(|&t| t as usize).collect();
            let want = core_reference(&gpu, &rows, scale_of(c));
            let (cabs, crel) = attn_error(&gpu, &want);
            println!(
                "  sparse: 2048 real steps then one step at len {ctx} ({step_ms:.2} ms); 2048-token CPU max abs {abs:.3e} rel {rel:.3e}; core vs host ref over {} selected rows: max abs {cabs:.3e}, rel/large {crel:.3e}",
                rows.len()
            );
            assert!(rel < 1e-4, "sparse: cpu prefix divergence {rel:.3e}");
            assert!(cabs < 1e-3, "sparse: core absolute divergence {cabs:.3e}");
            assert!(crel < 2e-4, "sparse: core divergence {crel:.3e}");
            assert_eq!(gpu.len(), ctx);
        }

        // --- dense, one step at the end of 65536 resident rows -------------
        {
            let c = &base;
            let w = weights(c, true, 72);
            let need = CudaAttn::bytes(c, &w, ctx).expect("ctx 65536 dense must be placeable");
            println!(
                "ctx {ctx} dense: {} MiB resident, hidden {}, {}q/{}kv heads",
                need >> 20,
                c.hidden,
                c.n_heads,
                c.n_kv_heads
            );
            let mut gpu = CudaAttn::new(c, &w, ctx, 1 << 31).expect("CudaAttn::new");
            let kv_row = gpu.kv_row;
            let kfill: Vec<f32> = (0..ctx * kv_row)
                .map(|i| ((i as f32) * 0.017).sin() * 0.5)
                .collect();
            gpu.stream
                .memcpy_htod(&kfill, &mut gpu.kc)
                .expect("seed kc");
            let vfill: Vec<f32> = (0..ctx * kv_row)
                .map(|i| ((i as f32) * 0.011).cos() * 0.5)
                .collect();
            gpu.stream
                .memcpy_htod(&vfill, &mut gpu.vc)
                .expect("seed vc");
            gpu.prime_len(ctx - 1);
            let t = std::time::Instant::now();
            assert!(gpu.step(&input(ctx - 1, c.hidden), ctx - 1).is_some());
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let rows: Vec<usize> = (0..ctx).collect();
            let want = core_reference(&gpu, &rows, scale_of(c));
            let (cabs, crel) = attn_error(&gpu, &want);
            println!(
                "  dense: one step at len {ctx} ({ms:.2} ms) vs host ref over all {ctx} rows: max abs {cabs:.3e}, rel/large {crel:.3e}"
            );
            assert!(cabs < 1e-3, "dense: core absolute divergence {cabs:.3e}");
            assert!(crel < 2e-4, "dense: core divergence {crel:.3e}");
            assert_eq!(gpu.len(), ctx);
        }
    }

    /// Step latency at ctx 8192 (dense and sparse) and ctx 32768 (sparse),
    /// device against `attention::forward` on the same shape. Both paths run
    /// the full sequence, so the timed window is the tail of a full cache.
    ///
    /// The shape here is deliberately narrow (one head, head_dim 32): it is a
    /// latency probe for the *length* dependence, not a win/loss claim. One
    /// 32-thread block cannot fill an SM, so the device loses to the CPU at
    /// this width however long the context is; `cuda_attention_latency` at
    /// hidden 2048 is the shape where the device wins.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_attention_large_ctx_latency() {
        for (ctx, dense) in [(8192usize, true), (8192, false), (32768, false)] {
            let mut c = cfg_at(128, 1, 1, 32, 8, ctx);
            if dense {
                c.compress_ratios = vec![1];
                c.indexer_top_k = ctx;
            } else {
                c.compress_ratios = vec![8];
                c.indexer_top_k = 1024;
            }
            let w = weights(&c, true, 81);
            let mut gpu = CudaAttn::new(&c, &w, ctx, 1 << 30).expect("CudaAttn::new");
            gpu.set_sync_phases(true);
            let mut ms = Vec::new();
            for pos in 0..ctx {
                let x = input(pos, c.hidden);
                let t = std::time::Instant::now();
                assert!(gpu.step(&x, pos).is_some());
                if pos + 20 >= ctx {
                    ms.push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
            let ph = gpu.phases();
            let per: [f64; 6] = std::array::from_fn(|i| ph[i] / ctx as f64);
            let g = medians(ms);

            let mut cpu = AttnCache::new(&c, ctx);
            let mut cms = Vec::new();
            for pos in 0..ctx {
                let x = input(pos, c.hidden);
                let t = std::time::Instant::now();
                let y = attention::forward(&c, &w, &x, pos, &mut cpu);
                if pos + 20 >= ctx {
                    cms.push(t.elapsed().as_secs_f64() * 1e3);
                }
                assert!(y.iter().all(|v| v.is_finite()));
            }
            let cp = medians(cms);
            println!(
                "ctx {ctx} {}: GPU {g:.3} ms/token, CPU {cp:.3} ms/token, {:.2}x; phases (ms/token) proj {:.3} prep {:.3} kv+idx {:.3} core {:.3} o {:.3} bus {:.3}",
                if dense { "dense" } else { "sparse r8 top_k 1024" },
                cp / g,
                per[0],
                per[1],
                per[2],
                per[3],
                per[4],
                per[5]
            );
            assert!(g.is_finite() && cp.is_finite());
            assert!(
                per.iter().all(|v| v.is_finite()),
                "ctx {ctx}: phase timings must be finite"
            );
        }
    }

    /// The resident table must be bit-identical to the per-position table the
    /// per-step code used to build: same expression, same evaluation order, so
    /// every row has to match on the raw `f32` bits, not merely within a
    /// tolerance. This is the entire correctness argument for making the table
    /// resident, and it needs no device.
    #[test]
    fn resident_rope_rows_are_bit_identical_to_per_step_tables() {
        for (theta, table, ctx) in [
            (10_000.0f32, 32usize, 64usize),
            (1_000_000.0, 64, 129),
            (10_000.0, 1, 8),
            // A 7-entry table exercises the odd-width path the real model's
            // rope_dim/2 = 64 does not.
            (5_000.0, 7, 33),
        ] {
            let (cos, sin) = rope_all(theta, table, ctx);
            assert_eq!(cos.len(), ctx * table);
            assert_eq!(sin.len(), ctx * table);
            for pos in 0..ctx {
                for i in 0..table {
                    // Verbatim the per-step loop, one position at a time.
                    let freq = theta.powf(-(i as f32) / table as f32);
                    let angle = pos as f32 * freq;
                    let (c, s) = (cos[pos * table + i], sin[pos * table + i]);
                    assert_eq!(
                        c.to_bits(),
                        angle.cos().to_bits(),
                        "cos pos {pos} entry {i} (theta {theta}, table {table})"
                    );
                    assert_eq!(
                        s.to_bits(),
                        angle.sin().to_bits(),
                        "sin pos {pos} entry {i} (theta {theta}, table {table})"
                    );
                }
            }
        }
    }
}
