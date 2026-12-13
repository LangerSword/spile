//! Batched SwiGLU for routed experts on CUDA (feature `cuda`).
//!
//! The wave-5 wiring built one [`CudaContext`] per resident expert and paid a
//! host->device copy, two launches, a full `synchronize` and a fresh dial
//! vector per expert per token. On a 4 GB part that was 15-30% slower than the
//! CPU experts even though it was numerically identical. This module replaces
//! that shape:
//!
//! 1. **One device, one context, one stream, one module.** Everything lives
//!    behind a process-wide [`OnceLock`] ([`Shared`]), created on first use.
//!    Expert weights are packed into a single grow-only device slab and are
//!    addressed by byte offset, so a batch of experts needs no per-expert
//!    context, module, stream or allocation.
//! 2. **[`CudaExpertRegistry`]** keeps `(block, expert)` entries resident,
//!    uploading each expert lazily on first use, charging [`CudaExpert::bytes`]
//!    against a byte budget and evicting least-recently-used entries exactly
//!    like [`crate::cache::ExpertCache`]. Refusals (shape, budget, a failed
//!    launch) are remembered per `(block, expert)` so a doomed expert is never
//!    re-sliced and re-uploaded every token.
//! 3. **Batched kernels.** `run_topk` uploads the activation once, launches
//!    gate+up for every picked expert in one grid (`blockIdx.y` = expert), does
//!    `silu(g) * u` on the device, launches the down projection for the whole
//!    batch, applies the router weights in a third tiny kernel and copies back
//!    one hidden row — one synchronisation and one dial per call, not per
//!    expert.
//!
//! Correctness first: `run_topk` returns `None` for the *whole* call if any
//! picked expert is missing, unsupported, over budget, unrepresentable or
//! whose device run failed, and the caller serves that block on the CPU
//! instead. A device path that is half-right is worse than no device path.
//!
//! The kernels live in `cuda_expert.cu` and are compiled by NVRTC at first
//! use, with the `spile::iq_tables` lookup tables emitted into the source, so
//! no `nvcc` is needed at build time.

use crate::iq_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
use crate::quant::GgmlType;
use crate::tensor::Qt;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

/// The kernel source, embedded so the binary is self-contained.
const SOURCE: &str = include_str!("cuda_expert.cu");

/// Where the generated lookup tables are spliced into [`SOURCE`].
const TABLES: &str = "// __TABLES__";

/// Threads per gate/up and down launch are `rows * 16` (one half-warp per row);
/// the weighted-sum kernel uses [`WSUM`].
/// Rows (down) / ff rows (gate+up) that one block covers; must match
/// `ROWS_PER_BLOCK` in the kernel source.
const ROWS: usize = 16;

/// Rows per block, and therefore threads (`ROWS * 16`: one half-warp per row).
///
/// `SPILE_STAGE_ROWS` sweeps 8 / 16 / 32 for the staging investigation: the
/// staged prologue amortises one barrier and one copy pass over `rows` decoded
/// rows, so a wider block means fewer barriers per byte but a longer wait on
/// the slowest copying warp and half the resident blocks. 16 is the shipped
/// value; the other two exist to be measured, and every launch sizes its own
/// grid and block from here so the arms stay comparable.
fn rows() -> usize {
    match std::env::var("SPILE_STAGE_ROWS").ok().as_deref() {
        Some("8") => 8,
        Some("32") => 32,
        _ => ROWS,
    }
}

/// Slack bytes appended to each shared row stride (`SPILE_STAGE_PAD`, 0 / 4 /
/// 16). Shared banks repeat every 128 B; the unpadded IQ3 stride at the probe
/// shape is 784 B = 196 banks, i.e. 16 lanes land on 8 banks (2-way), and the
/// IQ4 up stride is 1088 B = 272 banks, i.e. 8-way. +4 B makes both strides odd
/// in banks and spreads the lanes. Measured on both boxes: pad 4 beats pad 0 on
/// every paired run (sm_86 487.9 -> 475.3 us, sm_120 143.4 -> 142.4 us), so 4 is
/// the default; it costs a 4-word store in the prologue and nothing in the
/// decode. `SPILE_STAGE_PAD=0|16` still selects the other two points.
fn stage_pad() -> usize {
    match std::env::var("SPILE_STAGE_PAD").ok().as_deref() {
        Some("0") => 0,
        Some("16") => 16,
        _ => 4,
    }
}

/// `SPILE_STAGE_SYNC=1` picks the per-warp staging arm (each warp copies the row
/// it decodes, `__syncwarp` only) over the block-wide copy + `__syncthreads`.
fn stage_sync() -> usize {
    match std::env::var("SPILE_STAGE_SYNC").ok().as_deref() {
        Some("1") => 1,
        _ => 0,
    }
}
/// Threads for the device-side router weighting.
const WSUM: u32 = 256;
/// One row is `cols / 32` sub-groups; the kernels index them as i32.
const GROUP: usize = 32;
/// A row of packed weights is a whole number of 256-value super-blocks.
const SUPER: usize = 256;
/// Largest batch a single call will dispatch: a routed top-k of a 64-expert
/// layer is the widest thing this is expected to serve.
pub const MAX_BATCH: usize = 64;

/// Kernel arm for a packed type: 0 = IQ3_XXS, 1 = IQ4_XS.
fn kind_of(t: GgmlType) -> Option<i32> {
    match t {
        GgmlType::IQ3_XXS => Some(0),
        GgmlType::IQ4_XS => Some(1),
        _ => None,
    }
}

/// `(intermediate width, hidden width)` for the three projections, or `None`
/// when the shapes or types are ones the kernels cannot express.
///
/// gate/up are `ff x hidden` (rows must agree), down is `hidden x ff`, so the
/// intermediate width is both the gate row count and the down column count.
fn dims(gate: &Qt, up: &Qt, down: &Qt) -> Option<(usize, usize)> {
    let (ff, hidden) = (gate.rows(), gate.cols());
    if ff == 0
        || hidden == 0
        || (up.rows(), up.cols()) != (ff, hidden)
        || (down.rows(), down.cols()) != (hidden, ff)
    {
        return None;
    }
    // Every row has to be whole 256-value super-blocks, which also makes `ff` a
    // multiple of 4 so the 4-rows-per-block gate/up launch covers it exactly.
    if hidden % SUPER != 0 || ff % SUPER != 0 || hidden > 1 << 24 || ff > 1 << 24 {
        return None;
    }
    kind_of(gate.ty())?;
    kind_of(up.ty())?;
    kind_of(down.ty())?;
    Some((ff, hidden))
}

/// The three packed tensors of one expert, each padded to 16 bytes so every
/// slab region starts on a 16-byte boundary.
///
/// The 16-byte pad is what makes shared-memory row staging legal: the staged
/// kernels bulk-copy a 16-row window with `uint4`, which requires the window's
/// base address to be 16-byte aligned. The window base is
/// `slab + goff + row0 * rowbytes`, so it holds iff `goff` is a multiple of 16
/// (this pad) and `rowbytes = blocks * {98,136}` is (checked at dispatch).
struct Packed {
    glen: usize,
    ulen: usize,
    dlen: usize,
}

impl Packed {
    fn of(gate: &Qt, up: &Qt, down: &Qt) -> Self {
        Self {
            glen: gate.data().len().next_multiple_of(16),
            ulen: up.data().len().next_multiple_of(16),
            dlen: down.data().len().next_multiple_of(16),
        }
    }
    fn len(&self) -> usize {
        self.glen + self.ulen + self.dlen
    }
}

/// Per-expert offsets and kernel arms, the three small device arrays a batched
/// launch needs on top of the packed slab.
#[derive(Debug, Clone, Copy)]
struct Meta {
    goff: i64,
    uoff: i64,
    doff: i64,
    gk: i32,
    uk: i32,
    dk: i32,
}

impl Meta {
    /// The three kernel arms packed into the fourth metadata word, matching
    /// `expert_gu_batch` (`gk` low byte, `uk` next) and `expert_down_batch`
    /// (`dk` at bit 32).
    fn kinds(&self) -> i64 {
        let k = |v: i32| i64::from(v & 0xFF);
        k(self.gk) | (k(self.uk) << 16) | (k(self.dk) << 32)
    }
}

/// Device scratch, reused across every call and every registry.
///
/// `slab` is the packed weight arena: grow-only, and its contents survive a
/// grow (the old buffer is copied into the larger one), which is what makes
/// byte offsets stable for resident entries.
struct Buffers {
    slab: CudaSlice<u8>,
    /// Bump cursor into `slab`, in bytes.
    high: usize,
    x: CudaSlice<f32>,
    act: CudaSlice<f32>,
    y: CudaSlice<f32>,
    out: CudaSlice<f32>,
    /// Four `i64` per expert: gate offset, up offset, down offset, packed
    /// kinds (`gk | uk << 16 | dk << 32`). One upload per call.
    meta: CudaSlice<i64>,
    wts: CudaSlice<f32>,
    /// Readback window: exactly `hidden` floats after every reserve.
    host: Vec<f32>,
}

impl Buffers {
    /// Smallest interesting slab: one 1.5 MB expert fits without a grow.
    const SLAB_MIN: usize = 1 << 21;

    fn new(stream: &Arc<CudaStream>) -> Result<Self, String> {
        let f32s = |n: usize| {
            stream
                .alloc_zeros::<f32>(n)
                .map_err(|e| format!("CUDA buffers: {e}"))
        };
        let i64s = |n: usize| {
            stream
                .alloc_zeros::<i64>(n)
                .map_err(|e| format!("CUDA buffers: {e}"))
        };
        // SAFETY: `alloc` returns uninitialised device memory; every element is
        // written before it is read (the slab by `memcpy_htod`, the rest by
        // `reserve` before any launch touches them).
        let slab =
            unsafe { stream.alloc::<u8>(Self::SLAB_MIN) }.map_err(|e| format!("CUDA slab: {e}"))?;
        Ok(Self {
            slab,
            high: 0,
            x: f32s(1)?,
            act: f32s(1)?,
            y: f32s(1)?,
            out: f32s(1)?,
            meta: i64s(4 * MAX_BATCH)?,
            wts: f32s(MAX_BATCH)?,
            host: Vec::new(),
        })
    }

    /// A fresh slab region of `len` bytes, growing the slab if the tail is
    /// short. Regions are never reused here; the registry keeps the free list.
    ///
    /// Every region starts on a 16-byte boundary: the shared-staging kernels
    /// require it, and `Packed` keeps every length a multiple of 16, so a
    /// first-fit split of a returned region stays aligned too.
    fn bump(&mut self, stream: &Arc<CudaStream>, len: usize) -> Result<usize, String> {
        let off = self.high.next_multiple_of(16);
        let need = off.checked_add(len).ok_or("CUDA slab overflow")?;
        if need > self.slab.len() {
            let cap = need.next_multiple_of(1 << 20).max(self.slab.len() * 2);
            // SAFETY: uninitialised device memory, filled by the copy below (or
            // by the caller before any kernel reads it).
            let mut bigger =
                unsafe { stream.alloc::<u8>(cap) }.map_err(|e| format!("CUDA slab grow: {e}"))?;
            if self.high > 0 {
                stream
                    .memcpy_dtod(&self.slab, &mut bigger)
                    .map_err(|e| format!("CUDA slab copy: {e}"))?;
            }
            self.slab = bigger;
        }
        self.high = need;
        Ok(off)
    }

    /// Size the scratch for one call: `hidden` activation, `n * ff` silu*mul
    /// values, `n * hidden` per-expert rows and one `hidden` output row.
    fn reserve(
        &mut self,
        stream: &Arc<CudaStream>,
        hidden: usize,
        ff: usize,
        n: usize,
    ) -> Result<(), String> {
        let zeros = |k: usize| {
            stream
                .alloc_zeros::<f32>(k)
                .map_err(|e| format!("CUDA buffers: {e}"))
        };
        if self.x.len() < hidden {
            self.x = zeros(hidden)?;
        }
        if self.act.len() < n * ff {
            self.act = zeros(n * ff)?;
        }
        if self.y.len() < n * hidden {
            self.y = zeros(n * hidden)?;
        }
        if self.out.len() < hidden {
            self.out = zeros(hidden)?;
        }
        self.host.resize(hidden, 0.0);
        Ok(())
    }
}

/// Everything that must exist exactly once per process.
struct Shared {
    stream: Arc<CudaStream>,
    /// `(major, minor)` of the bound device; [`Stage`] keys its default on it.
    cc: (i32, i32),
    gu: CudaFunction,
    down: CudaFunction,
    /// Same arithmetic, weights decoded out of a staged shared-memory window.
    /// Chosen per launch by [`Stage::gu`] / [`Stage::down`].
    gu_staged: CudaFunction,
    down_staged: CudaFunction,
    wsum: CudaFunction,
    buf: Mutex<Buffers>,
}

impl Shared {
    fn new() -> Result<Self, String> {
        let ctx = CudaContext::new(0).map_err(|e| format!("CUDA context: {e}"))?;
        let stream = ctx.default_stream();
        let (maj, min) = capability(&ctx);
        let (image, compiled) = ptx_image(maj, min)?;
        let module = ctx
            .load_module(Ptx::from_binary(image))
            .map_err(|e| format!("CUDA load: {e}"))?;
        let load = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| format!("CUDA symbol {name}: {e}"))
        };
        let gu = load("expert_gu_batch")?;
        let down = load("expert_down_batch")?;
        let gu_staged = load("expert_gu_staged")?;
        let down_staged = load("expert_down_staged")?;
        let wsum = load("expert_wsum")?;

        let name = ctx.name().unwrap_or_else(|_| "unknown CUDA device".into());
        match compiled {
            Some(ms) => eprintln!(
                "CUDA expert: {name} (sm_{maj}{min}), NVRTC {ms:.0} ms, shared context + batched kernels"
            ),
            None => eprintln!(
                "CUDA expert: {name} (sm_{maj}{min}), PTX cached, shared context + batched kernels"
            ),
        }

        Ok(Self {
            stream: stream.clone(),
            cc: (maj, min),
            gu,
            down,
            gu_staged,
            down_staged,
            wsum,
            buf: Mutex::new(Buffers::new(&stream)?),
        })
    }
}

/// The one shared device state, or the reason it could not be created. A
/// failure is sticky: a broken driver does not heal mid-generation, and every
/// call would otherwise pay the same failing context creation.
static SHARED: OnceLock<Result<Arc<Shared>, String>> = OnceLock::new();

fn shared() -> Result<Arc<Shared>, String> {
    SHARED.get_or_init(|| Shared::new().map(Arc::new)).clone()
}

/// Shared memory a staged launch may ask for without an opt-in attribute.
const SMEM: usize = 48 * 1024;

/// `SPILE_CUDA_STAGE` overrides the per-architecture default below: `0` forces
/// the byte-load arm, `1` forces staging, anything else (or unset) takes the
/// default. Measured per box: staging is 1.39x faster on sm_120 (RTX 5060,
/// 156.5 -> 135.7 us top-8) and 11% *slower* on sm_86 (RTX 3050, 682 -> 757 us),
/// so the default is on for major >= 12 only and the 3050 keeps the arm it wins.
fn staging_enabled(cc: (i32, i32)) -> bool {
    match std::env::var("SPILE_CUDA_STAGE").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => cc.0 >= 12,
    }
}

/// Packed bytes of one 256-value super-block for a kernel arm.
fn elem(kind: i32) -> usize {
    if kind == 0 {
        98
    } else {
        136
    }
}

/// Whether one projection's rows can be bulk-staged into shared memory.
///
/// The window base is `slab + off + row0 * rowbytes`; `uint4` needs both
/// `off % 16 == 0` (the registry's [`Packed`] pad) and `rowbytes % 16 == 0`.
/// `rowbytes = blocks * 98` is 2 mod 16 per block, so that needs `blocks % 8 ==
/// 0`; `blocks * 136` is 8 mod 16 per block, so that needs `blocks` even. A
/// shape that fails either check (a 2-super-block IQ3 row, say) just keeps the
/// byte-load kernel.
fn stageable(off: i64, blocks_per_row: usize, kind: i32) -> bool {
    off >= 0 && off % 16 == 0 && (blocks_per_row * elem(kind)).is_multiple_of(16)
}

/// Which arm each launch of one batch uses, plus the shared-memory sizes.
#[derive(Debug, Clone, Copy, Default)]
struct Stage {
    /// Row bytes of the gate and up projections (0 when not staging).
    gu: Option<(usize, usize, usize)>,
    /// Row bytes of the down projection (0 when not staging).
    down: Option<(usize, usize)>,
}

impl Stage {
    /// Decide per launch. Staging needs one uniform kernel arm across the batch
    /// (the staged copy has a single block size) and a window inside [`SMEM`],
    /// so a mixed-kind or oversized batch silently keeps the global kernels.
    fn of(metas: &[Meta], hidden: usize, ff: usize, cc: (i32, i32)) -> Self {
        let first = metas[0];
        let all = |f: fn(&Meta) -> i32| metas.iter().all(|m| f(m) == f(&first));
        let blk_h = hidden / SUPER;
        let blk_f = ff / SUPER;
        let rows = rows();
        let pad = stage_pad();
        let mut stage = Stage::default();
        let want_stage = staging_enabled(cc);
        // Which launches stage. Default is gate/up only: the down window is
        // small (4.3 KiB at the probe shape) so its prologue is nearly all
        // barrier -- measured on sm_86, staging down as well costs 3.7%
        // (all_pad4 480.4 us vs gu-only 462.8 us mean of three interleaved
        // runs) and on sm_120 ~1%. `SPILE_STAGE_WHICH=down|both` stages the
        // others; `gu` (the default) and `down` exist so a measurement can say
        // which launch a loss belongs to.
        let which = std::env::var("SPILE_STAGE_WHICH").unwrap_or_else(|_| "gu".into());
        let want_gu = want_stage && which != "down";
        let want_down = want_stage && (which == "down" || which == "both");
        if want_gu && all(|m| m.gk) && all(|m| m.uk) {
            let (rg, ru) = (blk_h * elem(first.gk), blk_h * elem(first.uk));
            let smem = rows * (rg + pad) + rows * (ru + pad);
            if metas
                .iter()
                .all(|m| stageable(m.goff, blk_h, m.gk) && stageable(m.uoff, blk_h, m.uk))
                && smem <= SMEM
            {
                stage.gu = Some((rg, ru, smem));
            }
        }
        if want_down && all(|m| m.dk) {
            let rd = blk_f * elem(first.dk);
            if metas.iter().all(|m| stageable(m.doff, blk_f, m.dk)) && rows * (rd + pad) <= SMEM {
                stage.down = Some((rd, rows * (rd + pad)));
            }
        }
        stage
    }
}

/// One batched expert pass: gate+up for every meta, silu*mul on device, down
/// for every meta, router weights applied on device, one hidden row back.
fn dispatch(
    shared: &Shared,
    metas: &[Meta],
    weights: &[f32],
    hidden: usize,
    ff: usize,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let n = metas.len();
    if n == 0 || n > MAX_BATCH {
        return Err(format!("batch of {n} experts outside 1..={MAX_BATCH}"));
    }
    if weights.len() != n || x.len() != hidden {
        return Err("batch weights or activation length mismatch".into());
    }
    let stream = shared.stream.clone();
    let mut guard = shared
        .buf
        .lock()
        .map_err(|_| "CUDA buffer lock poisoned".to_string())?;
    guard.reserve(&stream, hidden, ff, n)?;

    let Buffers {
        slab,
        x: dx,
        act: d_act,
        y: d_y,
        out: d_out,
        meta: d_meta,
        wts: d_wts,
        host,
        ..
    } = &mut *guard;

    stream
        .memcpy_htod(x, &mut *dx)
        .map_err(|e| format!("CUDA upload x: {e}"))?;
    // One metadata upload for the whole batch: four i64 per expert.
    let mut meta = Vec::with_capacity(4 * n);
    for m in metas {
        meta.extend_from_slice(&[m.goff, m.uoff, m.doff, m.kinds()]);
    }
    stream
        .memcpy_htod(&meta, &mut d_meta.slice_mut(0..4 * n))
        .map_err(|e| format!("CUDA upload meta: {e}"))?;
    stream
        .memcpy_htod(weights, &mut d_wts.slice_mut(0..n))
        .map_err(|e| format!("CUDA upload weights: {e}"))?;

    let ff_i = ff as i32;
    let hidden_i = hidden as i32;
    let hidden_ll = hidden as i64;
    let n_i = n as i32;
    let g_groups = (hidden / GROUP) as i32;
    let d_groups = (ff / GROUP) as i32;
    let stage = Stage::of(metas, hidden, ff, shared.cc);
    let rows = rows();
    let pad = stage_pad() as i32;
    {
        // ff rows per expert, `rows` rows per block, one grid slice per expert.
        let (func, smem) = match stage.gu {
            Some(_) => (&shared.gu_staged, stage.gu.map_or(0, |s| s.2)),
            None => (&shared.gu, 0),
        };
        let cfg = LaunchConfig {
            grid_dim: (ff.div_ceil(rows) as u32, n as u32, 1),
            block_dim: ((rows * 16) as u32, 1, 1),
            shared_mem_bytes: smem as u32,
        };
        let mut launch = stream.launch_builder(func);
        launch
            .arg(&*slab)
            .arg(&*dx)
            .arg(&mut *d_act)
            .arg(&*d_meta)
            .arg(&ff_i)
            .arg(&g_groups);
        let rg_i = stage.gu.map_or(0, |s| s.0 as i32);
        let ru_i = stage.gu.map_or(0, |s| s.1 as i32);
        if stage.gu.is_some() {
            launch.arg(&rg_i).arg(&ru_i).arg(&pad);
        }
        // SAFETY: the grid covers every (row, expert) of the batch, `act` holds
        // n * ff floats and `x` holds `hidden`, exactly what the arguments say.
        // The staged arm additionally has a 16-row window per projection, sized
        // by `Stage::of` and 16-byte aligned by `Packed` + `Buffers::bump`.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch expert_gu_batch: {e}"))?;
    }
    let _ = stage.gu.is_some();
    {
        let (func, smem) = match stage.down {
            Some(_) => (&shared.down_staged, stage.down.map_or(0, |s| s.1)),
            None => (&shared.down, 0),
        };
        let cfg = LaunchConfig {
            grid_dim: (hidden.div_ceil(rows) as u32, n as u32, 1),
            block_dim: ((rows * 16) as u32, 1, 1),
            shared_mem_bytes: smem as u32,
        };
        let mut launch = stream.launch_builder(func);
        launch
            .arg(&*slab)
            .arg(&*d_act)
            .arg(&mut *d_y)
            .arg(&*d_meta)
            .arg(&hidden_i)
            .arg(&d_groups);
        let rd_i = stage.down.map_or(0, |s| s.0 as i32);
        if stage.down.is_some() {
            launch.arg(&rd_i).arg(&pad);
        }
        // SAFETY: one block per (down row, expert); `act` holds n * ff floats,
        // `y` holds n * hidden.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch expert_down_batch: {e}"))?;
    }
    // A one-expert batch with weight 1 is the single-expert `run`: the down
    // row is already the answer, so skip the weighting launch.
    let trivial = n == 1 && weights[0] == 1.0;
    if !trivial {
        let blocks = hidden.div_ceil(WSUM as usize) as u32;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (WSUM, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&shared.wsum);
        launch
            .arg(&*d_y)
            .arg(&*d_wts)
            .arg(&mut *d_out)
            .arg(&hidden_ll)
            .arg(&n_i);
        // SAFETY: one thread per hidden element, reading n complete rows.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch expert_wsum: {e}"))?;
    }
    stream
        .synchronize()
        .map_err(|e| format!("CUDA sync: {e}"))?;

    // Exactly one copy back per call.
    let src = if trivial {
        d_y.slice(0..hidden)
    } else {
        d_out.slice(0..hidden)
    };
    stream
        .memcpy_dtoh(&src, host)
        .map_err(|e| format!("CUDA readback: {e}"))?;
    if !host.iter().all(|v| v.is_finite()) {
        return Err("non-finite output".into());
    }
    Ok(host.clone())
}

/// A single expert resident on CUDA, kept for callers that own one expert
/// rather than a routed batch.
///
/// This is now a thin view over the shared context: it reserves one region of
/// the shared slab and dispatches a one-expert batch, so an expert costs one
/// activation upload, two launches, one sync and one readback -- the shape the
/// probe measured at ~49 us. Regions are not returned to the registry's free
/// list on drop; the routed path ([`CudaExpertRegistry`]) is the one that
/// recycles.
pub struct CudaExpert {
    shared: Arc<Shared>,
    off: usize,
    len: usize,
    meta: Meta,
    hidden: usize,
    ff: usize,
    failed: bool,
}

impl std::fmt::Debug for CudaExpert {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaExpert")
            .field("hidden", &self.hidden)
            .field("ff", &self.ff)
            .field("off", &self.off)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

impl CudaExpert {
    /// The bytes this expert would own: the three packed projections (padded to
    /// 4) plus the activation, the intermediate row, the output row and the
    /// host readback window. `None` on a shape or type mismatch.
    pub fn bytes(gate: &Qt, up: &Qt, down: &Qt) -> Option<usize> {
        let (ff, hidden) = dims(gate, up, down)?;
        let packed = Packed::of(gate, up, down).len();
        // x (hidden) + act (ff) + out (hidden) + readback (hidden) floats. The
        // scratch is shared by the whole registry, so this figure is a
        // conservative per-entry charge that keeps callers' budget maths
        // meaningful.
        let floats = 3 * hidden + ff;
        floats.checked_mul(4)?.checked_add(packed)
    }

    pub fn new(gate: &Qt, up: &Qt, down: &Qt, budget: usize) -> Result<Self, String> {
        let (ff, hidden) = dims(gate, up, down).ok_or("unsupported expert shape")?;
        let need = Self::bytes(gate, up, down).ok_or("unsupported expert shape")?;
        if need > budget {
            return Err("expert exceeds CUDA budget".into());
        }
        let shared = shared()?;
        let packed = Packed::of(gate, up, down);
        let stream = shared.stream.clone();
        let off = {
            let mut buf = shared
                .buf
                .lock()
                .map_err(|_| "CUDA buffer lock poisoned".to_string())?;
            buf.bump(&stream, packed.len())?
        };
        let meta = upload(&shared, gate, up, down, off, &packed)?;
        Ok(Self {
            shared,
            off,
            len: packed.len(),
            meta,
            hidden,
            ff,
            failed: false,
        })
    }

    /// One expert pass: `down(silu(gate x) * (up x))`. `None` on any CUDA error
    /// or a non-finite output row, which is the caller's cue for the CPU expert.
    pub fn run(&mut self, x: &[f32]) -> Option<Vec<f32>> {
        if self.failed || x.len() != self.hidden {
            return None;
        }
        let meta = self.meta;
        let (hidden, ff) = (self.hidden, self.ff);
        let shared = Arc::clone(&self.shared);
        // A driver-level panic must not take the generation loop down with it.
        let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            dispatch(&shared, &[meta], &[1.0], hidden, ff, x)
        }));
        match attempt {
            Ok(Ok(y)) => Some(y),
            Ok(Err(e)) => {
                eprintln!("CUDA expert failed: {e}");
                self.failed = true;
                None
            }
            Err(_) => {
                eprintln!("CUDA expert panicked");
                self.failed = true;
                None
            }
        }
    }

    /// Slab bytes this expert occupies (packed weights only).
    pub fn packed_bytes(&self) -> usize {
        self.len
    }

    /// Slab offset of this expert's gate rows, for diagnostics.
    pub fn offset(&self) -> usize {
        self.off
    }
}

/// Upload one expert's three packed tensors into the slab at `off`.
fn upload(
    shared: &Shared,
    gate: &Qt,
    up: &Qt,
    down: &Qt,
    off: usize,
    packed: &Packed,
) -> Result<Meta, String> {
    let stream = shared.stream.clone();
    let gk = kind_of(gate.ty()).ok_or("unsupported gate type")?;
    let uk = kind_of(up.ty()).ok_or("unsupported up type")?;
    let dk = kind_of(down.ty()).ok_or("unsupported down type")?;
    let mut buf = shared
        .buf
        .lock()
        .map_err(|_| "CUDA buffer lock poisoned".to_string())?;
    let slab = &mut buf.slab;
    stream
        .memcpy_htod(gate.data(), &mut slab.slice_mut(off..off + packed.glen))
        .map_err(|e| format!("CUDA gate upload: {e}"))?;
    stream
        .memcpy_htod(
            up.data(),
            &mut slab.slice_mut(off + packed.glen..off + packed.glen + packed.ulen),
        )
        .map_err(|e| format!("CUDA up upload: {e}"))?;
    stream
        .memcpy_htod(
            down.data(),
            &mut slab.slice_mut(off + packed.glen + packed.ulen..off + packed.len()),
        )
        .map_err(|e| format!("CUDA down upload: {e}"))?;
    stream
        .synchronize()
        .map_err(|e| format!("CUDA sync: {e}"))?;
    Ok(Meta {
        goff: off as i64,
        uoff: (off + packed.glen) as i64,
        doff: (off + packed.glen + packed.ulen) as i64,
        gk,
        uk,
        dk,
    })
}

/// Counters for one [`CudaExpertRegistry`], mirroring
/// [`crate::cache::CacheStats`] plus the device-specific halves.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RegistryStats {
    /// Picks served from residency.
    pub hits: u64,
    /// Experts uploaded into the slab.
    pub uploads: u64,
    /// Entries dropped to make room.
    pub evictions: u64,
    /// `(block, expert)` pairs the registry will never try again.
    pub refuses: u64,
    /// Batched dispatches that reached the device and returned a row.
    pub batches: u64,
    /// Batches whose gate/up launch decoded from a staged shared-memory window
    /// (the rest used the byte-load arm, either by shape or by
    /// `SPILE_CUDA_STAGE=0`).
    pub staged: u64,
    /// Slab bytes currently charged to the budget.
    pub bytes_used: usize,
}

struct Entry {
    meta: Meta,
    /// Slab region this entry owns: `(offset, length)` handed back to the free
    /// list on eviction.
    off: usize,
    len: usize,
    /// Budget charge, i.e. [`CudaExpert::bytes`].
    need: usize,
    /// Recency stamp; larger is more recent.
    last: u64,
}

/// Why a pick could not be served. Everything except `Device` and `Budget-full`
/// is permanent for that `(block, expert)` and is remembered.
enum Refusal {
    /// Already known to be unservable.
    Remembered,
    /// Shape or type the kernels cannot express.
    Shape,
    /// Bigger than the whole budget: never becomes resident.
    TooBig,
    /// No room right now; transient, not remembered.
    Full,
    /// The device rejected an upload or the buffers are unusable.
    Device(String),
}

/// Every routed expert of a model, resident on one CUDA context.
///
/// Construct with a byte budget, then call [`run_topk`](Self::run_topk) once
/// per MoE layer per token. Experts upload lazily on first use, are charged
/// [`CudaExpert::bytes`] against the budget and are evicted least-recently-used
/// when an admission would exceed it (the same policy as
/// [`crate::cache::ExpertCache`]). Evicted or refused `(block, expert)` pairs
/// fall back to the caller's CPU path for the whole call.
pub struct CudaExpertRegistry {
    shared: Arc<Shared>,
    budget: usize,
    used: usize,
    clock: u64,
    entries: HashMap<(u16, usize), Entry>,
    /// Recency stamp -> key, so eviction is the first entry of a sorted map.
    lru: BTreeMap<u64, (u16, usize)>,
    /// `(offset, length)` regions returned by eviction, reused first-fit.
    free: Vec<(usize, usize)>,
    /// `(block, expert)` pairs that will never reach the device again.
    refused: HashSet<(u16, usize)>,
    stats: RegistryStats,
}

impl std::fmt::Debug for CudaExpertRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaExpertRegistry")
            .field("budget", &self.budget)
            .field("used", &self.used)
            .field("entries", &self.entries.len())
            .field("refused", &self.refused.len())
            .finish_non_exhaustive()
    }
}

impl CudaExpertRegistry {
    /// A registry bound to `budget` bytes of device weights, on the shared
    /// context (which is created here on first use).
    pub fn new(budget: usize) -> Result<Self, String> {
        Ok(Self {
            shared: shared()?,
            budget,
            used: 0,
            clock: 0,
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            free: Vec::new(),
            refused: HashSet::new(),
            stats: RegistryStats::default(),
        })
    }

    /// Registered experts.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether `(block, expert)` is resident (does not change recency).
    pub fn is_resident(&self, block: u16, expert: usize) -> bool {
        self.entries.contains_key(&(block, expert))
    }

    /// Whether `(block, expert)` was refused and will not be retried.
    pub fn is_refused(&self, block: u16, expert: usize) -> bool {
        self.refused.contains(&(block, expert))
    }

    pub fn stats(&self) -> RegistryStats {
        RegistryStats {
            bytes_used: self.used,
            ..self.stats
        }
    }

    pub fn budget(&self) -> usize {
        self.budget
    }

    /// Serve one routed MoE block: `x` is the block activation, `picks` the
    /// router's `(expert, weight)` list in router order, and `expert_weights`
    /// resolves a pick to its three packed projections.
    ///
    /// Returns one `hidden`-wide row with `sum_e weight_e * expert_e(x)`, or
    /// `None` if *any* pick cannot be served — missing tensor, unsupported
    /// shape, over budget, an earlier failure, or a device error — in which
    /// case the caller must serve the whole block on the CPU. The closure
    /// returns `None` for an expert the caller cannot supply; that is not
    /// remembered (it is a lookup miss, not a device verdict).
    ///
    /// All picks must share one `(ff, hidden)` shape: `x` is uploaded once and
    /// reused by every expert in the batch.
    #[allow(clippy::type_complexity)]
    pub fn run_topk<'t>(
        &mut self,
        block: u16,
        picks: &[(usize, f32)],
        expert_weights: &dyn Fn(u16, usize) -> Option<(&'t Qt, &'t Qt, &'t Qt)>,
        x: &[f32],
    ) -> Option<Vec<f32>> {
        if picks.is_empty() || picks.len() > MAX_BATCH {
            return None;
        }
        // A weight the device would turn into NaN is a caller error: refuse the
        // call rather than poison the row silently.
        if picks.iter().any(|p| !p.1.is_finite()) {
            return None;
        }
        let mut tensors = Vec::with_capacity(picks.len());
        for (expert, _) in picks {
            if self.refused.contains(&(block, *expert)) {
                return None;
            }
            tensors.push((*expert, expert_weights(block, *expert)?));
        }
        // One shape for the batch, checked before anything is uploaded.
        let mut shape: Option<(usize, usize)> = None;
        for (expert, (gate, up, down)) in &tensors {
            let Some(dim) = dims(gate, up, down) else {
                self.refuse(block, *expert);
                return None;
            };
            match shape {
                None => shape = Some(dim),
                Some(s) if s == dim => {}
                // Mixed shapes are a caller bug, not a device verdict.
                Some(_) => return None,
            }
        }
        let (ff, hidden) = shape?;
        if x.len() != hidden {
            return None;
        }
        let mut metas = Vec::with_capacity(picks.len());
        for (expert, (gate, up, down)) in &tensors {
            let meta = match self.ensure(block, *expert, gate, up, down) {
                Ok(meta) => meta,
                Err(Refusal::Remembered | Refusal::Shape | Refusal::TooBig | Refusal::Full) => {
                    return None
                }
                Err(Refusal::Device(msg)) => {
                    eprintln!("CUDA expert failed: {msg}");
                    self.refuse(block, *expert);
                    return None;
                }
            };
            metas.push(meta);
        }
        let weights: Vec<f32> = picks.iter().map(|p| p.1).collect();
        if Stage::of(&metas, hidden, ff, self.shared.cc).gu.is_some() {
            self.stats.staged += 1;
        }
        match dispatch(&self.shared, &metas, &weights, hidden, ff, x) {
            Ok(y) if y.len() == hidden => {
                self.stats.batches += 1;
                Some(y)
            }
            Ok(short) => {
                eprintln!(
                    "CUDA expert batch returned {} of {hidden} floats; falling back",
                    short.len()
                );
                for (expert, _) in picks {
                    self.refuse(block, *expert);
                }
                None
            }
            Err(msg) => {
                eprintln!("CUDA expert batch failed: {msg}");
                for (expert, _) in picks {
                    self.refuse(block, *expert);
                }
                None
            }
        }
    }

    /// Remember a `(block, expert)` pair as unservable. Decrements residency if
    /// the entry was already uploaded.
    fn refuse(&mut self, block: u16, expert: usize) {
        let key = (block, expert);
        if self.refused.insert(key) {
            self.stats.refuses += 1;
        }
        if let Some(e) = self.entries.remove(&key) {
            self.lru.remove(&e.last);
            self.used -= e.need;
            self.free.push((e.off, e.len));
        }
    }

    fn touch(&mut self, key: (u16, usize)) {
        self.clock += 1;
        let stamp = self.clock;
        if let Some(e) = self.entries.get_mut(&key) {
            self.lru.remove(&e.last);
            e.last = stamp;
            self.lru.insert(stamp, key);
        }
    }

    /// Make `extra` bytes of budget room by evicting least-recently-used
    /// entries, exactly like `ExpertCache::insert`.
    fn make_room(&mut self, extra: usize) -> Result<(), Refusal> {
        while self.used.saturating_add(extra) > self.budget {
            let Some((_, key)) = self.lru.pop_first() else {
                return Err(Refusal::Full);
            };
            let e = self
                .entries
                .remove(&key)
                .expect("lru index mirrors entries");
            self.used -= e.need;
            self.free.push((e.off, e.len));
            self.stats.evictions += 1;
        }
        Ok(())
    }

    /// A slab region of `len` bytes: a returned eviction first, then the bump
    /// tail (which may grow the arena).
    fn region(&mut self, len: usize) -> Result<usize, String> {
        if let Some(i) = self.free.iter().position(|f| f.1 >= len) {
            let f = &mut self.free[i];
            let off = f.0;
            f.0 += len;
            f.1 -= len;
            if f.1 == 0 {
                self.free.remove(i);
            }
            return Ok(off);
        }
        let stream = self.shared.stream.clone();
        let mut buf = self
            .shared
            .buf
            .lock()
            .map_err(|_| "CUDA buffer lock poisoned".to_string())?;
        buf.bump(&stream, len)
    }

    /// Admit `(block, expert)`, uploading its weights on first use.
    fn ensure(
        &mut self,
        block: u16,
        expert: usize,
        gate: &Qt,
        up: &Qt,
        down: &Qt,
    ) -> Result<Meta, Refusal> {
        let key = (block, expert);
        if let Some(e) = self.entries.get(&key) {
            let meta = e.meta;
            self.touch(key);
            self.stats.hits += 1;
            return Ok(meta);
        }
        if self.refused.contains(&key) {
            return Err(Refusal::Remembered);
        }
        dims(gate, up, down).ok_or(Refusal::Shape)?;
        let need = CudaExpert::bytes(gate, up, down).ok_or(Refusal::Shape)?;
        let packed = Packed::of(gate, up, down);
        if need > self.budget {
            self.refuse(block, expert);
            return Err(Refusal::TooBig);
        }
        // Only an admission that can actually fit copies the three windows.
        self.make_room(need)?;
        let off = match self.region(packed.len()) {
            Ok(off) => off,
            Err(msg) => return Err(Refusal::Device(msg)),
        };
        let meta = match upload(&self.shared, gate, up, down, off, &packed) {
            Ok(meta) => meta,
            Err(msg) => {
                self.free.push((off, packed.len()));
                return Err(Refusal::Device(msg));
            }
        };
        self.used += need;
        self.clock += 1;
        let stamp = self.clock;
        self.lru.insert(stamp, key);
        self.entries.insert(
            key,
            Entry {
                meta,
                off,
                len: packed.len(),
                need,
                last: stamp,
            },
        );
        self.stats.uploads += 1;
        Ok(meta)
    }
}

/// The device's compute capability, used to pick an NVRTC arch.
fn capability(ctx: &Arc<CudaContext>) -> (i32, i32) {
    use cudarc::driver::sys::CUdevice_attribute as A;
    let read = |a: A| ctx.attribute(a).unwrap_or(0);
    (
        read(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
        read(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
    )
}

/// The kernel source with the `spile::iq_tables` constants spliced in, so the
/// device and the CPU decode identical tables.
fn source() -> String {
    use std::fmt::Write as _;
    let mut tables = String::with_capacity(8 * 1024);

    tables.push_str("__device__ const unsigned int IQ3_GRID[256] = {\n    ");
    for (i, g) in IQ3XXS_GRID.iter().enumerate() {
        let _ = write!(
            tables,
            "0x{g:08x}u,{}",
            if i % 8 == 7 { "\n    " } else { " " }
        );
    }
    tables.push_str("};\n");

    tables.push_str("\n__device__ const unsigned char IQ3_SIGNS[128] = {\n    ");
    for (i, g) in KSIGNS_IQ2XS.iter().enumerate() {
        let _ = write!(
            tables,
            "0x{g:02x}u,{}",
            if i % 16 == 15 { "\n    " } else { " " }
        );
    }
    tables.push_str("};\n");

    tables.push_str("\n__device__ const signed char KV_IQ4[16] = {");
    for (i, v) in KVALUES_IQ4NL.iter().enumerate() {
        let _ = write!(
            tables,
            "{v},{}",
            if i % 8 == 7 && i != 15 { " " } else { "" }
        );
    }
    tables.push_str("};\n");

    SOURCE.replacen(TABLES, &tables, 1)
}

/// Compile the kernels for this device. `compute_XXa` exists for architectures
/// with an accelerated variant (90a, 120a); fall back to the plain arch when
/// NVRTC will not take the suffix, then to NVRTC's own default.
fn compile(maj: i32, min: i32) -> Result<Ptx, String> {
    let src = source();
    let base = format!("compute_{maj}{min}");
    let mut last = String::new();
    for arch in [format!("{base}a"), base] {
        let opts = CompileOptions {
            options: vec![
                format!("--gpu-architecture={arch}"),
                format!("--define-macro=ROWS_PER_BLOCK={}", rows()),
                format!("--define-macro=STAGE_SYNC={}", stage_sync()),
            ],
            ..Default::default()
        };
        match compile_ptx_with_opts(&src, opts) {
            Ok(ptx) => return Ok(ptx),
            Err(e) => last = format!("{arch}: {e}"),
        }
    }
    compile_ptx_with_opts(&src, CompileOptions::default())
        .map_err(|e| format!("NVRTC: {last}; default: {e}"))
}

/// The PTX image for `(maj, min)`, plus how long the compile took when this
/// call is the one that did it.
fn ptx_image(maj: i32, min: i32) -> Result<(Vec<u8>, Option<f64>), String> {
    if let Some(((m, n), bytes)) = &*PTX.lock().map_err(|_| "PTX cache poisoned")? {
        if (*m, *n) == (maj, min) {
            return Ok((bytes.clone(), None));
        }
    }
    let start = std::time::Instant::now();
    let ptx = compile(maj, min)?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let bytes = ptx
        .as_bytes()
        .ok_or("NVRTC: compiled PTX has no image")?
        .to_vec();
    *PTX.lock().map_err(|_| "PTX cache poisoned")? = Some(((maj, min), bytes.clone()));
    Ok((bytes, Some(ms)))
}

/// One PTX image per architecture: NVRTC is the expensive half, and the whole
/// process now shares one module anyway.
type PtxCache = std::sync::Mutex<Option<((i32, i32), Vec<u8>)>>;
static PTX: PtxCache = std::sync::Mutex::new(None);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::silu;
    use GgmlType::{IQ3_XXS, IQ4_XS, Q8_0};

    /// SplitMix64: the deterministic fixture bytes the probe uses.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    /// Random-packed blocks with the finite f16 scale word 0x2400 (probe form).
    fn fixture(ty: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let (be, bb) = ty.block();
        assert_eq!(cols % be, 0);
        let mut rng = Rng(seed);
        let mut data = vec![0u8; ty.n_bytes_for(cols).unwrap() * rows];
        for b in data.chunks_mut(8) {
            let w = rng.next().to_le_bytes();
            for (d, s) in b.iter_mut().zip(w) {
                *d = s;
            }
        }
        for blk in data.chunks_exact_mut(bb) {
            blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
        }
        data
    }

    fn activation(seed: usize, cols: usize) -> Vec<f32> {
        (0..cols)
            .map(|i| ((i * seed % 13) as f32 - 6.) / 16.)
            .collect()
    }

    /// One expert of the probe's shape: gate 512x2048 IQ3_XXS, up 512x2048
    /// IQ4_XS, down 2048x512 IQ4_XS.
    fn probe_expert() -> (Qt, Qt, Qt) {
        const FF: usize = 512;
        const HIDDEN: usize = 2048;
        let mk = |ty, rows, cols, seed| {
            Qt::from_parts(ty, rows, cols, fixture(ty, rows, cols, seed)).unwrap()
        };
        (
            mk(IQ3_XXS, FF, HIDDEN, 0xE1A7_0001),
            mk(IQ4_XS, FF, HIDDEN, 0xE1A7_0002),
            mk(IQ4_XS, HIDDEN, FF, 0xE1A7_0003),
        )
    }

    /// `count` experts of the probe's shape, distinct data per expert.
    fn probe_experts(count: usize) -> Vec<(Qt, Qt, Qt)> {
        const FF: usize = 512;
        const HIDDEN: usize = 2048;
        let mk = |ty, rows, cols, seed| {
            Qt::from_parts(ty, rows, cols, fixture(ty, rows, cols, seed)).unwrap()
        };
        (0..count)
            .map(|i| {
                let s = 0xE1A7_1000 + i as u64 * 16;
                (
                    mk(IQ3_XXS, FF, HIDDEN, s),
                    mk(IQ4_XS, FF, HIDDEN, s + 1),
                    mk(IQ4_XS, HIDDEN, FF, s + 2),
                )
            })
            .collect()
    }

    /// CPU reference through the same `Qt` fixtures: `matvec_rows` for gate and
    /// up, `silu(g) * u`, then `matvec_rows` for down.
    fn cpu_expert(gate: &Qt, up: &Qt, down: &Qt, x: &[f32]) -> Vec<f32> {
        let mut act = vec![0.; gate.rows()];
        let mut u = vec![0.; up.rows()];
        gate.matvec_rows(0, x, &mut act);
        up.matvec_rows(0, x, &mut u);
        for (g, u) in act.iter_mut().zip(&u) {
            *g = silu(*g) * u;
        }
        let mut out = vec![0.; down.rows()];
        down.matvec_rows(0, &act, &mut out);
        out
    }

    /// Router-weighted CPU reference: picks applied in router order.
    fn cpu_topk(experts: &[(Qt, Qt, Qt)], picks: &[(usize, f32)], x: &[f32]) -> Vec<f32> {
        let hidden = experts[0].0.cols();
        let mut out = vec![0.0f32; hidden];
        for (e, w) in picks {
            let (g, u, d) = &experts[*e];
            for (o, y) in out.iter_mut().zip(cpu_expert(g, u, d, x)) {
                *o += w * y;
            }
        }
        out
    }

    /// Relative error of `got` against `expect`, scaled by the reference peak
    /// so near-zero outputs are held to an absolute bound instead of an
    /// impossible ratio.
    fn rel_error(got: &[f32], expect: &[f32]) -> (f32, f32, usize) {
        let norm = expect.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let floor = 1e-3 * norm;
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut worst = 0usize;
        for (i, (g, c)) in got.iter().zip(expect).enumerate() {
            let d = (g - c).abs();
            if d > max_abs {
                max_abs = d;
                worst = i;
            }
            max_rel = max_rel.max(d / c.abs().max(floor));
        }
        (max_abs, max_rel, worst)
    }

    /// The probe's hardware test: one expert, GPU vs the CPU SwiGLU, plus the
    /// device and NVRTC cost printed once.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn swiglu_matches_cpu() {
        let (gate, up, down) = probe_expert();
        let x = activation(3, gate.cols());
        let expect = cpu_expert(&gate, &up, &down, &x);

        let need = CudaExpert::bytes(&gate, &up, &down).expect("probe shape must be supported");
        let mut expert = CudaExpert::new(&gate, &up, &down, need).expect("cuda expert");
        let got = expert.run(&x).expect("gpu run");
        assert_eq!(got.len(), expect.len());

        let (max_abs, max_rel, worst) = rel_error(&got, &expect);
        println!(
            "expert {} -> {} -> {}: max_abs {max_abs:.3e} (row {worst}) max_rel {max_rel:.3e}",
            gate.cols(),
            gate.rows(),
            down.rows()
        );
        assert!(
            max_rel <= 1e-3,
            "row {worst}: gpu {} cpu {} (max_abs {max_abs:.3e})",
            got[worst],
            expect[worst]
        );

        // Timing: one dtoh per call, the whole point of the resident layout.
        let reps = 20;
        let mut best = f64::INFINITY;
        for _ in 0..reps {
            let t = std::time::Instant::now();
            let _ = expert.run(&x).expect("gpu run");
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!(
            "expert e2e: {:.1} us/call best of {reps}; resident {} packed bytes, budget {}",
            best * 1e6,
            expert.packed_bytes(),
            need
        );
    }

    /// Contract: over-budget construction is an Err, wrong-length activations
    /// are refused, and shape/type mismatches never reach the device.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn contract() {
        const FF: usize = 256;
        const HIDDEN: usize = 512;
        let mk = |ty, rows, cols, seed| {
            Qt::from_parts(ty, rows, cols, fixture(ty, rows, cols, seed)).unwrap()
        };
        let gate = mk(IQ3_XXS, FF, HIDDEN, 11);
        let up = mk(IQ4_XS, FF, HIDDEN, 12);
        let down = mk(IQ4_XS, HIDDEN, FF, 13);

        let need = CudaExpert::bytes(&gate, &up, &down).expect("legal shape");
        let mut expert = CudaExpert::new(&gate, &up, &down, need).expect("cuda expert");
        let x = activation(3, HIDDEN);
        let y = expert.run(&x).expect("gpu run");
        assert_eq!(y.len(), HIDDEN);
        assert!(y.iter().all(|v| v.is_finite()));

        // Wrong activation length: refused, not written out of bounds.
        assert!(expert.run(&x[..HIDDEN - 1]).is_none());
        assert!(expert.run(&x[..0]).is_none());

        // Over-budget construction is an error, not a partial upload.
        assert!(CudaExpert::new(&gate, &up, &down, need - 1).is_err());
        assert_eq!(CudaExpert::bytes(&gate, &up, &down), Some(need));

        // Shape mismatch: up rows and down columns must both match gate rows.
        let tall = mk(IQ4_XS, FF * 2, HIDDEN, 14);
        assert!(CudaExpert::bytes(&gate, &tall, &down).is_none());
        let narrow = mk(IQ4_XS, HIDDEN, FF - SUPER, 15);
        assert!(CudaExpert::bytes(&gate, &up, &narrow).is_none());

        // A type the kernels have no arm for is rejected up front.
        let q8 = Qt::from_parts(
            Q8_0,
            HIDDEN,
            FF,
            vec![0u8; Q8_0.n_bytes_for(FF).unwrap() * HIDDEN],
        )
        .unwrap();
        assert!(CudaExpert::bytes(&gate, &up, &q8).is_none());
        assert!(CudaExpert::new(&gate, &up, &q8, 1 << 30).is_err());
    }

    /// The registry contract: a routed top-8 matches the CPU reference bit for
    /// bit in structure (same order, same weights), a budget too small to hold
    /// one expert refuses the whole call, and a NaN weight is refused rather
    /// than written into the row.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn registry_top8_matches_cpu() {
        const TOPK: usize = 8;
        let experts = probe_experts(TOPK);
        let hidden = experts[0].0.cols();
        let x = activation(5, hidden);
        let weights = [0.31f32, 0.22, 0.16, 0.12, 0.08, 0.05, 0.04, 0.02];
        let picks: Vec<(usize, f32)> = (0..TOPK).map(|e| (e, weights[e])).collect();
        let expect = cpu_topk(&experts, &picks, &x);

        let need = CudaExpert::bytes(&experts[0].0, &experts[0].1, &experts[0].2).unwrap();
        let mut reg = CudaExpertRegistry::new(need * TOPK + (1 << 20)).expect("registry");
        let lookup = |_b: u16, e: usize| {
            experts
                .get(e)
                .map(|(g, u, d)| (g as &Qt, u as &Qt, d as &Qt))
        };
        let got = reg
            .run_topk(0, &picks, &lookup, &x)
            .expect("batched top-8 run");
        assert_eq!(got.len(), hidden);
        assert_eq!(reg.len(), TOPK, "every pick should be resident");

        let (max_abs, max_rel, worst) = rel_error(&got, &expect);
        println!(
            "top-8 {} -> {} -> {}: max_abs {max_abs:.3e} (row {worst}) max_rel {max_rel:.3e}",
            hidden,
            experts[0].0.rows(),
            hidden
        );
        assert!(
            max_rel <= 1e-3,
            "row {worst}: gpu {} cpu {} (max_abs {max_abs:.3e})",
            got[worst],
            expect[worst]
        );

        // Second call is all hits: no re-upload.
        let stats = reg.stats();
        assert_eq!(stats.uploads, TOPK as u64);
        let _ = reg.run_topk(0, &picks, &lookup, &x).expect("warm run");
        assert_eq!(reg.stats().uploads, TOPK as u64, "warm call re-uploaded");
        assert!(reg.stats().hits >= TOPK as u64);

        // Refusals.
        let mut small = CudaExpertRegistry::new(need - 1).expect("registry");
        assert!(small.run_topk(0, &picks, &lookup, &x).is_none());
        assert!(small.is_refused(0, 0), "over-budget refusal not remembered");
        assert_eq!(small.stats().uploads, 0);

        let mut nan = CudaExpertRegistry::new(need * TOPK).expect("registry");
        let bad: Vec<(usize, f32)> = vec![(0, 1.0), (1, f32::NAN)];
        assert!(nan.run_topk(0, &bad, &lookup, &x).is_none());
        assert_eq!(nan.stats().uploads, 0, "NaN weight reached the device");

        // An expert the caller cannot supply is a miss, not a refusal.
        let mut missing = CudaExpertRegistry::new(need * TOPK).expect("registry");
        let absent: Vec<(usize, f32)> = vec![(0, 1.0), (TOPK + 3, 0.5)];
        assert!(missing.run_topk(0, &absent, &lookup, &x).is_none());
        assert!(!missing.is_refused(0, TOPK + 3));
    }

    /// Latency: batched top-8 on the device against the same work through
    /// `matvec_rows` on every rayon worker. Prints the numbers the evidence
    /// file records; asserts only that the device path is correct and faster
    /// than 20 ms per call, so a slow/contended box does not fail the suite.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn registry_top8_latency() {
        use rayon::prelude::*;

        const TOPK: usize = 8;
        const REPS: usize = 20;
        let experts = probe_experts(TOPK);
        let hidden = experts[0].0.cols();
        let x = activation(7, hidden);
        let picks: Vec<(usize, f32)> = (0..TOPK).map(|e| (e, 1.0 / TOPK as f32)).collect();
        let expect = cpu_topk(&experts, &picks, &x);

        let need = CudaExpert::bytes(&experts[0].0, &experts[0].1, &experts[0].2).unwrap();
        let mut reg = CudaExpertRegistry::new(need * TOPK * 4).expect("registry");
        let lookup = |_b: u16, e: usize| {
            experts
                .get(e)
                .map(|(g, u, d)| (g as &Qt, u as &Qt, d as &Qt))
        };
        // Warm-up: admission, PTX, first touch of every buffer.
        let got = reg.run_topk(0, &picks, &lookup, &x).expect("warm-up run");
        let (_, rel, _) = rel_error(&got, &expect);
        assert!(rel <= 1e-3, "warm-up row disagrees with CPU: {rel:.3e}");

        let mut gpu_best = f64::INFINITY;
        for _ in 0..REPS {
            let t = std::time::Instant::now();
            let _ = reg.run_topk(0, &picks, &lookup, &x).expect("gpu run");
            gpu_best = gpu_best.min(t.elapsed().as_secs_f64());
        }

        let mut cpu_best = f64::INFINITY;
        for _ in 0..REPS {
            let t = std::time::Instant::now();
            let parts: Vec<Vec<f32>> = picks
                .par_iter()
                .map(|(e, _)| {
                    let (g, u, d) = &experts[*e];
                    cpu_expert(g, u, d, &x)
                })
                .collect();
            let mut out = vec![0.0f32; hidden];
            for (p, y) in picks.iter().zip(parts) {
                for (o, v) in out.iter_mut().zip(y) {
                    *o += p.1 * v;
                }
            }
            cpu_best = cpu_best.min(t.elapsed().as_secs_f64());
            std::hint::black_box(&out);
        }

        println!(
            "top-8 latency: gpu {:.1} us, cpu rayon {:.1} us, speedup {:.2}x (threads {})",
            gpu_best * 1e6,
            cpu_best * 1e6,
            cpu_best / gpu_best,
            rayon::current_num_threads()
        );
        println!("registry stats: {:?}", reg.stats());
        assert!(gpu_best * 1e3 < 20.0, "device top-8 slower than 20 ms");
    }
}
