//! CUDA matvec backend (feature `cuda`).
//! Mirrors the `gpu::Head` contract: packed weights uploaded once at
//! construction, only activations and results cross the bus per call, and
//! any failure degrades to the CPU kernel instead of failing generation.
//!
//! The kernel is compiled from `cuda_matvec.cu` by NVRTC at construction, so
//! no `nvcc` is needed at build time — only the CUDA runtime and NVRTC shared
//! libraries (`libcudart.so.13`, `libnvrtc.so.13`).

use crate::quant::GgmlType;
use crate::tensor::Qt;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use std::sync::Arc;

/// The kernel source, embedded so the binary is self-contained.
const SOURCE: &str = include_str!("cuda_matvec.cu");

/// Threads per block: one warp-reduction tree over 256 strided lanes.
const BLOCK: u32 = 256;
/// Grid is capped so a row count above the 2^31-1 block limit still runs; the
/// kernel strides over rows.
const MAX_GRID: u32 = 65535;

/// Which `spile_weight` arm the kernel should take, matching `head.wgsl`'s KIND.
fn kind_of(t: GgmlType) -> Result<i32, String> {
    Ok(match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::Q4_0 => 2,
        GgmlType::Q8_0 => 3,
        GgmlType::Q6_K => 4,
        GgmlType::Q5_K => 5,
        t => return Err(format!("unsupported output type {t:?}")),
    })
}

/// A resident output projection on CUDA. Weights are packed on the device once;
/// each call ships one activation vector and returns one logit per row.
pub struct CudaHead {
    stream: Arc<CudaStream>,
    func: CudaFunction,
    /// Q8_0 fast path (same reduction tree, specialized decode); `None` when
    /// the PTX has no such symbol or the shape does not fit the fast path.
    func_q8: Option<CudaFunction>,
    /// Q8_0 row-staged path: identical arithmetic to `func_q8`, but the row is
    /// staged into shared memory with uint4 loads. Selected by default for the
    /// real head shape; `func_q8`/generic stay as fallbacks and for A/B tests.
    func_q8_rows: Option<CudaFunction>,
    /// Dynamic shared bytes for the row-staged path (8 rows), 0 when unused.
    shared_rows: u32,
    /// Warp-per-row Q8_0 paths (wave 55): one warp owns a row, so the block
    /// kernel's 8-warp reduce tree becomes eight registers per lane and the
    /// hot path has no `__syncthreads`. `_staged` additionally stages the row
    /// and `x` in shared. Same arithmetic as `func_q8_rows`, bit-for-bit.
    func_q8_warp: Option<CudaFunction>,
    func_q8_warp_staged: Option<CudaFunction>,
    /// Dynamic shared bytes for the staged warp kernel (x + 8 rows), 0 unused.
    shared_warp: u32,
    weights: CudaSlice<u8>,
    input: CudaSlice<f32>,
    output: CudaSlice<f32>,
    rows: usize,
    cols: usize,
    /// Bytes per row of the packed weight block, for the kernel's row stride.
    row_bytes: i64,
    kind: i32,
    grid: u32,
    failed: bool,
}

impl std::fmt::Debug for CudaHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaHead")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

/// Printed once per process: device identity and how long NVRTC took.
static ANNOUNCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Printed once per process when the first resident projection is uploaded.
///
/// Separate from [`ANNOUNCED`] on purpose: [`CudaDevice::open`] consumes that
/// flag to print the device line, so a head placed afterwards never announced
/// itself and a log with no "CUDA head" line looked like the head had stayed on
/// the host.
static HEAD_ANNOUNCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// One CUDA context and one compiled kernel module, shared by every
/// [`CudaHead`] built from it.
///
/// Placement of many small projections (the hyper-connection pairs: 82 sites x
/// one down window + one up matrix) must not pay a context and an NVRTC
/// compile per head — that is minutes of startup and 164 contexts. One device,
/// one compile, one stream per head.
pub struct CudaDevice {
    ctx: Arc<CudaContext>,
    module: Arc<cudarc::driver::CudaModule>,
}

impl CudaDevice {
    pub fn open() -> Result<Self, String> {
        // One device for the whole process ([`cuda_common::shared`]) and one
        // loaded copy of the matvec image, no matter how many heads are built:
        // placing one projection per tensor used to pay a full NVRTC compile
        // each time.
        let shared = crate::cuda_common::shared()?;
        let (maj, min) = shared.cc;
        let t = std::time::Instant::now();
        let (module, compiled) = crate::cuda_common::module_cached(
            SOURCE,
            &shared.ctx,
            shared.cc,
            &extra_opts(),
            &arch_candidates(maj, min),
        )?;
        if !ANNOUNCED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let name = shared
                .ctx
                .name()
                .unwrap_or_else(|_| "unknown CUDA device".into());
            let ms = compiled.unwrap_or_else(|| t.elapsed().as_secs_f64() * 1e3);
            eprintln!("CUDA: {name} (sm_{maj}{min}), NVRTC {ms:.0} ms");
        }
        Ok(Self {
            ctx: shared.ctx.clone(),
            module,
        })
    }

    /// A resident projection on this device: weights uploaded once, its own
    /// created (non-blocking, graph-capturable) stream - or the process-wide
    /// per-token stream when `SPILE_DEVICE_TOKEN_MB` is set.
    pub fn head(&self, w: &Qt, budget: usize) -> Result<CudaHead, String> {
        let stream = token_stream(&self.ctx)?;
        CudaHead::build(stream, self.module.clone(), w, budget)
    }
}

impl CudaHead {
    /// A head on its own context and module. Callers that place many
    /// projections (the hyper-connection pairs) should open one
    /// [`CudaDevice`] instead: each context pays its own NVRTC compile.
    pub fn new(w: &Qt, budget: usize) -> Result<Self, String> {
        CudaDevice::open()?.head(w, budget)
    }

    fn build(
        stream: Arc<CudaStream>,
        module: Arc<cudarc::driver::CudaModule>,
        w: &Qt,
        budget: usize,
    ) -> Result<Self, String> {
        let kind = kind_of(w.ty())?;
        let cols = w.cols();
        let rows = w.rows();
        if cols == 0
            || rows == 0
            || cols.checked_mul(rows).is_none_or(|n| n > u32::MAX as usize)
            || cols > 1 << 20
            || rows > 1 << 22
        {
            return Err("invalid CUDA matrix size".into());
        }
        // Same accounting as `Head::on`: padded weights plus one activation
        // vector and two row-sized f32 windows (result and readback).
        if w.data().len().div_ceil(4) * 4 + 4 * cols + 8 * rows > budget {
            return Err("output exceeds CUDA budget".into());
        }
        let row_bytes = (w.data().len() / rows) as i64;

        let func = module
            .load_function("spile_matvec")
            .map_err(|e| format!("CUDA symbol: {e}"))?;
        // Optional specialization: a missing symbol is not an error, the generic
        // kernel still runs. Measured SLOWER than generic on RTX 5060
        // (135.0 vs 100.3 us at 4096x2048, standalone probe), so it stays
        // opt-in via SPILE_Q8_FAST until a variant actually wins.
        let opts = matvec_opts();
        let func_q8 = if kind == 3 && cols.is_multiple_of(256) && opts.fast {
            module.load_function("spile_matvec_q8").ok()
        } else {
            None
        };
        // Row-staged Q8_0 path: the selected default for shapes where a whole
        // row is 16-byte strided (the 248320x2048 head's 2176-byte rows) and 8
        // rows of staging fit the 48 KiB default dynamic-shared limit. The
        // kernel's element-to-thread map and accumulation order are the
        // generic kernel's, so this is a pure load-path change; SPILE_Q8_BYTE
        // forces the byte-at-a-time kernels for an A/B measurement.
        let func_q8_rows = if kind == 3
            && cols.is_multiple_of(256)
            && (row_bytes as usize).is_multiple_of(16)
            && row_bytes as usize * 8 <= 48 << 10
            && !opts.byte
        {
            module.load_function("spile_matvec_q8_rows").ok()
        } else {
            None
        };
        // Dynamic shared bytes the row-staged kernel needs (8 rows).
        let shared_rows = if func_q8_rows.is_some() {
            (row_bytes as usize * 8) as u32
        } else {
            0
        };
        // Warp-per-row paths (wave 55). Same arithmetic as the row-staged
        // kernel, but one warp owns a row: 8 register accumulators instead of
        // an 8-warp shared reduction, so no `__syncthreads` on the hot path.
        // Gated on a word-addressable row stride (the quant byte and the block
        // scale are cut out of an aligned 32-bit word), `cols % 256` for the
        // `j = tid + 256k` partition, and a bounded `cols` so `x` plus 8 rows
        // of staging fit the default dynamic-shared limit.
        let warp_shape = kind == 3
            && cols.is_multiple_of(256)
            && cols <= 4096
            && (row_bytes as usize).is_multiple_of(16)
            && !opts.byte;
        let func_q8_warp = if warp_shape && opts.warp {
            module.load_function("spile_matvec_q8_warp").ok()
        } else {
            None
        };
        let func_q8_warp_staged =
            if func_q8_warp.is_some() && row_bytes as usize * 8 + cols * 4 <= 48 << 10 {
                module.load_function("spile_matvec_q8_warp_staged").ok()
            } else {
                None
            };
        let shared_warp = if func_q8_warp_staged.is_some() {
            (row_bytes as usize * 8 + cols * 4) as u32
        } else {
            0
        };

        let weights = stream
            .clone_htod(w.data())
            .map_err(|e| format!("CUDA weights: {e}"))?;
        let input = stream
            .alloc_zeros::<f32>(cols)
            .map_err(|e| format!("CUDA input: {e}"))?;
        let output = stream
            .alloc_zeros::<f32>(rows)
            .map_err(|e| format!("CUDA output: {e}"))?;

        if !HEAD_ANNOUNCED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "CUDA head: {:?} {rows}x{cols}, {} packed bytes ({} MiB resident)",
                w.ty(),
                w.data().len(),
                weights.len() >> 20
            );
        }

        Ok(Self {
            stream,
            func,
            func_q8,
            func_q8_rows,
            func_q8_warp,
            func_q8_warp_staged,
            shared_warp,
            shared_rows,
            weights,
            input,
            output,
            rows,
            cols,
            row_bytes,
            kind,
            grid: (rows as u32).min(MAX_GRID),
            failed: false,
        })
    }

    /// `y[r] = dot(row r, x)`. Returns false on any CUDA error and latches the
    /// failure so the caller falls back to the CPU kernel for the rest of the run.
    pub fn run(&mut self, x: &[f32], y: &mut [f32]) -> bool {
        if self.failed || x.len() != self.cols || y.len() != self.rows {
            return false;
        }
        // A driver-level panic must not take the generation loop down with it.
        let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.attempt(x, y)));
        match attempt {
            Ok(Ok(())) => true,
            Ok(Err(e)) => {
                eprintln!("CUDA matvec failed: {e}");
                self.failed = true;
                false
            }
            Err(_) => {
                eprintln!("CUDA matvec panicked");
                self.failed = true;
                false
            }
        }
    }

    /// Whether a launch already failed and the head latched itself off; the
    /// caller drops the placement and keeps the CPU kernel.
    pub fn is_failed(&self) -> bool {
        self.failed
    }

    /// Resident device bytes: packed weights plus the activation and result
    /// buffers. Used for the placement log's VRAM accounting.
    pub fn device_bytes(&self) -> usize {
        self.weights.len() + 4 * self.cols + 4 * self.rows
    }

    fn attempt(&mut self, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        let cfg = LaunchConfig {
            grid_dim: (self.grid, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let cols = self.cols as i32;
        let rows = self.rows as i32;
        let row_bytes = self.row_bytes;
        let kind = self.kind;
        let stream = self.stream.clone();
        stream
            .memcpy_htod(x, &mut self.input)
            .map_err(|e| format!("CUDA upload: {e}"))?;
        {
            if let Some(f) = &self.func_q8_warp_staged {
                // Warp-per-row, staged: 8 rows per block, x plus the rows in
                // shared; the grid covers ceil(rows/8) block starts.
                let cfg = LaunchConfig {
                    grid_dim: ((self.rows.div_ceil(8) as u32).min(MAX_GRID), 1, 1),
                    block_dim: (BLOCK, 1, 1),
                    shared_mem_bytes: self.shared_warp,
                };
                let mut launch = stream.launch_builder(f);
                launch
                    .arg(&self.weights)
                    .arg(&self.input)
                    .arg(&mut self.output)
                    .arg(&cols)
                    .arg(&row_bytes)
                    .arg(&rows);
                // SAFETY: argument shapes as the generic launch below; the
                // dynamic shared bytes are exactly x + 8 rows, checked at
                // construction against the default limit.
                unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
            } else if let Some(f) = &self.func_q8_warp {
                let cfg = LaunchConfig {
                    grid_dim: ((self.rows.div_ceil(8) as u32).min(MAX_GRID), 1, 1),
                    block_dim: (BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut launch = stream.launch_builder(f);
                launch
                    .arg(&self.weights)
                    .arg(&self.input)
                    .arg(&mut self.output)
                    .arg(&cols)
                    .arg(&row_bytes)
                    .arg(&rows);
                // SAFETY: a warp per row, no shared use; shapes as above.
                unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
            } else if let Some(f) = &self.func_q8_rows {
                // Row-staged path: 8 rows per block, so the grid covers
                // ceil(rows/8) block starts and the kernel strides.
                let cfg = LaunchConfig {
                    grid_dim: ((self.rows.div_ceil(8) as u32).min(MAX_GRID), 1, 1),
                    block_dim: (BLOCK, 1, 1),
                    shared_mem_bytes: self.shared_rows,
                };
                let mut launch = stream.launch_builder(f);
                launch
                    .arg(&self.weights)
                    .arg(&self.input)
                    .arg(&mut self.output)
                    .arg(&cols)
                    .arg(&row_bytes)
                    .arg(&rows);
                // SAFETY: same argument shapes as the generic launch; the
                // staging buffer is sized from row_bytes (8 rows, checked at
                // construction to fit the default dynamic-shared limit).
                unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
            } else if let Some(f) = &self.func_q8 {
                let mut launch = stream.launch_builder(f);
                launch
                    .arg(&self.weights)
                    .arg(&self.input)
                    .arg(&mut self.output)
                    .arg(&cols)
                    .arg(&row_bytes)
                    .arg(&rows);
                // SAFETY: same shapes as the generic launch below; the fast-path
                // kernel strides rows and reads one 34-byte block per element.
                unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
            } else {
                let mut launch = stream.launch_builder(&self.func);
                launch
                    .arg(&self.weights)
                    .arg(&self.input)
                    .arg(&mut self.output)
                    .arg(&cols)
                    .arg(&row_bytes)
                    .arg(&kind)
                    .arg(&rows);
                // SAFETY: grid, block and every argument match the kernel
                // signature and the buffers were sized from the same
                // `rows`/`cols`.
                unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
            }
        }
        stream
            .memcpy_dtoh(&self.output, y)
            .map_err(|e| format!("CUDA readback: {e}"))?;
        Ok(())
    }
}

/// `SPILE_DEVICE_TOKEN_MB` opts every per-token device component onto one
/// process-wide stream instead of one stream per component.
///
/// A token touches the attention block, the output head and (outside this
/// file) the DeltaNet block, strictly in sequence; with a stream per component
/// every hand-off is a queue switch, and the per-stream idle gap lands in the
/// submit time of whichever block follows it. Opting in puts them on the one
/// queue the device already runs in order.
///
/// Unset (the default) keeps the per-component stream, so placement, graph
/// capture and the un-instrumented behaviour are exactly what they were. Read
/// like `SPILE_Q8_FAST`: once per process in a shipped build, per call under
/// `cfg(test)` so a test can flip it between cases.
///
/// TODO(parent): migrate this into `Config` (config.rs) with the
/// other placement knobs; it is read from the environment here because that
/// file is not this lane's.
pub fn token_stream_shared() -> bool {
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("SPILE_DEVICE_TOKEN_MB").is_some())
    }
    #[cfg(test)]
    {
        std::env::var_os("SPILE_DEVICE_TOKEN_MB").is_some()
    }
}

/// A stream for one per-token component: the process-wide shared one when
/// [`token_stream_shared`] is on, otherwise a fresh created stream.
///
/// Sharing the queue only changes *ordering* of work that was already issued
/// in this order by the caller; every component stays the single owner of its
/// own buffers, which is this file's and the attention block's existing
/// invariant.
pub fn token_stream(ctx: &Arc<CudaContext>) -> Result<Arc<CudaStream>, String> {
    if !token_stream_shared() {
        return crate::cuda_common::make_stream(ctx);
    }
    static SHARED_STREAM: std::sync::OnceLock<Result<Arc<CudaStream>, String>> =
        std::sync::OnceLock::new();
    SHARED_STREAM
        .get_or_init(|| {
            let s = crate::cuda_common::make_stream(ctx)?;
            eprintln!("CUDA: SPILE_DEVICE_TOKEN_MB set, one shared per-token stream");
            Ok(s)
        })
        .clone()
}

/// Which matvec specializations to bind, resolved once per construction site.
///
/// `SPILE_Q8_FAST` opts into the `spile_matvec_q8` symbol (measured slower on
/// the 5060, kept for the sweep) and `SPILE_Q8_BYTE` forces the byte-at-a-time
/// kernels for an A/B measurement. Both are read once per process in a shipped
/// build; under `cfg(test)` they are read per call, because the tests flip them
/// between cases inside one process.
#[derive(Clone, Copy)]
struct MatvecOpts {
    fast: bool,
    byte: bool,
    /// `SPILE_Q8_WARP=0` opts out of the warp-per-row Q8_0 kernels (default on
    /// once they are bit-exact and faster; the switch exists for the A/B).
    warp: bool,
}

#[cfg(not(test))]
fn matvec_opts() -> MatvecOpts {
    static OPTS: std::sync::OnceLock<MatvecOpts> = std::sync::OnceLock::new();
    *OPTS.get_or_init(|| MatvecOpts {
        fast: std::env::var_os("SPILE_Q8_FAST").is_some(),
        byte: std::env::var_os("SPILE_Q8_BYTE").is_some(),
        warp: std::env::var("SPILE_Q8_WARP").map_or(true, |v| v != "0"),
    })
}

#[cfg(test)]
fn matvec_opts() -> MatvecOpts {
    MatvecOpts {
        fast: std::env::var_os("SPILE_Q8_FAST").is_some(),
        byte: std::env::var_os("SPILE_Q8_BYTE").is_some(),
        warp: std::env::var("SPILE_Q8_WARP").map_or(true, |v| v != "0"),
    }
}

/// Extra NVRTC options, for the codegen sweep: whitespace-separated tokens in
/// `SPILE_NVRTC_OPTS` are appended verbatim to the compile options. Test-only
/// by construction — a shipped build must never pick up a bit-breaking option
/// (e.g. `--fmad=true`) from the environment, and `compile()` is otherwise
/// byte-for-byte the same call it made before the sweep.
#[cfg(test)]
fn extra_opts() -> Vec<String> {
    std::env::var("SPILE_NVRTC_OPTS")
        .map(|s| s.split_whitespace().map(str::to_owned).collect())
        .unwrap_or_default()
}

#[cfg(not(test))]
fn extra_opts() -> Vec<String> {
    Vec::new()
}

/// Arch candidates for NVRTC: `compute_XXa` first when the family has an
/// accelerated variant (90a, 120a), then the plain arch. Test-only override:
/// `SPILE_NVRTC_ARCH` names one arch to compile for (the sweep uses it to
/// separate "PTX virtual arch" from "NVRTC option" as the source of the gap).
fn arch_candidates(maj: i32, min: i32) -> Vec<String> {
    let base = format!("compute_{maj}{min}");
    #[cfg(test)]
    if let Ok(a) = std::env::var("SPILE_NVRTC_ARCH") {
        return vec![a];
    }
    vec![format!("{base}a"), base]
}

/// A well-formed Q8_0 tensor: constant per-block scale, in-range quants, so
/// rows decode to finite values the CPU reference can be compared against.
#[cfg(test)]
fn q8_tensor(rows: usize, cols: usize) -> Qt {
    use GgmlType::Q8_0;
    let mut bytes = Vec::with_capacity(Q8_0.n_bytes_for(cols).unwrap() * rows);
    let scale = half::f16::from_f32(0.02).to_le_bytes();
    for r in 0..rows {
        for b in 0..cols / 32 {
            bytes.extend_from_slice(&scale);
            for j in 0..32 {
                bytes.push((((r * 7 + b * 3 + j) * 37) % 255) as u8);
            }
        }
    }
    Qt::from_parts(Q8_0, rows, cols, bytes).unwrap()
}

/// Random packs of every supported type, checked row by row against `Qt::row`.
#[test]
#[ignore = "requires CUDA hardware and NVRTC"]
fn packed_rows() {
    use GgmlType::*;
    for ty in [Q4_0, Q8_0, Q6_K, Q5_K, F16, F32] {
        let n = if ty == F32 { 65537 } else { 17 };
        let cols = if ty == F32 { 7 } else { 512 };
        let mut bytes = vec![0; ty.n_bytes_for(cols).unwrap() * n];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i * 73 + i / 11) as u8;
        }
        for b in bytes.chunks_exact_mut(ty.block().1) {
            let k = if ty == Q6_K { 208 } else { 0 };
            b[k..k + 2].copy_from_slice(&0x2400u16.to_le_bytes());
            if ty == Q5_K {
                b[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
            }
            if ty == F32 {
                b.copy_from_slice(&0.25f32.to_le_bytes())
            }
        }
        let w = Qt::from_parts(ty, n, cols, bytes).unwrap();
        let mut head = CudaHead::new(&w, 16 << 20).unwrap();
        for seed in [1, 3] {
            let x: Vec<_> = (0..cols)
                .map(|i| ((i * seed % 13) as f32 - 6.) / 16.)
                .collect();
            let mut y = vec![0.; n];
            assert!(head.run(&x, &mut y), "{ty:?} run failed");
            let mut row = vec![0.; cols];
            for (r, v) in y.iter().enumerate() {
                w.row(r, &mut row);
                let expected: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
                assert!(
                    (v - expected).abs() < 0.002,
                    "{ty:?} row {r}: {v} vs {expected}"
                );
            }
        }
    }
}

/// The reference shape `gpu::async_matches_sync` uses, plus the failure modes:
/// wrong lengths are refused, unsupported types and oversize budgets are Errs.
#[test]
#[ignore = "requires CUDA hardware and NVRTC"]
fn contract() {
    use GgmlType::*;
    let (n, cols) = (17, 512);
    let w = q8_tensor(n, cols);
    let mut head = CudaHead::new(&w, 64 << 20).unwrap();
    let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.) / 16.).collect();
    let mut y = vec![0.; n];
    assert!(head.run(&x, &mut y));
    assert!(y.iter().all(|v| v.is_finite()));
    // Wrong buffer lengths must refuse rather than write out of bounds.
    assert!(!head.run(&x[..cols - 1], &mut y));
    assert!(!head.run(&x, &mut y[..n - 1]));
    // Over-budget construction is an error, not a partial upload.
    assert!(CudaHead::new(&w, 1024).is_err());
    // A type the kernel has no arm for is rejected up front.
    let bad = Qt::from_parts(
        IQ4_NL,
        2,
        cols,
        vec![0u8; IQ4_NL.n_bytes_for(cols).unwrap() * 2],
    )
    .unwrap();
    let err = match CudaHead::new(&bad, 64 << 20) {
        Err(e) => e,
        Ok(_) => panic!("IQ4_NL must be rejected"),
    };
    assert!(err.contains("unsupported output type"), "{err}");
}

/// Regression: f16 subnormal scales (the common case for real Q6_K block
/// scales) must decode exactly, not at half value. The hand-rolled h2f in
/// the .cu sources once shipped an off-by-one exponent on the subnormal
/// path; fixtures with normal scales (0x2400) never caught it.
#[test]
#[ignore = "requires CUDA hardware and NVRTC"]
fn subnormal_scales_match_cpu() {
    use GgmlType::*;
    for ty in [Q8_0, Q6_K] {
        let (n, cols) = (3, 512);
        let mut bytes = vec![0u8; ty.n_bytes_for(cols).unwrap() * n];
        let mut seed = 7u32;
        for b in bytes.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 24) as u8;
        }
        let (_, bb) = ty.block();
        for blk in bytes.chunks_exact_mut(bb) {
            match ty {
                Q8_0 => blk[0..2].copy_from_slice(&0x0200u16.to_le_bytes()),
                _ => blk[208..210].copy_from_slice(&0x0200u16.to_le_bytes()),
            }
        }
        let w = Qt::from_parts(ty, n, cols, bytes).unwrap();
        let mut head = CudaHead::new(&w, 64 << 20).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.) / 16.).collect();
        let mut y = vec![0.; n];
        assert!(head.run(&x, &mut y), "{ty:?} run refused");
        let mut row = vec![0.; cols];
        for (r, v) in y.iter().enumerate() {
            w.row(r, &mut row);
            let expected: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
            assert!(
                (v - expected).abs() < 1e-4 * (1. + expected.abs()),
                "{ty:?} row {r}: gpu {v} cpu {expected}"
            );
        }
    }
}

/// One Q8 fast-path launch, borrowing the head's buffers as disjoint fields so
/// the launch builder can take `output` mutably at the same time as `func_q8`.
#[cfg(test)]
fn launch_q8(head: &mut CudaHead, cfg: LaunchConfig) -> Result<(), String> {
    let CudaHead {
        stream,
        func_q8,
        weights,
        input,
        output,
        rows,
        cols,
        row_bytes,
        ..
    } = head;
    let f = func_q8.as_ref().ok_or("no Q8 fast-path kernel")?;
    let (cols, rows, row_bytes) = (*cols as i32, *rows as i32, *row_bytes);
    let mut launch = stream.launch_builder(f);
    launch
        .arg(weights)
        .arg(input)
        .arg(output)
        .arg(&cols)
        .arg(&row_bytes)
        .arg(&rows);
    // SAFETY: shapes come from the buffers themselves; one block per row.
    unsafe { launch.launch(cfg) }
        .map(|_| ())
        .map_err(|e| format!("CUDA launch: {e}"))
}

/// Launch one resident kernel on already-uploaded buffers: 0 = generic
/// kind-dispatch, 1 = byte-at-a-time Q8, 2 = row-staged Q8. Used by the bit
/// identity and bandwidth tests, which must exclude the host copies.
#[cfg(test)]
impl CudaHead {
    fn launch_which(&mut self, which: u8) -> Result<(), String> {
        let CudaHead {
            stream,
            func,
            func_q8,
            func_q8_rows,
            func_q8_warp,
            func_q8_warp_staged,
            shared_warp,
            weights,
            input,
            output,
            rows,
            cols,
            row_bytes,
            kind,
            grid,
            shared_rows,
            ..
        } = self;
        let (cols, rows, row_bytes) = (*cols as i32, *rows as i32, *row_bytes);
        let cfg = match which {
            2 => LaunchConfig {
                grid_dim: (((rows as usize).div_ceil(8) as u32).min(MAX_GRID), 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: *shared_rows,
            },
            3 | 4 => LaunchConfig {
                grid_dim: (((rows as usize).div_ceil(8) as u32).min(MAX_GRID), 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: if which == 4 { *shared_warp } else { 0 },
            },
            _ => LaunchConfig {
                grid_dim: (*grid, 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            },
        };
        match which {
            0 => {
                let mut launch = stream.launch_builder(func);
                launch
                    .arg(weights)
                    .arg(input)
                    .arg(output)
                    .arg(&cols)
                    .arg(&row_bytes)
                    .arg(&*kind)
                    .arg(&rows);
                // SAFETY: one 256-thread block per row, arguments match.
                unsafe { launch.launch(cfg) }.map(|_| ())
            }
            3 | 4 => {
                let f = match which {
                    3 => func_q8_warp.as_ref().ok_or("no warp kernel")?,
                    _ => func_q8_warp_staged
                        .as_ref()
                        .ok_or("no staged warp kernel")?,
                };
                let mut launch = stream.launch_builder(f);
                launch
                    .arg(weights)
                    .arg(input)
                    .arg(output)
                    .arg(&cols)
                    .arg(&row_bytes)
                    .arg(&rows);
                // SAFETY: warp-per-row kernels share the byte kernel's
                // signature; 4's shared bytes are the staged layout size.
                unsafe { launch.launch(cfg) }.map(|_| ())
            }
            1 => {
                let f = func_q8.as_ref().ok_or("no byte kernel")?;
                let mut launch = stream.launch_builder(f);
                launch
                    .arg(weights)
                    .arg(input)
                    .arg(output)
                    .arg(&cols)
                    .arg(&row_bytes)
                    .arg(&rows);
                // SAFETY: as above; the byte kernel shares the signature.
                unsafe { launch.launch(cfg) }.map(|_| ())
            }
            _ => {
                let f = func_q8_rows.as_ref().ok_or("no row-staged kernel")?;
                let mut launch = stream.launch_builder(f);
                launch
                    .arg(weights)
                    .arg(input)
                    .arg(output)
                    .arg(&cols)
                    .arg(&row_bytes)
                    .arg(&rows);
                // SAFETY: staging buffer sized from row_bytes at construction.
                unsafe { launch.launch(cfg) }.map(|_| ())
            }
        }
        .map_err(|e| format!("CUDA launch: {e}"))
    }
}

/// A Q8_0 tensor filled block-wise (fast enough for the 540 MB head shape).
#[cfg(test)]
fn q8_tensor_blocks(rows: usize, cols: usize) -> Qt {
    use GgmlType::Q8_0;
    let row_bytes = Q8_0.n_bytes_for(cols).unwrap();
    let mut bytes = vec![0u8; row_bytes * rows];
    let scale = half::f16::from_f32(0.03125).to_le_bytes();
    let mut pat = [0u8; 32];
    for (i, b) in pat.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    for (r, row) in bytes.chunks_exact_mut(row_bytes).enumerate() {
        for (bi, blk) in row.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            blk[0..2].copy_from_slice(&scale);
            pat[0] = (r as u8).wrapping_add(bi as u8);
            blk[2..34].copy_from_slice(&pat);
        }
    }
    Qt::from_parts(Q8_0, rows, cols, bytes).unwrap()
}

/// The row-staged Q8_0 path must reproduce the generic kernel bit for bit at
/// the real 248320x2048 head shape, and so must the byte-at-a-time variant:
/// same grid/block, same per-thread accumulation order, only the loads differ.
/// A non-zero, finite output is demanded first (zeroed buffers compare equal).
#[test]
#[ignore = "requires CUDA hardware and NVRTC"]
fn q8_rows_bit_exact_at_head_shape() {
    std::env::set_var("SPILE_Q8_FAST", "1");
    let (n, cols) = (248320, 2048);
    let w = q8_tensor_blocks(n, cols);
    let mut head = CudaHead::new(&w, 2 << 30).unwrap();
    assert!(
        head.func_q8_rows.is_some(),
        "row-staged path not selected at the head shape"
    );
    assert!(head.func_q8.is_some(), "byte kernel not loaded");
    let x: Vec<f32> = (0..cols).map(|i| ((i % 37) as f32 - 18.) / 23.).collect();
    head.stream.memcpy_htod(&x, &mut head.input).unwrap();
    let mut bits = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (k, slot) in bits.iter_mut().enumerate() {
        head.launch_which(k as u8).unwrap();
        head.stream.synchronize().unwrap();
        let mut got = vec![0.0f32; n];
        head.stream.memcpy_dtoh(&head.output, &mut got).unwrap();
        assert!(
            got.iter().all(|v| v.is_finite()) && got.iter().any(|v| *v != 0.0),
            "kernel {k} produced no real signal"
        );
        *slot = got.iter().map(|v| v.to_bits()).collect();
    }
    assert_eq!(bits[1], bits[0], "byte kernel vs generic drifted");
    assert_eq!(bits[2], bits[0], "row-staged kernel vs generic drifted");
    assert_eq!(bits[3], bits[0], "warp-per-row kernel vs generic drifted");
    assert_eq!(bits[4], bits[0], "staged warp kernel vs generic drifted");
}

/// The row-staged kernel's arithmetic replayed on the host: 256 lanes each
/// accumulate `j = tid + 256k` in ascending `k` over the same decoded weights,
/// then the 8-warp shuffle tree. This is the gate for *any* NVRTC option the
/// sweep considers keeping: kernel-vs-kernel agreement (the test above) is
/// blind to an option that changes every arm the same way (`--fmad=true`
/// contracts `sc*q*xa` into an fma, `--use_fast_math` turns it on implicitly),
/// while a host replay in the source order catches the drift.
#[test]
#[ignore = "requires CUDA hardware and NVRTC"]
fn q8_rows_matches_cpu_oracle() {
    std::env::set_var("SPILE_Q8_FAST", "1");
    // Row-independent arithmetic: 256 rows prove the order, the 248320-row
    // shape costs minutes in a debug-profile host replay for no extra signal.
    let (n, cols) = (256, 2048);
    let w = q8_tensor_blocks(n, cols);
    let mut head = CudaHead::new(&w, 256 << 20).unwrap();
    assert!(
        head.func_q8_rows.is_some(),
        "row-staged path not selected at the head shape"
    );
    let x: Vec<f32> = (0..cols).map(|i| ((i % 37) as f32 - 18.) / 23.).collect();
    head.stream.memcpy_htod(&x, &mut head.input).unwrap();
    head.launch_which(2).unwrap();
    head.stream.synchronize().unwrap();
    let mut got = vec![0.0f32; n];
    head.stream.memcpy_dtoh(&head.output, &mut got).unwrap();
    assert!(got.iter().any(|v| *v != 0.0), "row-staged kernel is dead");

    let raw = w.data();
    let row_bytes = raw.len() / n;
    let reduce = |mut v: Vec<f32>| {
        for off in [16, 8, 4, 2, 1] {
            let src = v.clone();
            for i in 0..32 {
                if i + off < 32 {
                    v[i] = src[i] + src[i + off];
                }
            }
        }
        v[0]
    };
    let scale = |row: &[u8], k: usize, lane: usize| -> f32 {
        let base = (lane / 32 + 8 * k) * 34;
        let s = half::f16::from_bits(u16::from_le_bytes([row[base], row[base + 1]])).to_f32();
        let q = row[base + 2 + lane % 32] as i8;
        s * q as f32
    };
    // Two source-order replays: `mul + add` (what `--fmad=false` must produce)
    // and a contracted `fma` (NVRTC's default, fmad=true). Reporting which one
    // the compiled kernel matches is the codegen probe; requiring every row to
    // match the *same* one is the bit-exactness gate.
    let mut which: Option<&'static str> = None;
    for r in 0..n {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        let mut wants = [0.0f32; 2];
        for (kind, want) in wants.iter_mut().enumerate() {
            let mut warps = [0.0f32; 8];
            for (wid, wsum) in warps.iter_mut().enumerate() {
                let per_lane: Vec<f32> = (0..32)
                    .map(|lane| {
                        let tid = wid * 32 + lane;
                        let mut sum = 0.0f32;
                        for k in 0..cols / 256 {
                            let q = scale(row, k, tid);
                            let xa = x[tid + (k << 8)];
                            sum = if kind == 0 {
                                sum + q * xa
                            } else {
                                // `sum += q * xa` contracted: fma(q, xa, sum).
                                q.mul_add(xa, sum)
                            };
                        }
                        sum
                    })
                    .collect();
                *wsum = reduce(per_lane);
            }
            let block: Vec<f32> = (0..32)
                .map(|l| if l < 8 { warps[l] } else { 0.0 })
                .collect();
            *want = reduce(block);
        }
        let idx = (0..2).find(|&i| wants[i].to_bits() == got[r].to_bits());
        let name = match idx {
            Some(0) => "mul+add",
            Some(_) => "fma",
            None => panic!(
                "row {r}: kernel {} matches neither host replay (mul+add {} / fma {})",
                got[r], wants[0], wants[1]
            ),
        };
        match which {
            None => which = Some(name),
            Some(w) => assert_eq!(w, name, "row {r}: kernel mixes {w} and {name}"),
        }
    }
    eprintln!(
        "arithmetic: {} over {n} rows (NVRTC opts [{:?}])",
        which.unwrap(),
        std::env::var("SPILE_NVRTC_OPTS").unwrap_or_default()
    );
}

/// Bandwidth bench at the real head shape, device-resident (no htod/dtoh).
/// Prints ms and GB/s per kernel; the 540 MB Q8_0 read at ~224 GB/s is the
/// 2.4 ms floor the generic kernel was 6x off.
#[test]
#[ignore = "requires CUDA hardware and NVRTC"]
fn head_shape_bandwidth() {
    std::env::set_var("SPILE_Q8_FAST", "1");
    let (n, cols) = (248320, 2048);
    let w = q8_tensor_blocks(n, cols);
    let mut head = CudaHead::new(&w, 2 << 30).unwrap();
    let x: Vec<f32> = (0..cols).map(|i| ((i % 37) as f32 - 18.) / 23.).collect();
    head.stream.memcpy_htod(&x, &mut head.input).unwrap();
    let gb = (n * (cols / 32) * 34) as f64 / 1e9;
    // The option set under test, so a captured transcript says which row of the
    // sweep table it belongs to. Empty + empty is the shipped configuration.
    eprintln!(
        "opts [{:?}] arch [{:?}]",
        std::env::var("SPILE_NVRTC_OPTS").unwrap_or_default(),
        std::env::var("SPILE_NVRTC_ARCH").unwrap_or_default()
    );
    for (k, name) in ["generic", "q8_byte", "q8_rows", "q8_warp", "q8_warp_staged"]
        .into_iter()
        .enumerate()
    {
        let k = k as u8;
        for _ in 0..3 {
            head.launch_which(k).unwrap();
        }
        head.stream.synchronize().unwrap();
        let t = std::time::Instant::now();
        const ITERS: u32 = 20;
        for _ in 0..ITERS {
            head.launch_which(k).unwrap();
        }
        head.stream.synchronize().unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3 / ITERS as f64;
        eprintln!(
            "head {n}x{cols} {name}: {ms:.2} ms/launch, {:.1} GB/s ({gb:.2} GB/launch)",
            gb / (ms / 1e3)
        );
        // Bit fingerprint of this variant's output: identical across option
        // sets means the option did not change the arithmetic; a different
        // hash means it did (the row-staged and byte kernels are bit-exact to
        // generic by contract, so all three hashes must agree within a run).
        let mut got = vec![0.0f32; n];
        head.stream.memcpy_dtoh(&head.output, &mut got).unwrap();
        let hash = got.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
            (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3)
        });
        eprintln!("  {name} bits {hash:016x}");
    }
}

/// The Q8_0 fast path must be bit-identical to the generic kernel: same grid,
/// same 256-thread-per-row tree, same per-thread accumulation order. If this
/// ever drifts, the "isolated kernel win" was bought with different arithmetic.
#[test]
#[ignore = "requires CUDA hardware and NVRTC"]
fn q8_fast_path_bit_exact() {
    std::env::set_var("SPILE_Q8_FAST", "1");
    let (n, cols) = (64, 2048);
    let w = q8_tensor(n, cols);
    let mut fast = CudaHead::new(&w, 64 << 20).unwrap();
    assert!(fast.func_q8.is_some(), "fast path not selected for Q8_0");
    let mut slow = CudaHead::new(&w, 64 << 20).unwrap();
    slow.func_q8 = None; // force the generic kind-dispatch kernel
    let x: Vec<f32> = (0..cols).map(|i| ((i % 37) as f32 - 18.) / 23.).collect();
    let (mut a, mut b) = (vec![0.; n], vec![0.; n]);
    assert!(fast.run(&x, &mut a));
    assert!(slow.run(&x, &mut b));
    assert_eq!(a.len(), n);
    for (r, (p, q)) in a.iter().zip(&b).enumerate() {
        assert_eq!(
            p.to_bits(),
            q.to_bits(),
            "row {r}: fast {p} vs generic {q} (max_abs must stay 0)"
        );
    }
}

/// Prototype for the wave-17 full-token graph: capture a multi-launch *chain*
/// — three resident Q8 head launches with device-to-device handoffs between
/// them, reading/writing only fixed device buffers — on one created stream,
/// then replay it once per "token" with the activation refreshed from a pinned
/// staging buffer **outside** the capture.
///
/// That split is the whole contract a production full-token graph has to meet:
/// a capture may not contain a pageable host copy, so every per-token host
/// transfer has to land in a fixed device buffer the graph already reads. This
/// test is the smallest arrangement with that shape (upload → graph(replay) →
/// readback), and it is data-dependent through device memory, so a replay that
/// silently reused a stale activation cannot pass.
///
/// Asserts bit-identical logits vs the same chain launched directly, for four
/// different activations, and prints per-token wall time for both.
#[test]
#[ignore = "requires CUDA hardware and NVRTC"]
fn full_token_graph_prototype() {
    use cudarc::driver::sys::{CUgraphInstantiate_flags as Flags, CUstreamCaptureMode as Mode};
    std::env::set_var("SPILE_Q8_FAST", "1");
    let (n, cols) = (4096, 2048);
    let w = q8_tensor(n, cols);
    let mut head = CudaHead::new(&w, 512 << 20).unwrap();
    let stream = head.stream.clone();
    assert!(
        head.func_q8_rows.is_some(),
        "row-staged path not selected; prototype measures the shipped kernel"
    );
    // SAFETY: a pinned staging buffer we own for the length of the test; the
    // slice is freed with the allocation.
    let mut x_host = unsafe { head.input.context().alloc_pinned::<f32>(cols) }.unwrap();
    // One `token` = `HOPS` launches with a device-resident hop between each, i.e.
    // the shape of `y = Wk(...W1(W0 x))` without any host round trip in the
    // middle. Scale it from the environment (`SPILE_PROTO_HOPS`) to see where a
    // graph starts to pay: the production token is ~40 device calls.
    const HOPS: usize = 3;
    let hops: usize = std::env::var("SPILE_PROTO_HOPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(HOPS);
    let chain = |head: &mut CudaHead| -> Result<(), String> {
        for hop in 0..hops {
            head.launch_which(2)?;
            if hop + 1 < hops {
                // Feed the first `cols` logits back in as the next activation:
                // a real dependency through device memory, and capturable.
                head.stream
                    .memcpy_dtod(&head.output.slice(..cols), &mut head.input)
                    .map_err(|e| format!("dtod: {e}"))?;
            }
        }
        Ok(())
    };
    let tokens: Vec<Vec<f32>> = (0..4)
        .map(|t| {
            (0..cols)
                .map(|i| (((i + t * 7) % 37) as f32 - 18.) / 23.)
                .collect()
        })
        .collect();
    let upload = |head: &mut CudaHead,
                  x_host: &mut cudarc::driver::PinnedHostSlice<f32>,
                  x: &[f32]|
     -> Result<(), String> {
        x_host
            .as_mut_slice()
            .map_err(|e| format!("pinned: {e}"))?
            .copy_from_slice(x);
        head.stream
            .memcpy_htod(x_host, &mut head.input)
            .map_err(|e| format!("upload: {e}"))
    };

    // Direct reference: one chain per token, exactly as the layer would launch it.
    let mut want = Vec::new();
    for x in &tokens {
        upload(&mut head, &mut x_host, x).unwrap();
        chain(&mut head).unwrap();
        stream.synchronize().unwrap();
        let mut got = vec![0.0f32; n];
        stream.memcpy_dtoh(&head.output, &mut got).unwrap();
        assert!(
            got.iter().all(|v| v.is_finite()) && got.iter().any(|v| *v != 0.0),
            "direct chain produced no real signal"
        );
        want.push(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
    let t = std::time::Instant::now();
    for x in &tokens {
        upload(&mut head, &mut x_host, x).unwrap();
        chain(&mut head).unwrap();
    }
    stream.synchronize().unwrap();
    let direct = t.elapsed() / tokens.len() as u32;

    // The graph holds the launches and the hops only; the activation upload and
    // the logit readback stay outside it, which is what makes the capture legal.
    stream
        .begin_capture(Mode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .expect("begin_capture on the created stream");
    chain(&mut head).expect("chain under capture");
    let graph = stream
        .end_capture(Flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
        .expect("end_capture")
        .expect("capture produced no graph");
    graph.upload().expect("graph upload");
    stream.synchronize().expect("graph sync");

    let mut got = vec![0.0f32; n];
    for (t, x) in tokens.iter().enumerate() {
        upload(&mut head, &mut x_host, x).unwrap();
        stream.memset_zeros(&mut head.output).expect("memset");
        graph.launch().expect("replay");
        stream.synchronize().unwrap();
        stream.memcpy_dtoh(&head.output, &mut got).unwrap();
        assert_eq!(
            want[t],
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "token {t}: replay diverged from the direct chain"
        );
    }
    let t = std::time::Instant::now();
    for x in &tokens {
        upload(&mut head, &mut x_host, x).unwrap();
        graph.launch().expect("replay");
    }
    stream.synchronize().unwrap();
    let replay = t.elapsed() / tokens.len() as u32;
    eprintln!(
        "prototype: {hops} launches/token direct {direct:?} vs one replay {replay:?} ({:.2}x)",
        direct.as_secs_f64() / replay.as_secs_f64()
    );
}

/// CUDA-graph capture and replay on the head's *created* stream: capture N
/// launches of the resident Q8 kernel into a graph, replay it 100x against 800
/// direct launches, and bit-compare logits plus per-token wall time.
///
/// Everything stays device-resident here (no htod/dtoh) because a capture that
/// contains an async copy from pageable host memory is invalid — that is the
/// remaining constraint before the delta chain itself can be graphed.
#[test]
#[ignore = "requires CUDA hardware and NVRTC"]
fn graph_capture_replay() {
    use cudarc::driver::sys::{CUgraphInstantiate_flags as Flags, CUstreamCaptureMode as Mode};
    std::env::set_var("SPILE_Q8_FAST", "1");
    let (n, cols) = (4096, 2048);
    let w = q8_tensor(n, cols);
    let mut head = CudaHead::new(&w, 512 << 20).unwrap();
    assert!(
        head.func_q8.is_some(),
        "Q8 fast path not selected; graph test measures that kernel"
    );
    let cfg = LaunchConfig {
        grid_dim: (head.grid, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let stream = head.stream.clone();
    const REPEAT: usize = 8;
    // The capture must stay device-resident, but the *activation* still has to
    // be a real vector: with the zero-initialized input every row multiplies to
    // zero and a graph that did nothing would compare bit-equal.
    let x: Vec<f32> = (0..cols).map(|i| ((i % 37) as f32 - 18.) / 23.).collect();
    stream
        .memcpy_htod(&x, &mut head.input)
        .expect("activation upload");
    // Warm, then take the direct-launch reference and its time.
    for _ in 0..REPEAT {
        launch_q8(&mut head, cfg).unwrap();
    }
    stream.synchronize().expect("warm sync");

    let t = std::time::Instant::now();
    for _ in 0..100 {
        for _ in 0..REPEAT {
            launch_q8(&mut head, cfg).unwrap();
        }
    }
    stream.synchronize().expect("plain sync");
    let launches = t.elapsed() / 100;

    let mut want = vec![0.; n];
    stream
        .memcpy_dtoh(&head.output, &mut want)
        .expect("reference readback");
    // A faulted kernel leaves zeroed buffers behind: two zero vectors compare
    // bit-equal and would fake graph identity, so demand a real signal first.
    assert!(
        want.iter().all(|v| v.is_finite()),
        "reference logits contain non-finite values"
    );
    assert!(
        want.iter().any(|v| *v != 0.0),
        "reference logits are all zero; kernel did not run"
    );

    // Capture on the created stream. This is the assertion the previous wave
    // could not make: on the legacy default stream it fails with
    // CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED.
    stream
        .begin_capture(Mode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .expect("begin_capture on the head's created stream");
    for _ in 0..REPEAT {
        launch_q8(&mut head, cfg).unwrap();
    }
    let graph = stream
        .end_capture(Flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
        .expect("end_capture")
        .expect("capture produced no graph");
    graph.upload().expect("graph upload");
    stream.synchronize().expect("graph sync");

    // Zero the output first: a replay that silently did nothing must not pass.
    stream.memset_zeros(&mut head.output).expect("memset");
    let t = std::time::Instant::now();
    for _ in 0..100 {
        graph.launch().unwrap();
    }
    stream.synchronize().expect("replay sync");
    let replay = t.elapsed() / 100;

    let mut got = vec![0.; n];
    stream
        .memcpy_dtoh(&head.output, &mut got)
        .expect("replay readback");
    assert_eq!(
        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "graph replay changed the logits"
    );
    eprintln!(
        "graph: {REPEAT} launches {:?}/token ({:.1} us per launch) vs one replay {:?}/token",
        launches,
        launches.as_secs_f64() * 1e6 / REPEAT as f64,
        replay
    );
}
