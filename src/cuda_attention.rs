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
//! | partial rotary cos/sin table for `pos` | host (tiny), uploaded |
//! | rotary rotation of q and k | device (`spile_attn_prep`) |
//! | K/V row append | device-to-device (`spile_attn_append`) |
//! | GQA softmax + weighted V sum + sigmoid gate | device (`spile_attn_core`) |
//! | `o` matvec | device, resident weights |
//! | block input `x` up, block output `y` down | host bus |
//!
//! The rotary table stays on the host on purpose: `theta.powf(...)` then
//! `cos`/`sin` has no bit-identical device twin, and it is `rope_dim/2` values
//! per step, so paying the upload removes a whole class of divergence from the
//! CPU reference.
//!
//! Out of scope: the sparse indexer / QSA path. This is dense attention over
//! every visible row. Callers must use `compress_ratios = [1]` with an
//! `indexer_top_k` at least the context length for `qwen4::attention::forward`
//! to agree, since the CPU path otherwise drops keys.

use crate::quant::GgmlType;
use crate::qwen4::{FullAttn, Qwen4Config};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
use std::sync::Arc;

/// The kernel source, embedded so the binary is self-contained.
const SOURCE: &str = include_str!("cuda_attention.cu");

/// Threads per projection block: one warp-reduction tree over strided lanes,
/// same as `cuda.rs`.
const BLOCK: u32 = 256;
/// Grid is capped so a row count above the 2^31-1 block limit still runs; the
/// kernel strides over rows.
const MAX_GRID: u32 = 65535;
/// The core kernel keeps one score per visible row in dynamic shared memory,
/// plus the reduction tree. 48 KiB is the portable static limit, so a
/// prototype with a single-pass softmax tops out here.
const MAX_CTX: usize = 8192;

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
    cos: CudaSlice<f32>,
    sin: CudaSlice<f32>,
    hidden: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_row: usize,
    ctx: usize,
    len: usize,
    rope_half: usize,
    eps: f32,
    theta: f32,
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
    /// Accumulated per-phase milliseconds; see [`Phases`].
    phases: Phases,
    /// When set, `step` synchronizes at every phase boundary so the phase
    /// numbers are execution time rather than submit time. Slower.
    sync_phases: bool,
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

/// One PTX image per architecture: a model builds one of these per
/// full-attention layer and NVRTC is the expensive half, so the second layer
/// reuses the first's image.
type PtxCache = std::sync::Mutex<Option<((i32, i32), Vec<u8>)>>;
static PTX: PtxCache = std::sync::Mutex::new(None);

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
        // Dense only. A sparse indexer config makes `attention::forward` drop
        // keys that the device would still attend to, so the two paths would
        // disagree without either one erroring: reject it here instead.
        let dense_ratio = c.compress_ratios.iter().all(|&r| r <= 1);
        if !dense_ratio || (c.compress_ratios.contains(&1) && c.indexer_top_k < ctx) {
            return None;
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
        let weights = w.q.data().len().next_multiple_of(4)
            + w.k.data().len().next_multiple_of(4)
            + w.v.data().len().next_multiple_of(4)
            + w.o.data().len().next_multiple_of(4);
        // x + qraw + q + krow + vrow + kc + vc + attn + y + norms + rope
        let floats =
            c.hidden + 2 * q_row + 2 * kv_row + kv_row + 2 * ctx * kv_row + 2 * q_row + 2 * hd + hd;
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
        let (q_kind, k_kind, v_kind, o_kind) = (
            kind_of(w.q.ty())?,
            kind_of(w.k.ty())?,
            kind_of(w.v.ty())?,
            kind_of(w.o.ty())?,
        );

        let dev = CudaContext::new(0).map_err(|e| format!("CUDA context: {e}"))?;
        let stream = dev.default_stream();
        let (maj, min) = capability(&dev);
        let (ptx, compiled) = ptx_image(maj, min)?;
        let module = dev
            .load_module(Ptx::from_binary(ptx))
            .map_err(|e| format!("CUDA load: {e}"))?;
        let func = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| format!("CUDA symbol {name}: {e}"))
        };
        let matvec = func("spile_attn_matvec")?;
        let prep = func("spile_attn_prep")?;
        let append = func("spile_attn_append")?;
        let core = func("spile_attn_core")?;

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
        let cos = floats(&vec![0.; rope_half.max(1)])?;
        let sin = floats(&vec![0.; rope_half.max(1)])?;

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
            hidden: cfg.hidden,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: hd,
            kv_row,
            ctx,
            len: 0,
            rope_half,
            eps: cfg.eps,
            theta: cfg.theta,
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
            phases: [0.; 6],
            sync_phases: false,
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

        // 0. Upload the block input and run the three projections. All four
        //    matvecs read the same resident `x`; nothing round-trips.
        if std::env::var("SPILE_ATTN_TRACE").is_ok() {
            eprintln!("attn step {pos}: upload");
        }
        stream
            .memcpy_htod(x, &mut self.x)
            .map_err(|e| format!("CUDA upload: {e}"))?;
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
        if std::env::var("SPILE_ATTN_TRACE").is_ok() {
            eprintln!("attn step {pos}: projections ok");
        }
        self.phases[0] += now.elapsed().as_secs_f64() * 1e3;
        now = std::time::Instant::now();

        // 1. Host-owned rotary table for this position, then the device-side
        //    per-head norm and rotation of q and k.
        let half = self.rope_half;
        let (mut cos, mut sin) = (Vec::with_capacity(half), Vec::with_capacity(half));
        for i in 0..half {
            let freq = self.theta.powf(-(i as f32) / half as f32);
            let angle = pos as f32 * freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
        if half > 0 {
            stream
                .memcpy_htod(&cos, &mut self.cos)
                .map_err(|e| format!("CUDA upload: {e}"))?;
            stream
                .memcpy_htod(&sin, &mut self.sin)
                .map_err(|e| format!("CUDA upload: {e}"))?;
        }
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
                .arg(&self.cos)
                .arg(&self.sin)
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
                .arg(&self.cos)
                .arg(&self.sin)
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
        if std::env::var("SPILE_ATTN_TRACE").is_ok() {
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
        if self.sync_phases {
            stream
                .synchronize()
                .map_err(|e| format!("CUDA sync: {e}"))?;
        }
        self.phases[2] += now.elapsed().as_secs_f64() * 1e3;
        now = std::time::Instant::now();

        // 3. GQA softmax over the visible rows, value sum, sigmoid gate.
        {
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
            let n = len as i32;
            let scale = 1.0 / (self.head_dim as f32).sqrt();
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
                .arg(&scale);
            unsafe { l.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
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

        let mut y = vec![0.; self.hidden];
        stream
            .memcpy_dtoh(&self.y, &mut y)
            .map_err(|e| format!("CUDA readback: {e}"))?;
        self.phases[5] += now.elapsed().as_secs_f64() * 1e3;
        let _ = now;

        if y.iter().all(|v| v.is_finite()) {
            Ok(y)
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

/// The device's compute capability, used to pick an NVRTC arch.
fn capability(ctx: &Arc<CudaContext>) -> (i32, i32) {
    use cudarc::driver::sys::CUdevice_attribute as A;
    let read = |a: A| ctx.attribute(a).unwrap_or(0);
    (
        read(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
        read(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
    )
}

/// Compile the kernel for this device. `compute_XXa` exists for architectures
/// with an accelerated variant (90a, 120a); fall back to the plain arch when
/// NVRTC will not take the suffix.
fn compile(maj: i32, min: i32) -> Result<Ptx, String> {
    let base = format!("compute_{maj}{min}");
    let mut last = String::new();
    for arch in [format!("{base}a"), base] {
        let opts = CompileOptions {
            options: vec![format!("--gpu-architecture={arch}")],
            ..Default::default()
        };
        match compile_ptx_with_opts(SOURCE, opts) {
            Ok(ptx) => return Ok(ptx),
            Err(e) => last = format!("{arch}: {e}"),
        }
    }
    compile_ptx_with_opts(SOURCE, CompileOptions::default())
        .map_err(|e| format!("NVRTC: {last}; default: {e}"))
}

/// The PTX image for `(maj, min)`, plus how long the compile took when this
/// call is the one that compiled it.
fn ptx_image(maj: i32, min: i32) -> Result<(Vec<u8>, Option<f64>), String> {
    if let Ok(g) = PTX.lock() {
        if let Some(((a, b), bytes)) = g.as_ref() {
            if (*a, *b) == (maj, min) {
                return Ok((bytes.clone(), None));
            }
        }
    }
    let t = std::time::Instant::now();
    let ptx = compile(maj, min)?;
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let bytes = ptx
        .as_bytes()
        .ok_or("NVRTC returned no PTX bytes")?
        .to_vec();
    if let Ok(mut g) = PTX.lock() {
        *g = Some(((maj, min), bytes.clone()));
    }
    Ok((bytes, Some(ms)))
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

    /// A sparse indexer config would make the CPU path drop keys the device
    /// attends to, so the shape gate must refuse it rather than mis-agree.
    #[test]
    fn sparse_indexer_config_is_rejected() {
        let mut c = cfg_at(128, 4, 2, 32, 8, 64);
        let w = weights(&c, true, 13);
        assert!(CudaAttn::bytes(&c, &w, c.ctx).is_some());
        c.compress_ratios = vec![8];
        assert!(CudaAttn::bytes(&c, &w, c.ctx).is_none(), "ratio 8");
        c.compress_ratios = vec![1];
        c.indexer_top_k = c.ctx - 1;
        assert!(CudaAttn::bytes(&c, &w, c.ctx).is_none(), "top_k < ctx");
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
}
