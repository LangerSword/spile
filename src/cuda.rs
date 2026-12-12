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
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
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

impl CudaHead {
    pub fn new(w: &Qt, budget: usize) -> Result<Self, String> {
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

        let ctx = CudaContext::new(0).map_err(|e| format!("CUDA context: {e}"))?;
        let stream = ctx.default_stream();

        let (maj, min) = capability(&ctx);
        let t = std::time::Instant::now();
        let ptx = compile(maj, min)?;
        let compile_ms = t.elapsed().as_secs_f64() * 1e3;

        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("CUDA load: {e}"))?;
        let func = module
            .load_function("spile_matvec")
            .map_err(|e| format!("CUDA symbol: {e}"))?;

        let weights = stream
            .clone_htod(w.data())
            .map_err(|e| format!("CUDA weights: {e}"))?;
        let input = stream
            .alloc_zeros::<f32>(cols)
            .map_err(|e| format!("CUDA input: {e}"))?;
        let output = stream
            .alloc_zeros::<f32>(rows)
            .map_err(|e| format!("CUDA output: {e}"))?;

        if !ANNOUNCED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let name = ctx.name().unwrap_or_else(|_| "unknown CUDA device".into());
            eprintln!(
                "CUDA: {name} (sm_{maj}{min}), NVRTC {compile_ms:.0} ms, {:?} {rows}x{cols}, {} packed bytes",
                w.ty(),
                w.data().len()
            );
        }

        Ok(Self {
            stream,
            func,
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
            let mut launch = stream.launch_builder(&self.func);
            launch
                .arg(&self.weights)
                .arg(&self.input)
                .arg(&mut self.output)
                .arg(&cols)
                .arg(&row_bytes)
                .arg(&kind)
                .arg(&rows);
            // SAFETY: grid, block and every argument match the kernel signature
            // and the buffers were sized from the same `rows`/`cols`.
            unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        }
        stream
            .memcpy_dtoh(&self.output, y)
            .map_err(|e| format!("CUDA readback: {e}"))?;
        Ok(())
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
fn compile(maj: i32, min: i32) -> Result<cudarc::nvrtc::Ptx, String> {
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
    // Last resort: let NVRTC choose, so a driver newer than the runtime's arch
    // table still has a path onto the GPU.
    compile_ptx_with_opts(SOURCE, CompileOptions::default())
        .map_err(|e| format!("NVRTC: {last}; default: {e}"))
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
