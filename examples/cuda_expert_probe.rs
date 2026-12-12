//! CUDA probe: can IQ3_XXS and IQ4_XS expert rows run as a GPU dequant-dot
//! kernel, and does it beat the prior wgpu/Vulkan probe?
//!
//! Standalone binary (no `src/` changes). Builds the same 512x2048 fixture as
//! `examples/expert_gpu_probe.rs` (random packs, finite f16 scale word 0x2400),
//! compiles the CUDA kernel at runtime with NVRTC - the lookup tables are
//! emitted into the `.cu` source from the `spile::iq_tables` constants - and
//! compares the per-row dot against `spile::quant::dot_row`.
//!
//! Usage:
//!   cargo run --release --example cuda_expert_probe --features cuda -- [iq3|iq4]
//!
//! Env: `ROWS` (default 512), `REPS` (default 20).

use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

use spile::iq_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
use spile::ops::silu;
use spile::quant::{dot_row, GgmlType};
use spile::tensor::Qt;

const COLS: usize = 2048;
const ROWS_DEFAULT: usize = 512;
const REPS_DEFAULT: usize = 20;
/// Threads per row: 2048 values / 32 = 64 quant sub-groups.
const THREADS: u32 = 64;

/// Prior wgpu/Vulkan probe minima on the RTX 5060 Laptop (ns/row).
const WGPU_IQ3_XXS_NS: f64 = 128.8;
const WGPU_IQ4_XS_NS: f64 = 143.0;

/// SplitMix64: deterministic fixture bytes, same as `examples/expert_gpu_probe.rs`.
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

/// Random-packed blocks with a finite f16 scale at offset 0..2.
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

/// Emit the lookup tables as `__constant__` arrays straight from the Rust consts.
fn cuda_source() -> String {
    let mut s = String::with_capacity(16 * 1024);
    s.push_str(
        r#"
// Exact IEEE f16 -> f32 (no cuda_fp16.h needed, so NVRTC needs no include path).
__device__ __forceinline__ float h2f(unsigned int h) {
    unsigned int sg = (h >> 15) & 1u;
    unsigned int ex = (h >> 10) & 0x1Fu;
    unsigned int mn = h & 0x3FFu;
    float v;
    if (ex == 0u) v = (float)mn * 5.960464477539063e-8f;     // 2^-24, exact
    else if (ex == 31u) v = mn ? __int_as_float(0x7fc00000) : __int_as_float(0x7f800000);
    else v = __int_as_float(((ex + 112u) << 23) | (mn << 13));
    return sg ? -v : v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// One thread == one 32-value quant sub-group; 64 threads == one 2048-col row.
__device__ __forceinline__ void row_reduce(float acc, float * out, int row) {
    __shared__ float red[2];
    int t = (int)threadIdx.x;
    float w = warp_sum(acc);
    if ((t & 31) == 0) red[t >> 5] = w;
    __syncthreads();
    if (t == 0) out[row] = red[0] + red[1];
}
"#,
    );

    s.push_str("\n__constant__ unsigned int IQ3_GRID[256] = {\n    ");
    for (i, g) in IQ3XXS_GRID.iter().enumerate() {
        s.push_str(&format!(
            "0x{g:08x}u,{}",
            if i % 8 == 7 { "\n    " } else { " " }
        ));
    }
    s.push_str("};\n");

    s.push_str("\n__constant__ unsigned char IQ3_SIGNS[128] = {\n    ");
    for (i, g) in KSIGNS_IQ2XS.iter().enumerate() {
        s.push_str(&format!(
            "0x{g:02x}u,{}",
            if i % 16 == 15 { "\n    " } else { " " }
        ));
    }
    s.push_str("};\n");

    s.push_str("\n__constant__ signed char KV_IQ4[16] = {");
    for (i, v) in KVALUES_IQ4NL.iter().enumerate() {
        s.push_str(&format!(
            "{v},{}",
            if i % 8 == 7 && i != 15 { " " } else { "" }
        ));
    }
    s.push_str("};\n");

    s.push_str(
        r#"
// IQ3_XXS: 98-byte block = f16 d | 64 B grid indices | 8 x (4-bit scale + 4 x 7-bit sign mask)
extern "C" __global__ void __launch_bounds__(64) iq3_dot(
    const unsigned char * __restrict__ w,
    const float * __restrict__ x,
    float * __restrict__ out)
{
    const int row = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const int blk = t >> 3;   // 256-value super-block within the row
    const int grp = t & 7;    // 32-value sub-group within the super-block
    const unsigned char * b = w + ((long long)row * 8 + blk) * 98;
    const float d = h2f((unsigned int)b[0] | ((unsigned int)b[1] << 8));
    const unsigned char * ap = b + 66 + 4 * grp;
    const unsigned int aux = (unsigned int)ap[0] | ((unsigned int)ap[1] << 8)
        | ((unsigned int)ap[2] << 16) | ((unsigned int)ap[3] << 24);
    const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    const int base = blk * 256 + grp * 32;
    const unsigned char * qs = b + 2 + grp * 8;

    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int signs = (unsigned int)IQ3_SIGNS[(aux >> (7 * l)) & 127u];
        const unsigned int g1 = IQ3_GRID[qs[2 * l]];
        const unsigned int g2 = IQ3_GRID[qs[2 * l + 1]];
        const int o = base + l * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float s1 = (signs & (1u << j)) ? -1.f : 1.f;
            const float s2 = (signs & (1u << (j + 4))) ? -1.f : 1.f;
            a0 += db * (float)((g1 >> (8 * j)) & 0xFFu) * s1 * x[o + j];
            a1 += db * (float)((g2 >> (8 * j)) & 0xFFu) * s2 * x[o + 4 + j];
        }
    }
    row_reduce(a0 + a1, out, row);
}

// IQ4_XS: 136-byte block = f16 d | u16 scales_h | 4 B scales_l | 128 B nibbles
extern "C" __global__ void __launch_bounds__(64) iq4_dot(
    const unsigned char * __restrict__ w,
    const float * __restrict__ x,
    float * __restrict__ out)
{
    const int row = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const int blk = t >> 3;
    const int grp = t & 7;
    const unsigned char * b = w + ((long long)row * 8 + blk) * 136;
    const float d = h2f((unsigned int)b[0] | ((unsigned int)b[1] << 8));
    const unsigned int sh = (unsigned int)b[2] | ((unsigned int)b[3] << 8);
    const int ls = (int)(((unsigned int)b[4 + (grp >> 1)] >> (4 * (grp & 1))) & 0xFu)
        | (int)(((sh >> (2 * grp)) & 3u) << 4);
    const float dl = d * (float)(ls - 32);
    const unsigned char * q = b + 8 + grp * 16;
    const int base = blk * 256 + grp * 32;

    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        a0 += dl * (float)KV_IQ4[q[j] & 0xF] * x[base + j];
        a1 += dl * (float)KV_IQ4[q[j] >> 4] * x[base + 16 + j];
    }
    row_reduce(a0 + a1, out, row);
}

// --- End-to-end expert path: gate(IQ3_XXS) + up(IQ4_XS), silu*mul, down ---

// One expert's gate/up row is 512 cols = 2 super-blocks, so a 64-thread block
// covers 4 rows: 16 lanes per row, each lane one 32-value subgroup. Gate and up
// are dotted in the same pass and silu(gate)*up lands on the device; `e` is
// blockIdx.y so a grid of (rows/4, experts) handles a whole top-k batch.
extern "C" __global__ void __launch_bounds__(64) gu_fused(
    const unsigned char * __restrict__ gw,
    const unsigned char * __restrict__ uw,
    const float * __restrict__ x,
    float * __restrict__ act,
    long long g_stride, long long u_stride, int rows)
{
    const int lane = (int)threadIdx.x & 15;
    const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 4);
    const int e = (int)blockIdx.y;
    const int blk = lane >> 3;
    const int grp = lane & 7;
    const int base = blk * 256 + grp * 32;

    const unsigned char * b = gw + e * g_stride + ((long long)row * 2 + blk) * 98;
    const float d = h2f((unsigned int)b[0] | ((unsigned int)b[1] << 8));
    const unsigned char * ap = b + 66 + 4 * grp;
    const unsigned int aux = (unsigned int)ap[0] | ((unsigned int)ap[1] << 8)
        | ((unsigned int)ap[2] << 16) | ((unsigned int)ap[3] << 24);
    const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    const unsigned char * qs = b + 2 + grp * 8;

    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int signs = (unsigned int)IQ3_SIGNS[(aux >> (7 * l)) & 127u];
        const unsigned int g1 = IQ3_GRID[qs[2 * l]];
        const unsigned int g2 = IQ3_GRID[qs[2 * l + 1]];
        const int o = base + l * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float s1 = (signs & (1u << j)) ? -1.f : 1.f;
            const float s2 = (signs & (1u << (j + 4))) ? -1.f : 1.f;
            a0 += db * (float)((g1 >> (8 * j)) & 0xFFu) * s1 * x[o + j];
            a1 += db * (float)((g2 >> (8 * j)) & 0xFFu) * s2 * x[o + 4 + j];
        }
    }

    const unsigned char * bu = uw + e * u_stride + ((long long)row * 2 + blk) * 136;
    const float du = h2f((unsigned int)bu[0] | ((unsigned int)bu[1] << 8));
    const unsigned int sh = (unsigned int)bu[2] | ((unsigned int)bu[3] << 8);
    const int ls = (int)(((unsigned int)bu[4 + (grp >> 1)] >> (4 * (grp & 1))) & 0xFu)
        | (int)(((sh >> (2 * grp)) & 3u) << 4);
    const float dl = du * (float)(ls - 32);
    const unsigned char * q = bu + 8 + grp * 16;

    float c0 = 0.f, c1 = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        c0 += dl * (float)KV_IQ4[q[j] & 0xF] * x[base + j];
        c1 += dl * (float)KV_IQ4[q[j] >> 4] * x[base + 16 + j];
    }

    float wg = a0 + a1;
    float wu = c0 + c1;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        wg += __shfl_down_sync(0xffffffffu, wg, off, 16);
        wu += __shfl_down_sync(0xffffffffu, wu, off, 16);
    }
    if (lane == 0) {
        act[(long long)e * rows + row] = wg / (1.f + expf(-wg)) * wu;
    }
}

// Down projection: IQ4_XS, same per-row dot as iq4_dot but indexed by expert
// with a per-expert activation segment, so one launch covers a top-k batch.
extern "C" __global__ void __launch_bounds__(64) iq4_dot_batch(
    const unsigned char * __restrict__ w,
    const float * __restrict__ x,
    float * __restrict__ out,
    long long w_stride, int x_stride, int rows)
{
    const int row = (int)blockIdx.x;
    const int e = (int)blockIdx.y;
    const int t = (int)threadIdx.x;
    const int blk = t >> 3;
    const int grp = t & 7;
    const unsigned char * b = w + e * w_stride + ((long long)row * 8 + blk) * 136;
    const float d = h2f((unsigned int)b[0] | ((unsigned int)b[1] << 8));
    const unsigned int sh = (unsigned int)b[2] | ((unsigned int)b[3] << 8);
    const int ls = (int)(((unsigned int)b[4 + (grp >> 1)] >> (4 * (grp & 1))) & 0xFu)
        | (int)(((sh >> (2 * grp)) & 3u) << 4);
    const float dl = d * (float)(ls - 32);
    const unsigned char * q = b + 8 + grp * 16;
    const int base = blk * 256 + grp * 32;
    const float * xe = x + (long long)e * x_stride;

    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        a0 += dl * (float)KV_IQ4[q[j] & 0xF] * xe[base + j];
        a1 += dl * (float)KV_IQ4[q[j] >> 4] * xe[base + 16 + j];
    }

    __shared__ float rd[2];
    const float wsum = warp_sum(a0 + a1);
    if ((t & 31) == 0) rd[t >> 5] = wsum;
    __syncthreads();
    if (t == 0) out[(long long)e * rows + row] = rd[0] + rd[1];
}
"#,
    );
    s
}

/// NVRTC `--gpu-architecture` for the running device, or `None` to take the default.
fn arch_flag(major: i32, minor: i32) -> Option<String> {
    let s = match (major, minor) {
        (7, 0) => "sm_70",
        (7, 5) => "sm_75",
        (8, 0) => "sm_80",
        (8, 6) => "sm_86",
        (8, 9) => "sm_89",
        (9, 0) => "sm_90",
        (10, 0) => "sm_100",
        (10, 1) => "sm_101",
        (12, 0) => "sm_120",
        _ => return None,
    };
    Some(format!("--gpu-architecture={s}"))
}

struct Gpu {
    stream: Arc<CudaStream>,
    func: CudaFunction,
    x_dev: CudaSlice<f32>,
    out_dev: CudaSlice<f32>,
    w_dev: CudaSlice<u8>,
    cfg: LaunchConfig,
}

impl Gpu {
    fn new(ty: GgmlType, data: &[u8], rows: usize, cols: usize) -> Result<Self, String> {
        let ctx = CudaContext::new(0).map_err(|e| format!("CudaContext::new: {e}"))?;
        let major = ctx.attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        );
        let minor = ctx.attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        );
        let (major, minor) = (
            major.map_err(|e| format!("attr major: {e}"))?,
            minor.map_err(|e| format!("attr minor: {e}"))?,
        );
        println!(
            "device: {} (sm_{major}{minor})",
            ctx.name().unwrap_or_else(|_| "?".into())
        );
        let mut opts = CompileOptions {
            ftz: Some(true),
            prec_div: Some(true),
            prec_sqrt: Some(true),
            fmad: Some(true),
            ..Default::default()
        };
        if let Some(a) = arch_flag(major, minor) {
            opts.options.push(a);
        }
        let ptx = compile_ptx_with_opts(cuda_source(), opts).map_err(|e| format!("nvrtc: {e}"))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("load_module: {e}"))?;
        let name = match ty {
            GgmlType::IQ3_XXS => "iq3_dot",
            GgmlType::IQ4_XS => "iq4_dot",
            t => return Err(format!("no kernel for {t:?}")),
        };
        let func = module
            .load_function(name)
            .map_err(|e| format!("load_function({name}): {e}"))?;
        let stream = ctx.default_stream();
        let w_dev = stream
            .clone_htod(data)
            .map_err(|e| format!("clone_htod(w): {e}"))?;
        let x_dev = stream
            .alloc_zeros::<f32>(cols)
            .map_err(|e| format!("alloc x: {e}"))?;
        let out_dev = stream
            .alloc_zeros::<f32>(rows)
            .map_err(|e| format!("alloc out: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 8,
        };
        Ok(Self {
            stream,
            func,
            x_dev,
            out_dev,
            w_dev,
            cfg,
        })
    }

    /// Launch only: activations and weights are already resident on the device.
    fn launch(&self) -> Result<(), String> {
        let mut la = self.stream.launch_builder(&self.func);
        la.arg(&self.w_dev);
        la.arg(&self.x_dev);
        la.arg(&self.out_dev);
        unsafe { la.launch(self.cfg) }.map_err(|e| format!("launch: {e}"))?;
        self.stream.synchronize().map_err(|e| format!("sync: {e}"))
    }

    /// Full call: activation in over the bus, launch, results back.
    fn run(&mut self, x: &[f32]) -> Result<Vec<f32>, String> {
        self.stream
            .memcpy_htod(x, &mut self.x_dev)
            .map_err(|e| format!("htod x: {e}"))?;
        self.launch()?;
        self.stream
            .clone_dtoh(&self.out_dev)
            .map_err(|e| format!("dtoh out: {e}"))
    }

    fn out(&self) -> Result<Vec<f32>, String> {
        self.stream
            .clone_dtoh(&self.out_dev)
            .map_err(|e| format!("dtoh out: {e}"))
    }
}

fn cpu_single(ty: GgmlType, data: &[u8], rows: usize, x: &[f32]) -> f32 {
    let stride = ty.n_bytes_for(COLS).unwrap();
    let mut sum = 0.0;
    for r in 0..rows {
        sum += dot_row(ty, &data[r * stride..(r + 1) * stride], x);
    }
    sum
}

fn cpu_rayon(ty: GgmlType, data: &[u8], rows: usize, x: &[f32]) -> f32 {
    use rayon::prelude::*;
    let stride = ty.n_bytes_for(COLS).unwrap();
    (0..rows)
        .into_par_iter()
        .map(|r| dot_row(ty, &data[r * stride..(r + 1) * stride], x))
        .sum()
}

fn best<F: FnMut() -> f32>(reps: usize, mut f: F) -> (f64, f32) {
    let mut acc = 0.0;
    let mut t = f64::INFINITY;
    for _ in 0..reps {
        let now = Instant::now();
        acc += f();
        t = t.min(now.elapsed().as_secs_f64());
    }
    (t, acc)
}

fn best_result<F: FnMut() -> Result<(), String>>(reps: usize, mut f: F) -> f64 {
    let mut t = f64::INFINITY;
    for _ in 0..reps {
        let now = Instant::now();
        if let Err(e) = f() {
            println!("gpu error: {e}");
            return f64::NAN;
        }
        t = t.min(now.elapsed().as_secs_f64());
    }
    t
}

fn probe(ty: GgmlType, rows: usize, reps: usize) {
    println!("\n=== {ty:?}  {rows} rows x {COLS} cols (CUDA, NVRTC) ===");
    let data = fixture(ty, rows, COLS, 0x51ED_0000 + rows as u64);
    let x = activation(3, COLS);
    let stride = ty.n_bytes_for(COLS).unwrap();
    let (be, bb) = ty.block();
    println!(
        "fixture: {:.3} MiB, {} blocks/row x {} B, row stride {} B",
        data.len() as f64 / (1 << 20) as f64,
        COLS / be,
        bb,
        stride
    );

    let (t_single, sum_single) = best(reps, || cpu_single(ty, &data, rows, &x));
    let (t_ray, sum_ray) = best(reps, || cpu_rayon(ty, &data, rows, &x));
    let expect: Vec<f32> = (0..rows)
        .map(|r| dot_row(ty, &data[r * stride..(r + 1) * stride], &x))
        .collect();

    let per_row = |t: f64| t * 1e9 / rows as f64;

    let mut gpu = match Gpu::new(ty, &data, rows, COLS) {
        Ok(g) => g,
        Err(e) => {
            println!("GPU unavailable: {e}");
            println!(
                "ns/row: cpu_1thread={:.1}  cpu_rayon={:.1}",
                per_row(t_single),
                per_row(t_ray)
            );
            return;
        }
    };

    // Warm up, then measure launch-only and full-call paths.
    let mut got = match gpu.run(&x) {
        Ok(v) => v,
        Err(e) => {
            println!("GPU warmup failed: {e}");
            return;
        }
    };
    let t_e2e = best_result(reps, || gpu.run(&x).map(|_| ()));
    let t_kern = best_result(reps, || gpu.launch());
    if let Ok(v) = gpu.out() {
        got = v;
    }

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut worst = 0usize;
    let mut bad = 0usize;
    for r in 0..rows {
        let d = (got[r] - expect[r]).abs();
        let rel = d / expect[r].abs().max(1e-6);
        if d > max_abs {
            max_abs = d;
            worst = r;
        }
        max_rel = max_rel.max(rel);
        if d != 0.0 {
            bad += 1;
        }
    }
    println!(
        "gpu vs dot_row: max_abs={max_abs:.3e} (row {worst}) max_rel={max_rel:.3e} rows_diff={bad}/{rows}"
    );
    println!(
        "sum gpu {:.6} | cpu single {:.6} | cpu rayon {:.6}",
        got.iter().sum::<f32>(),
        sum_single / reps as f32,
        sum_ray / reps as f32
    );

    println!(
        "ns/row: gpu_kernel={:.1}  gpu_e2e={:.1}  cpu_1thread={:.1}  cpu_rayon={:.1}",
        per_row(t_kern),
        per_row(t_e2e),
        per_row(t_single),
        per_row(t_ray)
    );
    println!(
        "batch wall: gpu_kernel={:.1}us gpu_e2e={:.1}us cpu_1thr={:.1}us cpu_rayon={:.1}us -> {:.2} GFLOP/s (kernel)",
        t_kern * 1e6,
        t_e2e * 1e6,
        t_single * 1e6,
        t_ray * 1e6,
        2.0 * rows as f64 * COLS as f64 / t_kern / 1e9
    );
    let base = match ty {
        GgmlType::IQ3_XXS => WGPU_IQ3_XXS_NS,
        _ => WGPU_IQ4_XS_NS,
    };
    println!(
        "vs prior wgpu probe {base:.1} ns/row: kernel {:.2}x {} | e2e {:.2}x {}",
        base / per_row(t_kern),
        if per_row(t_kern) < base {
            "BEAT"
        } else {
            "LOSE"
        },
        base / per_row(t_e2e),
        if per_row(t_e2e) < base {
            "BEAT"
        } else {
            "LOSE"
        }
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let which = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .cloned()
        .unwrap_or_default();
    let rows = std::env::var("ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(ROWS_DEFAULT);
    let reps = std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(REPS_DEFAULT);
    let experts = std::env::var("EXPERTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|e| *e > 0)
        .unwrap_or(8);
    let host = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "?".into());
    println!("host {host} | rows {rows} | reps {reps} | threads/row {THREADS} | experts {experts}");
    match which.as_str() {
        "iq3" => probe(GgmlType::IQ3_XXS, rows, reps),
        "iq4" => probe(GgmlType::IQ4_XS, rows, reps),
        "swiglu" => swiglu_single(reps),
        "batch" | "batched" => batch_e2e(experts, reps),
        _ => {
            probe(GgmlType::IQ3_XXS, rows, reps);
            probe(GgmlType::IQ4_XS, rows, reps);
            swiglu_single(reps);
            batch_e2e(experts, reps);
        }
    }
}

// ---------------------------------------------------------------------------
// End-to-end expert path: resident weights, fused gate+up+silu on device, then
// the down projection. CPU reference is the same fixtures as `spile::Qt`
// tensors going through `matvec_rows` + a silu loop (rayon, default threads).
// ---------------------------------------------------------------------------

const HIDDEN: usize = 512;
/// Intermediate width: gate/up rows and down columns.
const FFN: usize = COLS;

/// Minimum wall time of `reps` runs of `f`, in seconds.
fn time_best<F: FnMut() -> Result<(), String>>(reps: usize, mut f: F) -> Result<f64, String> {
    let mut t = f64::INFINITY;
    for _ in 0..reps {
        let now = Instant::now();
        f()?;
        t = t.min(now.elapsed().as_secs_f64());
    }
    Ok(t)
}

/// The three expert projections, resident in device memory.
struct ExpertGpu {
    stream: Arc<CudaStream>,
    gu: CudaFunction,
    down: CudaFunction,
    x_dev: CudaSlice<f32>,
    act_dev: CudaSlice<f32>,
    out_dev: CudaSlice<f32>,
    gate_dev: CudaSlice<u8>,
    up_dev: CudaSlice<u8>,
    down_dev: CudaSlice<u8>,
    gate_stride: i64,
    up_stride: i64,
    down_stride: i64,
    experts: usize,
}

impl ExpertGpu {
    fn new(gate: &[u8], up: &[u8], down: &[u8], experts: usize) -> Result<Self, String> {
        let gate_stride = (gate.len() / experts) as i64;
        let up_stride = (up.len() / experts) as i64;
        let down_stride = (down.len() / experts) as i64;
        let ctx = CudaContext::new(0).map_err(|e| format!("CudaContext::new: {e}"))?;
        let major = ctx
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(|e| format!("attr major: {e}"))?;
        let minor = ctx
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(|e| format!("attr minor: {e}"))?;
        let mut opts = CompileOptions {
            ftz: Some(true),
            prec_div: Some(true),
            prec_sqrt: Some(true),
            fmad: Some(true),
            ..Default::default()
        };
        if let Some(a) = arch_flag(major, minor) {
            opts.options.push(a);
        }
        let ptx = compile_ptx_with_opts(cuda_source(), opts).map_err(|e| format!("nvrtc: {e}"))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("load_module: {e}"))?;
        let gu = module
            .load_function("gu_fused")
            .map_err(|e| format!("load_function(gu_fused): {e}"))?;
        let down_k = module
            .load_function("iq4_dot_batch")
            .map_err(|e| format!("load_function(iq4_dot_batch): {e}"))?;
        let stream = ctx.default_stream();
        let n_act = experts * FFN;
        let n_out = experts * HIDDEN;
        let x_dev = stream
            .alloc_zeros::<f32>(HIDDEN)
            .map_err(|e| format!("alloc x: {e}"))?;
        let act_dev = stream
            .alloc_zeros::<f32>(n_act)
            .map_err(|e| format!("alloc act: {e}"))?;
        let out_dev = stream
            .alloc_zeros::<f32>(n_out)
            .map_err(|e| format!("alloc out: {e}"))?;
        let gate_dev = stream
            .clone_htod(gate)
            .map_err(|e| format!("clone_htod(gate): {e}"))?;
        let up_dev = stream
            .clone_htod(up)
            .map_err(|e| format!("clone_htod(up): {e}"))?;
        let down_dev = stream
            .clone_htod(down)
            .map_err(|e| format!("clone_htod(down): {e}"))?;
        Ok(Self {
            stream,
            gu,
            down: down_k,
            x_dev,
            act_dev,
            out_dev,
            gate_dev,
            up_dev,
            down_dev,
            gate_stride,
            up_stride,
            down_stride,
            experts,
        })
    }

    fn cfg_gu(&self) -> LaunchConfig {
        LaunchConfig {
            grid_dim: ((FFN / 4) as u32, self.experts as u32, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    fn cfg_down(&self) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (HIDDEN as u32, self.experts as u32, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    fn launch_gu(&self) -> Result<(), String> {
        let mut la = self.stream.launch_builder(&self.gu);
        la.arg(&self.gate_dev);
        la.arg(&self.up_dev);
        la.arg(&self.x_dev);
        la.arg(&self.act_dev);
        la.arg(&self.gate_stride);
        la.arg(&self.up_stride);
        la.arg(&(FFN as i32));
        unsafe { la.launch(self.cfg_gu()) }.map_err(|e| format!("launch gu_fused: {e}"))?;
        Ok(())
    }

    fn launch_down(&self) -> Result<(), String> {
        let mut la = self.stream.launch_builder(&self.down);
        la.arg(&self.down_dev);
        la.arg(&self.act_dev);
        la.arg(&self.out_dev);
        la.arg(&self.down_stride);
        la.arg(&(FFN as i32));
        la.arg(&(HIDDEN as i32));
        unsafe { la.launch(self.cfg_down()) }.map_err(|e| format!("launch iq4_dot_batch: {e}"))?;
        Ok(())
    }

    fn upload_x(&mut self, x: &[f32]) -> Result<(), String> {
        self.stream
            .memcpy_htod(x, &mut self.x_dev)
            .map_err(|e| format!("htod x: {e}"))
    }

    fn sync(&self) -> Result<(), String> {
        self.stream.synchronize().map_err(|e| format!("sync: {e}"))
    }

    /// One full expert pass with the stream synchronized once at the end.
    fn run(&mut self, x: &[f32]) -> Result<(), String> {
        self.upload_x(x)?;
        self.launch_gu()?;
        self.launch_down()?;
        self.sync()
    }

    fn read_act(&self) -> Result<Vec<f32>, String> {
        self.stream
            .clone_dtoh(&self.act_dev)
            .map_err(|e| format!("dtoh act: {e}"))
    }

    fn read_out(&self) -> Result<Vec<f32>, String> {
        self.stream
            .clone_dtoh(&self.out_dev)
            .map_err(|e| format!("dtoh out: {e}"))
    }
}

/// CPU reference: the same fixtures as `Qt` tensors, `matvec_rows` + silu loop.
struct CpuExpert {
    gate: Qt,
    up: Qt,
    down: Qt,
}

impl CpuExpert {
    fn new(gate: &[u8], up: &[u8], down: &[u8], experts: usize) -> Result<Self, String> {
        let mk = |ty: GgmlType, rows: usize, cols: usize, bytes: &[u8]| {
            Qt::from_parts(ty, rows * experts, cols, bytes.to_vec())
                .ok_or_else(|| "Qt::from_parts rejected fixture".to_string())
        };
        Ok(Self {
            gate: mk(GgmlType::IQ3_XXS, FFN, HIDDEN, gate)?,
            up: mk(GgmlType::IQ4_XS, FFN, HIDDEN, up)?,
            down: mk(GgmlType::IQ4_XS, HIDDEN, FFN, down)?,
        })
    }

    fn forward_into(&self, e: usize, x: &[f32], up: &mut [f32], act: &mut [f32], out: &mut [f32]) {
        self.gate.matvec_rows(e * FFN, x, act);
        self.up.matvec_rows(e * FFN, x, up);
        for (g, u) in act.iter_mut().zip(up.iter()) {
            *g = silu(*g) * u;
        }
        self.down.matvec_rows(e * HIDDEN, act, out);
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn per_expert_fixtures(experts: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut gate = Vec::new();
    let mut up = Vec::new();
    let mut down = Vec::new();
    for e in 0..experts {
        let seed = 0xE1A7_0000 + e as u64;
        gate.extend(fixture(GgmlType::IQ3_XXS, FFN, HIDDEN, seed * 3 + 1));
        up.extend(fixture(GgmlType::IQ4_XS, FFN, HIDDEN, seed * 3 + 2));
        down.extend(fixture(GgmlType::IQ4_XS, HIDDEN, FFN, seed * 3 + 3));
    }
    (gate, up, down)
}

fn swiglu_single(reps: usize) {
    println!(
        "\n=== single expert e2e: gate IQ3_XXS {FFN}x{HIDDEN} + up IQ4_XS {FFN}x{HIDDEN} -> silu*mul -> down IQ4_XS {HIDDEN}x{FFN} ==="
    );
    let (gate, up, down) = per_expert_fixtures(1);
    let x = activation(3, HIDDEN);
    println!(
        "resident weights: gate {:.3} MiB, up {:.3} MiB, down {:.3} MiB (uploaded once, outside timing)",
        gate.len() as f64 / (1 << 20) as f64,
        up.len() as f64 / (1 << 20) as f64,
        down.len() as f64 / (1 << 20) as f64
    );

    let cpu = match CpuExpert::new(&gate, &up, &down, 1) {
        Ok(c) => c,
        Err(e) => {
            println!("cpu setup failed: {e}");
            return;
        }
    };
    let mut c_up = vec![0.0f32; FFN];
    let mut c_act = vec![0.0f32; FFN];
    let mut c_out = vec![0.0f32; HIDDEN];
    cpu.forward_into(0, &x, &mut c_up, &mut c_act, &mut c_out);
    let t_cpu = time_best(reps, || {
        cpu.forward_into(0, &x, &mut c_up, &mut c_act, &mut c_out);
        Ok(())
    })
    .unwrap_or(f64::NAN);

    let mut gpu = match ExpertGpu::new(&gate, &up, &down, 1) {
        Ok(g) => g,
        Err(e) => {
            println!("gpu setup failed: {e}");
            println!("cpu e2e: {:.1}us", t_cpu * 1e6);
            return;
        }
    };
    if let Err(e) = gpu.run(&x) {
        println!("gpu warmup failed: {e}");
        return;
    }
    let t_gu = time_best(reps, || gpu.launch_gu().and_then(|()| gpu.sync()));
    let t_dn = time_best(reps, || gpu.launch_down().and_then(|()| gpu.sync()));
    let t_x = time_best(reps, || gpu.upload_x(&x));
    let t_out = time_best(reps, || gpu.read_out().map(|_| ()));
    let t_full = time_best(reps, || gpu.run(&x));
    let (t_gu, t_dn, t_x, t_out, t_full) = match (t_gu, t_dn, t_x, t_out, t_full) {
        (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
        _ => {
            println!("gpu timing failed");
            return;
        }
    };

    let got_act = gpu.read_act().unwrap_or_default();
    let got_out = gpu.read_out().unwrap_or_default();
    let act_err = max_abs_diff(&got_act, &c_act);
    let out_err = max_abs_diff(&got_out, &c_out);
    let act_norm = c_act.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let out_norm = c_out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let out_rel = got_out
        .iter()
        .zip(c_out.iter())
        .map(|(g, c)| (g - c).abs() / c.abs().max(1e-6))
        .fold(0.0f32, f32::max);

    println!(
        "gpu: htod_x {:.2}us | gu_fused (1 launch) {:.2}us | down (1 launch) {:.2}us | dtoh_out {:.2}us | launch+copy total {:.2}us | e2e {:.2}us",
        t_x * 1e6,
        t_gu * 1e6,
        t_dn * 1e6,
        t_out * 1e6,
        (t_x + t_gu + t_dn + t_out) * 1e6,
        t_full * 1e6
    );
    println!("cpu rayon e2e (gate+up+silu+down): {:.1}us", t_cpu * 1e6);
    println!(
        "correctness vs cpu: act max_abs {act_err:.3e} (max|act| {act_norm:.3e}) | out max_abs {out_err:.3e} (max|out| {out_norm:.3e}, max_rel {out_rel:.3e})"
    );
    println!(
        "per-expert e2e: gpu {:.2}us vs cpu {:.1}us -> {:.2}x",
        t_full * 1e6,
        t_cpu * 1e6,
        t_cpu / t_full
    );
    println!(
        "equiv ns/row (gate+up only): gpu {:.1} vs wgpu baseline 128.8/143.0",
        t_gu * 1e9 / FFN as f64
    );
}

fn batch_e2e(experts: usize, reps: usize) {
    println!("\n=== batched top-{experts} experts: grid over (rows, experts) ===");
    let (gate, up, down) = per_expert_fixtures(experts);
    let x = activation(3, HIDDEN);
    println!(
        "resident weights: gate+up+down {:.2} MiB across {experts} experts",
        (gate.len() + up.len() + down.len()) as f64 / (1 << 20) as f64
    );

    let cpu = match CpuExpert::new(&gate, &up, &down, experts) {
        Ok(c) => c,
        Err(e) => {
            println!("cpu setup failed: {e}");
            return;
        }
    };
    let mut c_up = vec![0.0f32; FFN];
    let mut c_act = vec![0.0f32; FFN];
    let mut c_out = vec![0.0f32; experts * HIDDEN];
    let mut c_ref = vec![0.0f32; experts * HIDDEN];
    let mut c_ref_act = vec![0.0f32; experts * FFN];
    for e in 0..experts {
        cpu.forward_into(
            e,
            &x,
            &mut c_up,
            &mut c_act,
            &mut c_out[e * HIDDEN..(e + 1) * HIDDEN],
        );
        c_ref[e * HIDDEN..(e + 1) * HIDDEN].copy_from_slice(&c_out[e * HIDDEN..(e + 1) * HIDDEN]);
        c_ref_act[e * FFN..(e + 1) * FFN].copy_from_slice(&c_act);
    }
    let t_cpu = time_best(reps, || {
        for e in 0..experts {
            cpu.forward_into(
                e,
                &x,
                &mut c_up,
                &mut c_act,
                &mut c_out[e * HIDDEN..(e + 1) * HIDDEN],
            );
        }
        Ok(())
    })
    .unwrap_or(f64::NAN);

    let mut gpu = match ExpertGpu::new(&gate, &up, &down, experts) {
        Ok(g) => g,
        Err(e) => {
            println!("gpu setup failed: {e}");
            println!("cpu top-{experts} e2e: {:.1}us", t_cpu * 1e6);
            return;
        }
    };
    if let Err(e) = gpu.run(&x) {
        println!("gpu warmup failed: {e}");
        return;
    }
    let t_gu = time_best(reps, || gpu.launch_gu().and_then(|()| gpu.sync()));
    let t_dn = time_best(reps, || gpu.launch_down().and_then(|()| gpu.sync()));
    let t_x = time_best(reps, || gpu.upload_x(&x));
    let t_out = time_best(reps, || gpu.read_out().map(|_| ()));
    let t_full = time_best(reps, || gpu.run(&x));
    let (t_gu, t_dn, t_x, t_out, t_full) = match (t_gu, t_dn, t_x, t_out, t_full) {
        (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
        _ => {
            println!("gpu timing failed");
            return;
        }
    };

    let got_out = gpu.read_out().unwrap_or_default();
    let got_act = gpu.read_act().unwrap_or_default();
    let mut out_err = 0.0f32;
    let mut act_err = 0.0f32;
    for e in 0..experts {
        let o = &got_out[e * HIDDEN..(e + 1) * HIDDEN];
        let r = &c_ref[e * HIDDEN..(e + 1) * HIDDEN];
        out_err = out_err.max(max_abs_diff(o, r));
        let a = &got_act[e * FFN..(e + 1) * FFN];
        let ra = &c_ref_act[e * FFN..(e + 1) * FFN];
        act_err = act_err.max(max_abs_diff(a, ra));
    }

    println!(
        "gpu: htod_x {:.2}us | gu_fused {experts} experts/1 launch {:.2}us | down {experts} experts/1 launch {:.2}us | dtoh_out {:.2}us | e2e {:.2}us",
        t_x * 1e6,
        t_gu * 1e6,
        t_dn * 1e6,
        t_out * 1e6,
        t_full * 1e6
    );
    println!(
        "cpu rayon top-{experts} sequential: {:.1}us ({:.1}us/expert)",
        t_cpu * 1e6,
        t_cpu * 1e6 / experts as f64
    );
    println!("correctness vs cpu: act max_abs {act_err:.3e} | out max_abs {out_err:.3e}");
    println!(
        "top-{experts}-per-token: gpu {:.2}us vs cpu {:.1}us -> {:.2}x ({:.2}us/expert gpu amortized)",
        t_full * 1e6,
        t_cpu * 1e6,
        t_cpu / t_full,
        t_full * 1e6 / experts as f64
    );
}
