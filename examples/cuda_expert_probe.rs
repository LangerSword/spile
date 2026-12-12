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
use spile::quant::{dot_row, GgmlType};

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
    let types: Vec<GgmlType> = match which.as_str() {
        "iq3" => vec![GgmlType::IQ3_XXS],
        "iq4" => vec![GgmlType::IQ4_XS],
        _ => vec![GgmlType::IQ3_XXS, GgmlType::IQ4_XS],
    };
    let host = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "?".into());
    println!("host {host} | rows {rows} | reps {reps} | threads/row {THREADS}");
    for ty in types {
        probe(ty, rows, reps);
    }
}
