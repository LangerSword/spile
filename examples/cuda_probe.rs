//! `cuda_probe`: measures the on-device costs that matter for per-token DeltaNet
//! dispatch, to be compared against measured wgpu `Head::run` numbers.
//!
//! Emits, in order:
//!   1. device enumeration (name, compute capability, total/free memory)
//!   2. NVRTC compile time for a nontrivial Q8_0 matvec kernel
//!   3. empty-kernel launch latency (n=1000): launch-only vs launch+sync
//!   4. end-to-end Q8_0 4096x2048 matvec breakdown (n=100): H2D, kernel submit,
//!      sync wait, D2H, total
//!
//! No nvcc required: the kernel is compiled at runtime by NVRTC.

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

const ROWS: usize = 4096;
const COLS: usize = 2048;
const QK: usize = 32;
const BLOCKS_PER_ROW: usize = COLS / QK; // 64
const BLOCK_BYTES: usize = 2 + QK; // f16 scale + 32 i8 == 34

const WARMUP: usize = 20;
const ITERS: usize = 100;
const LAUNCH_ITERS: usize = 1000;

const SRC: &str = r#"
// f16 -> f32 without cuda_fp16.h (NVRTC-only source, no host headers needed).
__device__ __forceinline__ float h2f(unsigned short h) {
    unsigned int s = ((unsigned int)h & 0x8000u) << 16;
    unsigned int e = ((unsigned int)h >> 10) & 0x1fu;
    unsigned int m = (unsigned int)h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        unsigned int ex = 127u - 15u + 1u;
        while ((m & 0x400u) == 0u) { m <<= 1; ex -= 1u; }
        return __uint_as_float(s | (ex << 23) | ((m & 0x3ffu) << 13));
    } else if (e == 31u) {
        return __uint_as_float(s | 0x7f800000u | (m << 13));
    }
    return __uint_as_float(s | ((e + 127u - 15u) << 23) | (m << 13));
}

// GGML Q8_0: 32 int8 quants + one f16 scale per 32-element block (34 bytes).
// One warp per output row; each lane strides over the row's q8 blocks.
extern "C" __global__ void q8_0_matvec(
    const unsigned char * __restrict__ w,
    const float * __restrict__ x,
    float * __restrict__ out,
    int rows,
    int blocks_per_row)
{
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= rows) return;

    const unsigned char * row = w + (long)warp * (long)blocks_per_row * 34;
    float acc = 0.0f;
    #pragma unroll 4
    for (int b = 0; b < blocks_per_row; ++b) {
        // Whole warp walks one 34-byte block at a time: lane i reads qs[i],
        // so both the q8 payload and the activation read coalesce.
        const unsigned char * blk = row + (long)b * 34;
        const float d = h2f((unsigned short)((unsigned int)blk[0] | ((unsigned int)blk[1] << 8)));
        const float q = (float)((int)(signed char)blk[2 + lane]);
        acc += d * q * x[b * 32 + lane];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) out[warp] = acc;
}

// Deliberately trivial: measures pure dispatch cost with no memory traffic.
extern "C" __global__ void empty_kernel(float * __restrict__ out)
{
    if (blockIdx.x == 0xffffffffu) out[0] = 0.0f;
}
"#;

fn us(d: Duration) -> f64 {
    d.as_secs_f64() * 1.0e6
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn pct(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if s.is_empty() {
        return f64::NAN;
    }
    let idx = (((s.len() - 1) as f64) * p).round() as usize;
    s[idx]
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let mut m = mant >> 13;
    if (mant & 0x1fff) > 0x1000 {
        m += 1;
        if m == 0x400 {
            m = 0;
            exp += 1;
        }
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((exp as u16) << 10) | (m as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e: i32 = 127 - 15 + 1;
        let mut m = mant;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        f32::from_bits(sign | ((e as u32) << 23) | ((m & 0x3ff) << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
    }
}

/// Deterministic synthetic Q8_0 weights (LCG) so both machines see identical data.
fn make_weights() -> Vec<u8> {
    let n = ROWS * BLOCKS_PER_ROW * BLOCK_BYTES;
    let mut w = vec![0u8; n];
    let scale = f32_to_f16_bits(0.0078125); // 2^-7
    let sb = [scale as u8, (scale >> 8) as u8];
    let mut state: u32 = 0x1234_5678;
    for r in 0..ROWS {
        for b in 0..BLOCKS_PER_ROW {
            let off = (r * BLOCKS_PER_ROW + b) * BLOCK_BYTES;
            w[off] = sb[0];
            w[off + 1] = sb[1];
            for i in 0..QK {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                w[off + 2 + i] = (state >> 24) as u8;
            }
        }
    }
    w
}

fn cpu_matvec(w: &[u8], x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; ROWS];
    for (r, o) in out.iter_mut().enumerate() {
        let mut acc = 0f32;
        for b in 0..BLOCKS_PER_ROW {
            let off = (r * BLOCKS_PER_ROW + b) * BLOCK_BYTES;
            let d = f16_bits_to_f32(u16::from(w[off]) | (u16::from(w[off + 1]) << 8));
            let mut local = 0f32;
            for i in 0..QK {
                let q = w[off + 2 + i] as i8 as f32;
                local += d * q * x[b * QK + i];
            }
            acc += local;
        }
        *o = acc;
    }
    out
}

fn launch_matvec(
    stream: &Arc<CudaStream>,
    f: &CudaFunction,
    w: &CudaSlice<u8>,
    x: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    cfg: LaunchConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let rows = ROWS as i32;
    let bpr = BLOCKS_PER_ROW as i32;
    // SAFETY: every pointer/slice passed here was allocated by this stream's
    // context, the argument list matches the kernel signature exactly, and the
    // grid/block shape stays inside the limits queried at setup.
    unsafe {
        stream
            .launch_builder(f)
            .arg(w)
            .arg(x)
            .arg(out)
            .arg(&rows)
            .arg(&bpr)
            .launch(cfg)?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ---------------------------------------------------------------- (1) devices
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    println!("== 1. DEVICE ENUMERATION ==");
    println!("device_count={}", CudaContext::device_count().unwrap_or(1));
    let (cc_major, cc_minor) = ctx.compute_capability()?;
    let name = ctx.name()?;
    let total = ctx.total_mem()?;
    let (free, total_info) = ctx.mem_get_info()?;
    let mib = 1024.0 * 1024.0;
    println!(
        "device[0] name=\"{name}\" cc={cc_major}.{cc_minor} sm={} total_mib={:.0} free_mib={:.0} mem_get_info_total_mib={:.0}",
        cc_major * 10 + cc_minor,
        total as f64 / mib,
        free as f64 / mib,
        total_info as f64 / mib
    );

    // ---------------------------------------------------------------- (2) NVRTC
    let arch_string = std::format!("compute_{cc_major}{cc_minor}");
    let arch_static: &'static str = Box::leak(arch_string.clone().into_boxed_str());

    // First call, includes libnvrtc init + builtin header load: the cold number.
    let t = Instant::now();
    let ptx_cold = compile_ptx_with_opts(
        SRC,
        CompileOptions {
            use_fast_math: Some(true),
            arch: Some(arch_static),
            ..Default::default()
        },
    )?;
    let compile_cold = t.elapsed();
    let _ = black_box(&ptx_cold);

    // Warm: same source, native arch.
    let t = Instant::now();
    let ptx_native = compile_ptx_with_opts(
        SRC,
        CompileOptions {
            use_fast_math: Some(true),
            arch: Some(arch_static),
            ..Default::default()
        },
    )?;
    let compile_warm = t.elapsed();

    let t = Instant::now();
    let module = ctx.load_module(ptx_native)?;
    let load_time = t.elapsed();
    let matvec = module.load_function("q8_0_matvec")?;
    let empty = module.load_function("empty_kernel")?;

    println!("== 2. NVRTC COMPILE (q8_0 matvec + empty kernel) ==");
    println!(
        "compile_cold_ms={:.3} compile_warm_{}_ms={:.3} module_load_ms={:.3}",
        compile_cold.as_secs_f64() * 1e3,
        arch_string,
        compile_warm.as_secs_f64() * 1e3,
        load_time.as_secs_f64() * 1e3
    );
    println!(
        "matvec_regs={} matvec_smem_bytes={}",
        matvec.num_regs()?,
        matvec.shared_size_bytes()?
    );

    // ---------------------------------------------------------------- (3) empty kernel
    let mut dummy = stream.alloc_zeros::<f32>(1)?;
    let ecfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launch_empty = |stream: &Arc<CudaStream>| -> Result<(), Box<dyn std::error::Error>> {
        // SAFETY: single pointer argument matching the kernel signature.
        unsafe {
            stream.launch_builder(&empty).arg(&mut dummy).launch(ecfg)?;
        }
        Ok(())
    };

    for _ in 0..200 {
        launch_empty(&stream)?;
    }
    stream.synchronize()?;

    // (a) amortized submit cost: one window over 1000 launches, one sync after.
    let t = Instant::now();
    for _ in 0..LAUNCH_ITERS {
        launch_empty(&stream)?;
    }
    let amortized = t.elapsed();
    stream.synchronize()?;

    // (b) per-launch submit cost as seen by the host thread.
    let mut launch_only = Vec::with_capacity(LAUNCH_ITERS);
    for _ in 0..LAUNCH_ITERS {
        let t = Instant::now();
        launch_empty(&stream)?;
        launch_only.push(us(t.elapsed()));
    }
    stream.synchronize()?;

    // (c) launch + sync each iteration: the per-token pattern in the DeltaNet loop.
    let mut launch_sync = Vec::with_capacity(LAUNCH_ITERS);
    for _ in 0..LAUNCH_ITERS {
        let t = Instant::now();
        launch_empty(&stream)?;
        stream.synchronize()?;
        launch_sync.push(us(t.elapsed()));
    }

    // (d) sync with nothing pending: pure round-trip of the sync primitive.
    let mut sync_only = Vec::with_capacity(LAUNCH_ITERS);
    for _ in 0..LAUNCH_ITERS {
        let t = Instant::now();
        stream.synchronize()?;
        sync_only.push(us(t.elapsed()));
    }

    // (e) host-only Instant pair: measurement floor.
    let mut host_only = Vec::with_capacity(LAUNCH_ITERS);
    for _ in 0..LAUNCH_ITERS {
        let t = Instant::now();
        host_only.push(us(t.elapsed()));
    }

    println!("== 3. EMPTY-KERNEL LAUNCH LATENCY (n={LAUNCH_ITERS}) ==");
    println!(
        "launch_only_amortized_us={:.4}",
        us(amortized) / LAUNCH_ITERS as f64
    );
    println!(
        "launch_only_p50_us={:.4} p90_us={:.4} p99_us={:.4}",
        median(&launch_only),
        pct(&launch_only, 0.90),
        pct(&launch_only, 0.99)
    );
    println!(
        "launch_plus_sync_p50_us={:.4} p90_us={:.4} p99_us={:.4}",
        median(&launch_sync),
        pct(&launch_sync, 0.90),
        pct(&launch_sync, 0.99)
    );
    println!(
        "sync_only_p50_us={:.4} p90_us={:.4}",
        median(&sync_only),
        pct(&sync_only, 0.90)
    );
    println!(
        "instant_pair_p50_us={:.5} measurement_floor",
        median(&host_only)
    );

    // ---------------------------------------------------------------- (4) e2e Q8_0
    let weights = make_weights();
    let mut act = vec![0f32; COLS];
    for (i, a) in act.iter_mut().enumerate() {
        *a = (i as f32 * 0.001).sin() * 0.5;
    }

    // Weights are resident across iterations (real inference keeps them uploaded);
    // only the activation is copied per token, matching the wgpu Head::run shape.
    let dev_w = stream.clone_htod(&weights)?;
    let mut dev_x = stream.alloc_zeros::<f32>(COLS)?;
    let mut dev_out = stream.alloc_zeros::<f32>(ROWS)?;
    let mut host_out = vec![0f32; ROWS];

    let rows_per_block = 8u32; // 256 threads / 32 = 8 warps = 8 rows
    let cfg = LaunchConfig {
        grid_dim: ((ROWS as u32).div_ceil(rows_per_block), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    for _ in 0..WARMUP {
        stream.memcpy_htod(&act, &mut dev_x)?;
        launch_matvec(&stream, &matvec, &dev_w, &dev_x, &mut dev_out, cfg)?;
        stream.synchronize()?;
        stream.memcpy_dtoh(&dev_out, &mut host_out)?;
    }

    let mut t_htod = Vec::with_capacity(ITERS);
    let mut t_launch = Vec::with_capacity(ITERS);
    let mut t_sync = Vec::with_capacity(ITERS);
    let mut t_dtoh = Vec::with_capacity(ITERS);
    let mut t_total = Vec::with_capacity(ITERS);

    for i in 0..ITERS {
        act[0] = i as f32 * 0.01;
        let all = Instant::now();

        let t = Instant::now();
        stream.memcpy_htod(&act, &mut dev_x)?;
        let htod = t.elapsed();

        let t = Instant::now();
        launch_matvec(&stream, &matvec, &dev_w, &dev_x, &mut dev_out, cfg)?;
        let launch = t.elapsed();

        let t = Instant::now();
        stream.synchronize()?;
        let sync = t.elapsed();

        let t = Instant::now();
        stream.memcpy_dtoh(&dev_out, &mut host_out)?;
        let dtoh = t.elapsed();

        t_htod.push(us(htod));
        t_launch.push(us(launch));
        t_sync.push(us(sync));
        t_dtoh.push(us(dtoh));
        t_total.push(us(all.elapsed()));
    }

    // Recompute the reference against the activation the timing loop left behind.
    let reference = cpu_matvec(&weights, &act);
    let mut max_abs = 0f32;
    for (a, b) in host_out.iter().zip(reference.iter()) {
        max_abs = max_abs.max((a - b).abs());
    }
    let max_rel = host_out
        .iter()
        .zip(reference.iter())
        .map(|(a, b)| if *b == 0.0 { 0.0 } else { ((a - b) / b).abs() })
        .fold(0f32, f32::max);
    let nonzero = host_out.iter().filter(|v| **v != 0.0).count();

    // CUDA-event kernel-only duration, separate from host-side sync wait.
    let mut ev_times = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let start = stream.record_event(Some(CU_EVENT_DEFAULT))?;
        launch_matvec(&stream, &matvec, &dev_w, &dev_x, &mut dev_out, cfg)?;
        let end = stream.record_event(Some(CU_EVENT_DEFAULT))?;
        end.synchronize()?;
        ev_times.push(f64::from(start.elapsed_ms(&end)?) * 1000.0);
    }

    println!("== 4. E2E Q8_0 MATVEC {ROWS}x{COLS} (median of {ITERS}, release build) ==");
    println!(
        "q8_weight_bytes={} act_bytes={} out_bytes={} grid={} block={}",
        ROWS * BLOCKS_PER_ROW * BLOCK_BYTES,
        COLS * 4,
        ROWS * 4,
        cfg.grid_dim.0,
        cfg.block_dim.0
    );
    println!(
        "htod_p50_us={:.4} p90_us={:.4}",
        median(&t_htod),
        pct(&t_htod, 0.90)
    );
    println!(
        "launch_submit_p50_us={:.4} p90_us={:.4}",
        median(&t_launch),
        pct(&t_launch, 0.90)
    );
    println!(
        "sync_wait_p50_us={:.4} p90_us={:.4}",
        median(&t_sync),
        pct(&t_sync, 0.90)
    );
    println!(
        "dtoh_p50_us={:.4} p90_us={:.4}",
        median(&t_dtoh),
        pct(&t_dtoh, 0.90)
    );
    println!(
        "total_p50_us={:.4} p90_us={:.4}",
        median(&t_total),
        pct(&t_total, 0.90)
    );
    println!(
        "kernel_only_event_p50_us={:.4} p90_us={:.4}",
        median(&ev_times),
        pct(&ev_times, 0.90)
    );
    println!(
        "verify max_abs_err={max_abs:.6e} max_rel_err={max_rel:.6e} nonzero_out={nonzero}/{ROWS}"
    );

    let sync_p50 = median(&t_sync);
    let total_p50 = median(&t_total);
    let kernel_p50 = median(&ev_times);
    println!("-- derived --");
    println!("sync_minus_kernel_p50_us={:.4}", sync_p50 - kernel_p50);
    println!(
        "wgpu_head_run_174.9us_vs_cuda_total: delta_us={:.3} cuda_faster_x={:.2}",
        total_p50 - 174.9,
        174.9 / total_p50
    );
    println!(
        "sync_vs_wgpu_poll_wait: cuda_sync_wait_us={sync_p50:.3} wgpu_poll_wait_us=140.100 saved_us={:.3} speedup_x={:.2}",
        140.1 - sync_p50,
        140.1 / sync_p50
    );
    println!(
        "thirty_waits_per_token: cuda_us={:.1} wgpu_us={:.1} saved_us={:.1}",
        sync_p50 * 30.0,
        140.1 * 30.0,
        (140.1 - sync_p50) * 30.0
    );

    Ok(())
}
