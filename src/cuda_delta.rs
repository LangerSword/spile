//! CUDA DeltaNet: recurrent blocks resident on the device (conv history and
//! delta-rule state never leave VRAM between tokens). Filled in by the CUDA
//! wave; mirrors `gpu::Delta`'s contract and CPU fallback semantics.
//!
//! Per token only the activation, the beta/alpha factors and the output row
//! cross the bus: the two projections, the causal conv, the delta update and
//! the gated norm are all kernels over device-resident buffers, compiled from
//! `cuda_delta.cu` by NVRTC at construction, so no `nvcc` is needed at build
//! time. Any error degrades to `None` (the CPU kernel) instead of failing
//! generation, and state stays on the device for the life of the sequence.

use crate::quant::GgmlType;
use crate::qwen4::{LinearAttn, Qwen4Config};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
use std::sync::Arc;

/// The kernel source, embedded so the binary is self-contained.
const SOURCE: &str = include_str!("cuda_delta.cu");

/// Threads per block for the projection: one warp-reduction tree over 256
/// strided lanes, same as `cuda.rs`.
const BLOCK: u32 = 256;
/// The projection grid is capped; the kernel strides over rows.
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

/// A resident DeltaNet block: weights, conv history, delta state and the
/// scratch the chain needs, all in device memory for the life of the sequence.
pub struct CudaDelta {
    stream: Arc<CudaStream>,
    matvec: CudaFunction,
    conv: CudaFunction,
    update: CudaFunction,
    gate: CudaFunction,
    /// Packed `qkv_gate` (rows x hidden) and `ssm_out` (hidden x value_dim).
    qkv_w: CudaSlice<u8>,
    out_w: CudaSlice<u8>,
    /// The activation, then the full `[q | k | v | gate]` projection.
    x: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    /// Conv taps (`conv_dim * conv_k`) followed by `norm` (`head_dim`).
    params: CudaSlice<f32>,
    /// `conv_dim * (conv_k - 1)` floats, oldest input first.
    history: CudaSlice<f32>,
    /// `[q | k | v]` after the conv, SiLU and normalization.
    qkv: CudaSlice<f32>,
    /// `n_v_heads * head_dim * head_dim`, `S[k][v]` transposed per head.
    state: CudaSlice<f32>,
    /// The delta rule's readout, then the gated-norm output, replaced in place.
    value: CudaSlice<f32>,
    /// `[beta | decay]` per value head, computed on the CPU each token.
    factors: CudaSlice<f32>,
    y: CudaSlice<f32>,
    hidden: usize,
    d: usize,
    k: usize,
    v: usize,
    t: usize,
    conv_dim: usize,
    qkv_rows: usize,
    out_rows: usize,
    qkv_row_bytes: i64,
    out_row_bytes: i64,
    qkv_kind: i32,
    out_kind: i32,
    eps: f32,
    failed: bool,
}

impl std::fmt::Debug for CudaDelta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaDelta")
            .field("hidden", &self.hidden)
            .field("head_dim", &self.d)
            .field("key_heads", &self.k)
            .field("value_heads", &self.v)
            .field("conv_k", &self.t)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

/// Printed once per process: device identity and how long NVRTC took.
static ANNOUNCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// One PTX image per architecture: a 30-layer model builds 30 of these and
/// NVRTC is the expensive half, so the second layer reuses the first's image.
type PtxCache = std::sync::Mutex<Option<((i32, i32), Vec<u8>)>>;
static PTX: PtxCache = std::sync::Mutex::new(None);

impl CudaDelta {
    /// The bytes the layer would own: both packed projections plus every
    /// device activation and state buffer. `None` on a shape the kernels or
    /// the model cannot express.
    pub fn bytes(c: &Qwen4Config, w: &LinearAttn) -> Option<usize> {
        let d = c.ssm_state;
        let k = c.ssm_groups;
        let v = c.ssm_dt_rank;
        let t = c.ssm_conv;
        // The same power-of-two workgroup and reduction limits as `gpu::Delta`,
        // bounded by the 256-float shared window `spile_reduce` uses.
        if !d.is_power_of_two()
            || d > 256
            || !(2..=32).contains(&t)
            || !(1..=256).contains(&k)
            || !(1..=256).contains(&v)
            || v * d > 65535
            || c.ssm_inner != v * d
            || c.hidden > 65535
            || !c.eps.is_finite()
            || c.eps <= 0.
        {
            return None;
        }
        let channels = (2 * k + v) * d;
        if (w.qkv_gate.rows(), w.qkv_gate.cols()) != (channels + v * d, c.hidden)
            || (w.out.rows(), w.out.cols()) != (c.hidden, v * d)
            || (w.conv1d.rows(), w.conv1d.cols()) != (channels, t)
            || w.norm.len() != d
            || w.a.len() != v
            || w.dt_bias.len() != v
            || (w.beta_alpha.rows(), w.beta_alpha.cols()) != (2 * v, c.hidden)
        {
            return None;
        }
        // x + proj + params + history + qkv + state + value + factors + y
        let floats = 2 * c.hidden
            + (channels + v * d)
            + (channels * t + d)
            + channels * (t - 1)
            + channels
            + v * d * d
            + v * d
            + 2 * v;
        (4 * floats)
            .checked_add(w.qkv_gate.data().len().next_multiple_of(4))?
            .checked_add(w.out.data().len().next_multiple_of(4))
    }

    pub fn new(c: &Qwen4Config, w: &LinearAttn, budget: usize) -> Result<Self, String> {
        let need = Self::bytes(c, w).ok_or("unsupported DeltaNet shape")?;
        if need > budget {
            return Err("DeltaNet exceeds CUDA budget".into());
        }
        let d = c.ssm_state;
        let k = c.ssm_groups;
        let v = c.ssm_dt_rank;
        let t = c.ssm_conv;
        let channels = (2 * k + v) * d;
        let qkv_rows = w.qkv_gate.rows();
        let out_rows = w.out.rows();
        let qkv_kind = kind_of(w.qkv_gate.ty())?;
        let out_kind = kind_of(w.out.ty())?;

        let ctx = CudaContext::new(0).map_err(|e| format!("CUDA context: {e}"))?;
        let stream = ctx.default_stream();
        let (maj, min) = capability(&ctx);
        let (ptx, compiled) = ptx_image(maj, min)?;
        let module = ctx
            .load_module(Ptx::from_binary(ptx))
            .map_err(|e| format!("CUDA load: {e}"))?;
        let func = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| format!("CUDA symbol {name}: {e}"))
        };
        let matvec = func("spile_delta_matvec")?;
        let conv = func("spile_delta_conv")?;
        let update = func("spile_delta_update")?;
        let gate = func("spile_delta_gate")?;

        let upload = |bytes: &[u8]| {
            stream
                .clone_htod(bytes)
                .map_err(|e| format!("CUDA weights: {e}"))
        };
        let zeros = |n: usize| {
            stream
                .alloc_zeros::<f32>(n)
                .map_err(|e| format!("CUDA buffer: {e}"))
        };
        let qkv_w = upload(w.qkv_gate.data())?;
        let out_w = upload(w.out.data())?;
        // The conv taps and the norm are small and read once per channel, so
        // they are decoded on the CPU exactly as `gpu::Delta` packs them.
        let mut taps = vec![0.; channels * t];
        for (r, row) in taps.chunks_exact_mut(t).enumerate() {
            w.conv1d.row(r, row);
        }
        taps.extend_from_slice(&w.norm);
        let params = stream
            .clone_htod(&taps)
            .map_err(|e| format!("CUDA params: {e}"))?;
        let x = zeros(c.hidden)?;
        let proj = zeros(channels + v * d)?;
        let history = zeros(channels * (t - 1))?;
        let qkv = zeros(channels)?;
        let state = zeros(v * d * d)?;
        let value = zeros(v * d)?;
        let factors = zeros(2 * v)?;
        let y = zeros(c.hidden)?;

        if !ANNOUNCED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let name = ctx.name().unwrap_or_else(|_| "unknown CUDA device".into());
            match compiled {
                Some(ms) => eprintln!(
                    "CUDA DeltaNet: {name} (sm_{maj}{min}), NVRTC {ms:.0} ms, hidden {}, head_dim {d}",
                    c.hidden
                ),
                None => eprintln!(
                    "CUDA DeltaNet: {name} (sm_{maj}{min}), PTX cached, hidden {}, head_dim {d}",
                    c.hidden
                ),
            }
        }

        Ok(Self {
            stream,
            matvec,
            conv,
            update,
            gate,
            qkv_w,
            out_w,
            x,
            proj,
            params,
            history,
            qkv,
            state,
            value,
            factors,
            y,
            hidden: c.hidden,
            d,
            k,
            v,
            t,
            conv_dim: channels,
            qkv_rows,
            out_rows,
            qkv_row_bytes: (w.qkv_gate.data().len() / qkv_rows) as i64,
            out_row_bytes: (w.out.data().len() / out_rows) as i64,
            qkv_kind,
            out_kind,
            eps: c.eps,
            failed: false,
        })
    }

    /// One token through the block. `None` on any CUDA error or a non-finite
    /// row, which is the caller's signal to fall back to the CPU kernel.
    pub fn run(&mut self, w: &LinearAttn, x: &[f32]) -> Option<Vec<f32>> {
        if self.failed || x.len() != self.hidden {
            return None;
        }
        // A driver-level panic must not take the generation loop down with it.
        let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.attempt(w, x)));
        match attempt {
            Ok(Ok(y)) => Some(y),
            Ok(Err(e)) => {
                eprintln!("CUDA DeltaNet failed: {e}");
                self.failed = true;
                None
            }
            Err(_) => {
                eprintln!("CUDA DeltaNet panicked");
                self.failed = true;
                None
            }
        }
    }

    fn attempt(&mut self, w: &LinearAttn, x: &[f32]) -> Result<Vec<f32>, String> {
        let (d, k, v, t) = (self.d, self.k, self.v, self.t);
        let eps = self.eps;
        let stream = self.stream.clone();
        stream
            .memcpy_htod(x, &mut self.x)
            .map_err(|e| format!("CUDA upload: {e}"))?;

        // The beta/alpha factors are a hidden-wide matvec: computed here, on
        // the CPU, exactly as `gpu::Delta` does, and shipped as 2*V floats.
        let mut ba = vec![0.; 2 * v];
        w.beta_alpha.matvec(x, &mut ba);
        for h in 0..v {
            ba[h] = 1. / (1. + (-ba[h]).exp());
            let z = ba[v + h] + w.dt_bias[h];
            ba[v + h] = (w.a[h] * if z > 20. { z } else { z.exp().ln_1p() }).exp();
        }
        stream
            .memcpy_htod(&ba, &mut self.factors)
            .map_err(|e| format!("CUDA upload: {e}"))?;

        // 1. proj = qkv_gate @ x, byte-addressed like `cuda.rs`.
        {
            let cfg = LaunchConfig {
                grid_dim: (self.qkv_rows.min(MAX_GRID as usize) as u32, 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            let (cols, rows) = (self.hidden as i32, self.qkv_rows as i32);
            let (row_bytes, kind) = (self.qkv_row_bytes, self.qkv_kind);
            let mut launch = stream.launch_builder(&self.matvec);
            launch
                .arg(&self.qkv_w)
                .arg(&self.x)
                .arg(&mut self.proj)
                .arg(&cols)
                .arg(&row_bytes)
                .arg(&kind)
                .arg(&rows);
            // SAFETY: grid, block and every argument match the kernel signature
            // and the buffers were sized from the same shapes.
            unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        }
        // 2. conv + SiLU + L2 norm of q/k, shifting the history in place.
        {
            let cfg = LaunchConfig {
                grid_dim: ((2 * k + v) as u32, 1, 1),
                block_dim: (d as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let (dd, kk, tt, cc) = (d as i32, k as i32, t as i32, self.conv_dim as i32);
            let mut launch = stream.launch_builder(&self.conv);
            launch
                .arg(&self.proj)
                .arg(&self.params)
                .arg(&mut self.history)
                .arg(&mut self.qkv)
                .arg(&dd)
                .arg(&kk)
                .arg(&tt)
                .arg(&cc)
                .arg(&eps);
            unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        }
        // 3. The delta rule over the resident state.
        {
            let cfg = LaunchConfig {
                grid_dim: ((v * d) as u32, 1, 1),
                block_dim: (d as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let (dd, kk, vv) = (d as i32, k as i32, v as i32);
            let mut launch = stream.launch_builder(&self.update);
            launch
                .arg(&self.qkv)
                .arg(&mut self.state)
                .arg(&self.factors)
                .arg(&mut self.value)
                .arg(&dd)
                .arg(&kk)
                .arg(&vv);
            unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        }
        // 4. Gated RMS norm per value head, in place.
        {
            let cfg = LaunchConfig {
                grid_dim: (v as u32, 1, 1),
                block_dim: (d as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let (dd, cc, tt) = (d as i32, self.conv_dim as i32, t as i32);
            let mut launch = stream.launch_builder(&self.gate);
            launch
                .arg(&mut self.value)
                .arg(&self.proj)
                .arg(&self.params)
                .arg(&dd)
                .arg(&cc)
                .arg(&tt)
                .arg(&eps);
            unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        }
        // 5. y = ssm_out @ value.
        {
            let cfg = LaunchConfig {
                grid_dim: (self.out_rows.min(MAX_GRID as usize) as u32, 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            let (cols, rows) = ((v * d) as i32, self.out_rows as i32);
            let (row_bytes, kind) = (self.out_row_bytes, self.out_kind);
            let mut launch = stream.launch_builder(&self.matvec);
            launch
                .arg(&self.out_w)
                .arg(&self.value)
                .arg(&mut self.y)
                .arg(&cols)
                .arg(&row_bytes)
                .arg(&kind)
                .arg(&rows);
            unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        }

        let mut y = vec![0.; self.hidden];
        stream
            .memcpy_dtoh(&self.y, &mut y)
            .map_err(|e| format!("CUDA readback: {e}"))?;
        if y.iter().all(|v| v.is_finite()) {
            Ok(y)
        } else {
            Err("non-finite output".into())
        }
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
/// NVRTC will not take the suffix, and to NVRTC's own default as a last resort.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::deltanet::{forward, DeltaState};
    use crate::tensor::Qt;

    fn qt(rows: usize, cols: usize, data: &[f32]) -> Qt {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        Qt::from_parts(GgmlType::F32, rows, cols, bytes).unwrap()
    }

    /// `rows` x `cols` with the identity tiled down the rows: output r reads
    /// input r % cols.
    fn stacked_identity(rows: usize, cols: usize) -> Vec<f32> {
        let mut v = vec![0.0; rows * cols];
        for r in 0..rows {
            v[r * cols + r % cols] = 1.0;
        }
        v
    }

    /// The `deltanet.rs` fixture config: 2 key heads, 4 value heads, head
    /// width 2, hidden 2, conv kernel 4.
    fn cfg() -> Qwen4Config {
        Qwen4Config {
            n_layers: 2,
            hidden: 2,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 2,
            value_dim: 2,
            rope_dim: 2,
            rope_sections: vec![1, 1, 0, 0],
            theta: 10_000.0,
            eps: 1e-6,
            n_experts: 1,
            n_experts_used: 1,
            ffn_expert: 2,
            ffn_shared: 2,
            n_nextn: 0,
            ssm_conv: 4,
            ssm_state: 2,
            ssm_groups: 2,
            ssm_dt_rank: 4,
            ssm_inner: 8,
            recurrent: vec![true, true],
            full_attn_interval: 4,
            hc_count: 1,
            hc_lowrank: 2,
            indexer_heads: 1,
            indexer_key_dim: 2,
            indexer_top_k: 2,
            compress_ratios: vec![1, 1],
            ple_layers: vec![],
            ple_ngram: 1,
            ple_heads_per_ngram: 1,
            ple_conv: 1,
            ple_eos: 0,
            ple_embd: 2,
            ctx: 16,
            vocab: 4,
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            ple_layer_multipliers: Vec::new(),
        }
    }

    /// Plain f32 weights for `cfg()`: every projection is the identity (tiled),
    /// the conv only passes the current input, and the output sums each head.
    fn weights(cfg: &Qwen4Config) -> LinearAttn {
        let d = cfg.ssm_state;
        let v = cfg.ssm_dt_rank;
        let t = cfg.ssm_conv;
        let key_dim = cfg.ssm_groups * d;
        let value_dim = v * d;
        let conv_dim = 2 * key_dim + value_dim;
        let mut conv = vec![0.0; conv_dim * t];
        for c in 0..conv_dim {
            conv[c * t + t - 1] = 1.0;
        }
        let mut out = vec![0.0; cfg.hidden * value_dim];
        for h in 0..v {
            for j in 0..d {
                out[(j % cfg.hidden) * value_dim + h * d + j] = 1.0;
            }
        }
        LinearAttn {
            qkv_gate: qt(
                2 * key_dim + 2 * value_dim,
                cfg.hidden,
                &stacked_identity(2 * key_dim + 2 * value_dim, cfg.hidden),
            ),
            conv1d: qt(conv_dim, t, &conv),
            a: vec![-0.5, -0.25, -1.0, -2.0],
            beta_alpha: qt(2 * v, cfg.hidden, &stacked_identity(2 * v, cfg.hidden)),
            dt_bias: vec![0.5, -0.5, 1.0, -1.0],
            norm: vec![1.0, 0.5],
            out: qt(cfg.hidden, value_dim, &out),
        }
    }

    /// 32 tokens of the `deltanet.rs` sequence, CPU forward against the CUDA
    /// chain, at head width 2 and 128. Same tolerance as the Vulkan test.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_sequence_matches_cpu() {
        for width in [2, 128] {
            let mut c = cfg();
            c.ssm_state = width;
            c.ssm_inner = 4 * width;
            let mut w = weights(&c);
            w.norm = vec![0.7; width];
            let rows = w.conv1d.rows();
            w.conv1d = qt(rows, 4, &[0.1, -0.2, 0.3, 1.0].repeat(rows));
            let mut gpu = CudaDelta::new(&c, &w, 512 << 20).unwrap();
            let mut cpu = DeltaState::new(&c, 0);
            let mut worst = 0.0f32;
            for i in 0..32 {
                let x = [(i as f32 * 0.7).sin(), 0.6];
                let a = forward(&c, &w, &x, &mut cpu);
                let b = gpu.run(&w, &x).unwrap();
                assert_eq!(a.len(), b.len());
                for (l, r) in a.iter().zip(b) {
                    let rel = (l - r).abs() / (1. + l.abs());
                    worst = worst.max(rel);
                    assert!(
                        (l - r).abs() < 0.001 * (1. + l.abs()),
                        "{width} {i} {l} {r}"
                    );
                }
            }
            println!("CUDA DeltaNet width {width}: 32 tokens, max relative error {worst:.3e}");
        }
    }

    /// Parent probe with real checkpoint weights: blk1 from SPILE_PROBE_MODEL,
    /// input from a stage-dump file at SPILE_PROBE_X. Compares the internal
    /// projection and conv outputs against CPU intermediates.
    #[test]
    #[ignore = "requires CUDA hardware and a real checkpoint via env"]
    fn probe_real_weights() {
        let (Ok(model_path), Ok(dump_path)) = (
            std::env::var("SPILE_PROBE_MODEL"),
            std::env::var("SPILE_PROBE_X"),
        ) else {
            return;
        };
        let text = std::fs::read_to_string(&dump_path).unwrap();
        let mut x: Vec<f32> = Vec::new();
        let mut live = false;
        for line in text.lines() {
            let t = line.trim();
            if t.starts_with("# blk1.attn_mix") {
                live = true;
            } else if live && t.starts_with('#') {
                break;
            } else if live {
                if let Ok(v) = t.parse::<f32>() {
                    x.push(v);
                }
            }
        }
        assert_eq!(x.len(), 2048, "blk1 attn_mix width");
        let file = crate::gguf::GgufFile::open(std::path::Path::new(&model_path)).unwrap();
        let g = file.parse().unwrap();
        let model = crate::qwen4::Qwen4Model::load(&g, Some(file.mapping())).unwrap();
        let w = model.layers[1].linear.as_ref().unwrap();
        let c = &model.cfg;
        let mut gpu = CudaDelta::new(c, w, 1 << 30).unwrap();
        let mut cpu = DeltaState::new(c, 1);
        let expect = forward(c, w, &x, &mut cpu);
        let got = gpu.run(w, &x).unwrap();
        let mut proj_ref = vec![0f32; 12288];
        w.qkv_gate.matvec(&x, &mut proj_ref);
        let mut proj = vec![0f32; 12288];
        gpu.stream.memcpy_dtoh(&gpu.proj, &mut proj).unwrap();
        let (mut pmd, mut pi) = (0f32, 0usize);
        for (i, (a, b)) in proj.iter().zip(&proj_ref).enumerate() {
            if (a - b).abs() > pmd {
                pmd = (a - b).abs();
                pi = i;
            }
        }
        // CPU conv stage from proj_ref (zero history at token 0).
        let (head_dim, conv_k, conv_dim, key_dim) = (
            c.ssm_state,
            c.ssm_conv,
            2 * c.ssm_groups * c.ssm_state + c.ssm_inner,
            c.ssm_groups * c.ssm_state,
        );
        let mut taps = vec![0f32; conv_k];
        let mut qkv_ref = vec![0f32; conv_dim];
        for ch in 0..conv_dim {
            w.conv1d.row(ch, &mut taps);
            let a: f32 = taps[conv_k - 1] * proj_ref[ch];
            qkv_ref[ch] = a / (1. + (-a).exp());
        }
        for h in 0..2 * c.ssm_groups {
            let s: f32 = qkv_ref[h * head_dim..(h + 1) * head_dim]
                .iter()
                .map(|v| v * v)
                .sum();
            let inv = (s + c.eps).sqrt().recip();
            for v in &mut qkv_ref[h * head_dim..(h + 1) * head_dim] {
                *v *= inv;
            }
        }
        for v in &mut qkv_ref[..key_dim] {
            *v *= (head_dim as f32).sqrt().recip();
        }
        let mut qkv = vec![0f32; conv_dim];
        gpu.stream.memcpy_dtoh(&gpu.qkv, &mut qkv).unwrap();
        let qmd = qkv
            .iter()
            .zip(&qkv_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let fmd = got
            .iter()
            .zip(&expect)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!(
            "real blk1: proj maxabs={pmd:.6e} at {pi} (gpu {:.6} cpu {:.6}) qkv maxabs={qmd:.6e} final maxabs={fmd:.6e}",
            proj[pi], proj_ref[pi]
        );
        let bad: Vec<usize> = proj
            .iter()
            .zip(&proj_ref)
            .enumerate()
            .filter(|(_, (a, b))| (*a - *b).abs() > 0.01)
            .map(|(i, _)| i)
            .collect();
        println!(
            "bad rows: {} first: {:?}",
            bad.len(),
            &bad[..bad.len().min(12)]
        );
        for &i in bad.iter().take(4) {
            println!("row {i}: gpu {:.6} cpu {:.6}", proj[i], proj_ref[i]);
        }
        assert!(pmd < 0.01, "proj diverges at {pi}");
        assert!(qmd < 0.01, "conv output diverges");
        assert!(fmd < 0.05, "final diverges");
    }

    /// Parent probe: a Q8_0 instance followed by a Q6_K instance (the blk0/
    /// blk1 type pairing on the real checkpoint), checking the internal
    /// projection buffer, not just the final output.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn probe_two_instances_q6k() {
        fn lcg(seed: &mut u32) -> u32 {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *seed >> 24
        }
        fn packed(ty: GgmlType, rows: usize, cols: usize, seed: u32) -> Qt {
            let (_, bb) = ty.block();
            let mut bytes = vec![0u8; ty.n_bytes_for(cols).unwrap() * rows];
            let mut s = seed;
            for b in bytes.iter_mut() {
                *b = lcg(&mut s) as u8;
            }
            for blk in bytes.chunks_exact_mut(bb) {
                match ty {
                    GgmlType::Q8_0 => blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes()),
                    GgmlType::Q6_K => {
                        blk[208..210].copy_from_slice(&0x2400u16.to_le_bytes());
                        for v in &mut blk[192..208] {
                            *v %= 9;
                        }
                    }
                    _ => {}
                }
            }
            Qt::from_parts(ty, rows, cols, bytes).unwrap()
        }
        let mut c = cfg();
        c.hidden = 2048;
        c.ssm_state = 128;
        c.ssm_groups = 16;
        c.ssm_dt_rank = 32;
        c.ssm_inner = 4096;
        let d = 128usize;
        let chans = (2 * 16 + 32) * d;
        let mk = |qkv_ty: GgmlType, seed: u32| LinearAttn {
            qkv_gate: packed(qkv_ty, chans + 4096, 2048, seed),
            conv1d: qt(chans, 4, &[0.1, -0.2, 0.3, 1.0].repeat(chans)),
            a: (0..32).map(|i| -0.1 - i as f32 * 0.01).collect(),
            beta_alpha: qt(
                64,
                2048,
                &(0..64 * 2048)
                    .map(|i| ((i % 13) as f32 - 6.) * 0.01)
                    .collect::<Vec<_>>(),
            ),
            dt_bias: vec![0.1; 32],
            norm: vec![0.7; d],
            out: packed(GgmlType::Q8_0, 2048, 4096, seed + 7),
        };
        let x: Vec<f32> = (0..2048).map(|i| ((i % 17) as f32 - 8.) * 0.01).collect();
        for (label, ty, seed) in [
            ("q8-first", GgmlType::Q8_0, 11u32),
            ("q6k-second", GgmlType::Q6_K, 23),
        ] {
            let w = mk(ty, seed);
            let mut gpu = CudaDelta::new(&c, &w, 1 << 30).unwrap();
            let mut cpu = DeltaState::new(&c, 0);
            let expect = forward(&c, &w, &x, &mut cpu);
            let got = gpu.run(&w, &x).unwrap();
            let mut proj_ref = vec![0f32; chans + 4096];
            w.qkv_gate.matvec(&x, &mut proj_ref);
            let mut proj = vec![0f32; chans + 4096];
            gpu.stream.memcpy_dtoh(&gpu.proj, &mut proj).unwrap();
            let pmd = proj
                .iter()
                .zip(&proj_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let ps = proj_ref.iter().map(|v| v.abs()).fold(0f32, f32::max);
            let fmd = got
                .iter()
                .zip(&expect)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let fs = expect.iter().map(|v| v.abs()).fold(0f32, f32::max);
            println!("{label}: proj maxabs={pmd:.6e} (scale {ps:.3e}) final maxabs={fmd:.6e} (scale {fs:.3e})");
            assert!(pmd < 0.01 * (1. + ps), "{label} proj diverges");
            assert!(fmd < 0.01 * (1. + fs), "{label} final diverges");
        }
    }

    /// Refusals: an unsupported shape, an over-budget layer and a wrong-width
    /// activation are all cheap, non-panicking answers.
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn contract() {
        let c = cfg();
        let w = weights(&c);
        assert!(CudaDelta::bytes(&c, &w).is_some());
        // Over-budget construction is an error, not a partial upload. The
        // layer needs ~1016 bytes at these shapes, so 512 cannot fit it.
        assert!(CudaDelta::new(&c, &w, 512).is_err());
        // A non-power-of-two head width has no reduction tree.
        let mut bad = cfg();
        bad.ssm_state = 3;
        bad.ssm_inner = 12;
        assert!(CudaDelta::bytes(&bad, &w).is_none());
        let mut gpu = CudaDelta::new(&c, &w, 64 << 20).unwrap();
        // The wrong activation width is refused rather than read out of bounds.
        assert!(gpu.run(&w, &[1.0]).is_none());
        assert!(gpu.run(&w, &[0.5, -0.5]).is_some());
    }
}
