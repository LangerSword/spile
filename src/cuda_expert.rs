//! Resident single-expert SwiGLU on CUDA (feature `cuda`).
//!
//! Gate, up and down are packed formats that never leave the device after
//! construction: one activation vector in, one fused gate+up launch, `silu(g) *
//! u` computed on the device, one down launch, and a single output row back.
//! Mirrors `cuda::CudaHead`'s contract — weighted budget accounting,
//! `catch_unwind` around the driver calls, and a failure latch — so a bad
//! launch degrades to the CPU expert rather than failing generation.
//!
//! The kernels live in `cuda_expert.cu` and are compiled by NVRTC at
//! construction, with the `spile::iq_tables` lookup tables emitted into the
//! source, so no `nvcc` is needed at build time. The arithmetic is the one
//! proven in `examples/cuda_expert_probe.rs`: IQ3_XXS gate, IQ4_XS up/down,
//! 32-value sub-groups decoded per lane, and the exact 2^-24 f16 subnormal
//! path.

use crate::iq_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
use crate::quant::GgmlType;
use crate::tensor::Qt;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
use std::sync::Arc;

/// The kernel source, embedded so the binary is self-contained.
const SOURCE: &str = include_str!("cuda_expert.cu");

/// Where the generated lookup tables are spliced into [`SOURCE`].
const TABLES: &str = "// __TABLES__";

/// Threads per launch: four rows of 16 lanes for gate/up, two warps for down.
const BLOCK: u32 = 64;
/// One row is `cols / 32` sub-groups; the kernels index them as i32.
const GROUP: usize = 32;
/// A row of packed weights is a whole number of 256-value super-blocks.
const SUPER: usize = 256;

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

/// A single expert resident on CUDA: three packed projections, the activation,
/// the intermediate buffer and the output row.
pub struct CudaExpert {
    stream: Arc<CudaStream>,
    gu: CudaFunction,
    down: CudaFunction,
    gate_w: CudaSlice<u8>,
    up_w: CudaSlice<u8>,
    down_w: CudaSlice<u8>,
    x: CudaSlice<f32>,
    act: CudaSlice<f32>,
    out: CudaSlice<f32>,
    hidden: usize,
    ff: usize,
    g_kind: i32,
    u_kind: i32,
    d_kind: i32,
    failed: bool,
}

impl std::fmt::Debug for CudaExpert {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaExpert")
            .field("hidden", &self.hidden)
            .field("ff", &self.ff)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

/// Printed once per process: device identity and how long NVRTC took.
static ANNOUNCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// One PTX image per architecture: a model builds one expert per layer, and
/// NVRTC is the expensive half, so later experts reuse the first image.
type PtxCache = std::sync::Mutex<Option<((i32, i32), Vec<u8>)>>;
static PTX: PtxCache = std::sync::Mutex::new(None);

impl CudaExpert {
    /// The bytes this expert would own: the three packed projections (padded to
    /// 4) plus the activation, the intermediate row, the output row and the
    /// host readback window. `None` on a shape or type mismatch.
    pub fn bytes(gate: &Qt, up: &Qt, down: &Qt) -> Option<usize> {
        let (ff, hidden) = dims(gate, up, down)?;
        // x (hidden) + act (ff) + out (hidden) + readback (hidden) floats.
        let floats = 3 * hidden + ff;
        (floats)
            .checked_mul(4)?
            .checked_add(gate.data().len().next_multiple_of(4))?
            .checked_add(up.data().len().next_multiple_of(4))?
            .checked_add(down.data().len().next_multiple_of(4))
    }

    pub fn new(gate: &Qt, up: &Qt, down: &Qt, budget: usize) -> Result<Self, String> {
        let (ff, hidden) = dims(gate, up, down).ok_or("unsupported expert shape")?;
        let need = Self::bytes(gate, up, down).ok_or("unsupported expert shape")?;
        if need > budget {
            return Err("expert exceeds CUDA budget".into());
        }
        let g_kind = kind_of(gate.ty()).ok_or("unsupported gate type")?;
        let u_kind = kind_of(up.ty()).ok_or("unsupported up type")?;
        let d_kind = kind_of(down.ty()).ok_or("unsupported down type")?;

        let ctx = CudaContext::new(0).map_err(|e| format!("CUDA context: {e}"))?;
        let stream = ctx.default_stream();
        let (maj, min) = capability(&ctx);
        let (image, compiled) = ptx_image(maj, min)?;
        let module = ctx
            .load_module(Ptx::from_binary(image))
            .map_err(|e| format!("CUDA load: {e}"))?;
        let gu = module
            .load_function("expert_gu")
            .map_err(|e| format!("CUDA symbol expert_gu: {e}"))?;
        let down_k = module
            .load_function("expert_down")
            .map_err(|e| format!("CUDA symbol expert_down: {e}"))?;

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
        let gate_w = upload(gate.data())?;
        let up_w = upload(up.data())?;
        let down_w = upload(down.data())?;
        let x = zeros(hidden)?;
        let act = zeros(ff)?;
        let out = zeros(hidden)?;

        if !ANNOUNCED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let name = ctx.name().unwrap_or_else(|_| "unknown CUDA device".into());
            match compiled {
                Some(ms) => eprintln!(
                    "CUDA expert: {name} (sm_{maj}{min}), NVRTC {ms:.0} ms, {hidden} -> {ff} -> {hidden}, {} packed bytes",
                    gate.data().len() + up.data().len() + down.data().len()
                ),
                None => eprintln!(
                    "CUDA expert: {name} (sm_{maj}{min}), PTX cached, {hidden} -> {ff} -> {hidden}, {} packed bytes",
                    gate.data().len() + up.data().len() + down.data().len()
                ),
            }
        }

        Ok(Self {
            stream,
            gu,
            down: down_k,
            gate_w,
            up_w,
            down_w,
            x,
            act,
            out,
            hidden,
            ff,
            g_kind,
            u_kind,
            d_kind,
            failed: false,
        })
    }

    /// One expert pass: `down(silu(gate x) * (up x))`. `None` on any CUDA error
    /// or a non-finite output row, which is the caller's cue for the CPU expert.
    pub fn run(&mut self, x: &[f32]) -> Option<Vec<f32>> {
        if self.failed || x.len() != self.hidden {
            return None;
        }
        // A driver-level panic must not take the generation loop down with it.
        let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.attempt(x)));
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

    fn attempt(&mut self, x: &[f32]) -> Result<Vec<f32>, String> {
        let stream = self.stream.clone();
        stream
            .memcpy_htod(x, &mut self.x)
            .map_err(|e| format!("CUDA upload: {e}"))?;

        let ff = self.ff as i32;
        let hidden = self.hidden as i32;
        let g_groups = (self.hidden / GROUP) as i32;
        let d_groups = (self.ff / GROUP) as i32;
        let (g_kind, u_kind, d_kind) = (self.g_kind, self.u_kind, self.d_kind);

        {
            // ff rows, four rows per block: exact, because ff % 256 == 0.
            let cfg = LaunchConfig {
                grid_dim: (self.ff as u32 / 4, 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = stream.launch_builder(&self.gu);
            launch
                .arg(&self.gate_w)
                .arg(&self.up_w)
                .arg(&self.x)
                .arg(&mut self.act)
                .arg(&ff)
                .arg(&g_groups)
                .arg(&g_kind)
                .arg(&u_kind);
            // SAFETY: the grid covers every gate/up row, and the buffers were
            // sized from the same hidden/ff the arguments describe.
            unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch expert_gu: {e}"))?;
        }
        {
            let cfg = LaunchConfig {
                grid_dim: (self.hidden as u32, 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = stream.launch_builder(&self.down);
            launch
                .arg(&self.down_w)
                .arg(&self.act)
                .arg(&mut self.out)
                .arg(&hidden)
                .arg(&d_groups)
                .arg(&d_kind);
            // SAFETY: one block per down row; `act` holds exactly ff values.
            unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch expert_down: {e}"))?;
        }
        stream
            .synchronize()
            .map_err(|e| format!("CUDA sync: {e}"))?;

        let y: Vec<f32> = stream
            .clone_dtoh(&self.out)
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

/// The kernel source with the `spile::iq_tables` constants spliced in, so the
/// device and the CPU decode identical tables.
fn source() -> String {
    use std::fmt::Write as _;
    let mut tables = String::with_capacity(8 * 1024);

    tables.push_str("__constant__ unsigned int IQ3_GRID[256] = {\n    ");
    for (i, g) in IQ3XXS_GRID.iter().enumerate() {
        let _ = write!(
            tables,
            "0x{g:08x}u,{}",
            if i % 8 == 7 { "\n    " } else { " " }
        );
    }
    tables.push_str("};\n");

    tables.push_str("\n__constant__ unsigned char IQ3_SIGNS[128] = {\n    ");
    for (i, g) in KSIGNS_IQ2XS.iter().enumerate() {
        let _ = write!(
            tables,
            "0x{g:02x}u,{}",
            if i % 16 == 15 { "\n    " } else { " " }
        );
    }
    tables.push_str("};\n");

    tables.push_str("\n__constant__ signed char KV_IQ4[16] = {");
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
            options: vec![format!("--gpu-architecture={arch}")],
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

    /// The probe's fixture: gate 512x2048 IQ3_XXS, up 512x2048 IQ4_XS,
    /// down 2048x512 IQ4_XS.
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

        // Relative to the peak of the reference row, so near-zero outputs are
        // held to an absolute bound instead of an impossible ratio.
        let norm = expect.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let floor = 1e-3 * norm;
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut worst = 0usize;
        for (i, (g, c)) in got.iter().zip(&expect).enumerate() {
            let d = (g - c).abs();
            if d > max_abs {
                max_abs = d;
                worst = i;
            }
            max_rel = max_rel.max(d / c.abs().max(floor));
        }
        println!(
            "expert {} -> {} -> {}: max_abs {max_abs:.3e} (row {worst}) max_rel {max_rel:.3e} peak {norm:.3e}",
            gate.cols(),
            gate.rows(),
            down.rows()
        );
        assert!(
            max_rel <= 1e-3,
            "row {worst}: gpu {} cpu {} (max_abs {max_abs:.3e}, peak {norm:.3e})",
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
            need - 4 * (3 * gate.cols() + gate.rows()),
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
}
