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
    CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, LaunchConfig, PinnedHostSlice,
    PushKernelArg,
};
use std::sync::Arc;

/// The kernel source, embedded so the binary is self-contained.
const SOURCE: &str = include_str!("cuda_delta.cu");

/// Threads per block for the projection: eight warps, one row each, so the row
/// loop needs no block barrier at all.
const BLOCK: u32 = 256;
/// Threads for the beta/alpha head kernel: a hidden-wide dot per block.
const BETA_BLOCK: u32 = 256;
/// The projection grid is capped; the kernel strides over rows.
const MAX_GRID: u32 = 65535;

/// Threads for the fused update+gate block: eight warps, one state row each,
/// so a head's D rows are a few strides apart instead of D blocks.
const FUSED_BLOCK: u32 = 256;

/// Threads for one split-rule block: four warps, one state row each, and one
/// block per `split_tiles`-th of a head's rows.
const SPLIT_BLOCK: u32 = 128;
/// Row tiles per value head for the split rule. Measured on a *contended*
/// RTX 5060 (see `bench_split_tiles`): the fused launch runs 12.2 us/block and
/// the split 7.8-8.2 at 8 tiles, but the split is a second graph node and a
/// node costs ~16 us of host dispatch here, so 6 nodes would give back more
/// than the 4.3 us the kernel wins. 0 ships the fused chain (bit-identical to
/// the baseline); `SPILE_DELTA_TILES=n` is the A/B arm, and the follow-up that
/// would make the win real is folding the gate into the rule's last block per
/// head (an arrive-counter tail) so it stays one node.
const SPLIT_TILES_DEFAULT: u32 = 0;

/// Tokens per chunked-prefill sub-batch: the unit the four kernels run over.
///
/// The scratch it costs is per resident delta block (`n * (hidden + conv_dim +
/// qkv_rows + v*d + hidden + 2v)` floats), so 16 tokens is ~1.9 MB a layer at
/// the real shape -- 57 MB across 30 layers -- while the launch count a chunk
/// pays drops by `5 / (4 / 16)` i.e. 20x against the per-token chain. A chunk
/// that is not a multiple of this runs its tail through the per-token path,
/// which is token-for-token the same kernels.
const CHUNK_TOKENS: usize = 16;

/// Rows one chunked-prefill sub-batch runs, as [`CHUNK_TOKENS`] unless
/// `SPILE_DELTA_CHUNK` overrides it (rounded down to a whole [`GEMM_TOKENS`]
/// group, clamped to 8..=256) so one binary can sweep the sub-batch size.
///
/// Every kernel already loops tokens inside (`grid.y` = token for the
/// projections, an explicit token loop for the conv and the delta rule), so the
/// sub-batch size is purely how many rows share one upload, one set of four
/// launches and one readback. Measured on the 3050 at 16 / 64 / 256 rows it
/// does not move the projection at all (240.9 / 242.5 / 242.3 us a
/// layer-token), so the default stays at the smallest scratch.
fn chunk_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        match std::env::var("SPILE_DELTA_CHUNK")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            Some(n) => (n / GEMM_TOKENS * GEMM_TOKENS).clamp(GEMM_TOKENS, 256),
            None => CHUNK_TOKENS,
        }
    })
}

/// Tokens per launch of the weight-stationary projection
/// (`spile_delta_matvec_q8rp_g8r2`), and weight rows a warp owns in it: the
/// kernel's `NT`/`ROWS`, which fix its register budget at `4 * NT * ROWS`
/// accumulators. One launch per group of `GEMM_TOKENS` rows of the sub-batch.
const GEMM_TOKENS: usize = 8;
const GEMM_ROWS: usize = 2;
const _: () = assert!(CHUNK_TOKENS.is_multiple_of(GEMM_TOKENS));

/// The specialization for `kind`, or the runtime-kind kernel when this module
/// has no variant for it.
fn pick<'a>(
    table: &'a [Option<CudaFunction>],
    kind: i32,
    fallback: &'a CudaFunction,
) -> &'a CudaFunction {
    usize::try_from(kind)
        .ok()
        .and_then(|k| table.get(k))
        .and_then(|f| f.as_ref())
        .unwrap_or(fallback)
}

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
    /// The projection kernel with a runtime `kind`: the fallback, and the
    /// "before" side of the bench.
    matvec: CudaFunction,
    /// `spile_delta_matvec_k<KIND>`: the same kernel with the quant kind
    /// folded in at compile time, so the per-element branch is gone. Indexed
    /// by KIND; a missing symbol leaves that kind on the generic kernel.
    matvec_k: [Option<CudaFunction>; 6],
    /// `spile_delta_matvec_q8s{4,8,16}`: the Q8_0 kernel with the row streamed
    /// into shared as uint4 first (src/cuda_matvec.cu's wave-15 head pattern,
    /// applied to the delta row walk). Bit-identical to `matvec_k[3]`; selected
    /// per launch only for a shape whose rows are 16-byte aligned and fit in
    /// the 48 KiB shared window.
    matvec_q8s: [Option<CudaFunction>; 3],
    /// `spile_delta_matvec_q8s{4,8}p16`: the same staged kernel with a 16-byte
    /// shared row stride pad. Bit-identical; only the bank phase per row moves.
    matvec_q8s_pad: [Option<CudaFunction>; 2],
    /// `spile_delta_matvec_q8mb{2,3,4,6,8}`: the Q8_0 byte kernel with only the
    /// `__launch_bounds__` minBlocks operand changed (occupancy probe). Bench
    /// arms only: no production path selects them, so they are dead outside
    /// `cfg(test)`.
    #[allow(dead_code)]
    matvec_q8_lb: [Option<CudaFunction>; 5],
    /// `spile_delta_matvec_q8r2`: two rows per warp, per-row arithmetic
    /// unchanged (mapping probe). Bench arm only, like `matvec_q8_lb`.
    #[allow(dead_code)]
    matvec_q8_r2: Option<CudaFunction>,
    /// `spile_delta_matvec_f16`: the projection over fp16-transcoded Q8_0
    /// weights. Same launch signature; `row_bytes` is `cols * 2`.
    matvec_f16: Option<CudaFunction>,
    /// `SPILE_DELTA_STAGE`: 0 forces the byte kernel, 4/8/16 force that many
    /// staged rows, unset picks the largest size that fits.
    stage_mode: i32,
    /// `SPILE_DELTA_TRANSCODE=f16`: read the Q8_0 projections from the fp16
    /// device copies instead of decoding packed bytes per element.
    transcode: bool,
    /// `spile_delta_matvec_q8rp`: the Q8_0 projection over the aligned quad
    /// records [`q8_repack`] writes, so a lane's four block bytes are one
    /// 32-bit load instead of four byte loads 34 bytes apart.
    matvec_q8rp: Option<CudaFunction>,
    /// `spile_delta_matvec_q6rp` / `_q5rp`: the same repack idea for the K
    /// quants, whose superblocks are the other 51 of the 60 delta projections
    /// in the real checkpoint. Same launch signature; `row_bytes` is the packed
    /// one (the permute keeps the byte count).
    matvec_q6rp: Option<CudaFunction>,
    /// `spile_delta_matvec_q6rp2`: the wave-26 Q6_K record, whose body carries
    /// `d*sc` as fp32 so the kernel skips the per-superblock scale multiply.
    matvec_q6rp2: Option<CudaFunction>,
    matvec_q5rp: Option<CudaFunction>,
    /// Which projection buffer is in the repacked layout. A repacked projection
    /// replaces its packed upload (same byte count for every layout), so the
    /// footprint is unchanged; `false` keeps the packed decode.
    qkv_rp: bool,
    out_rp: bool,
    /// The Q6_K projections were repacked into the wave-26 record that carries
    /// the precomputed `d*sc` products (`q6_repack2`), so `row_bytes` is the
    /// 258-byte stride and `spile_delta_matvec_q6rp2` walks the buffer.
    qkv_rp2: bool,
    out_rp2: bool,
    beta: CudaFunction,
    beta_k: [Option<CudaFunction>; 6],
    /// `spile_delta_beta_f16`: the beta/alpha head kernel over fp16 weights.
    beta_f16: Option<CudaFunction>,
    conv: CudaFunction,
    /// The split delta-rule and gated-norm kernels: the fallback when the fused
    /// kernel is unavailable, and the "before" side of the bench.
    update: CudaFunction,
    gate: CudaFunction,
    /// Delta rule + gated norm in one launch, one block per value head.
    update_gate: Option<CudaFunction>,
    /// The same pair as two launches, with the rule split over `split_tiles`
    /// row tiles per head (`grid.x`) on top of the head (`grid.y`), so the
    /// state's rows fill the SMs instead of one block per head walking them.
    /// Bit-identical to `update_gate` (see the kernel's comment): only the
    /// row->block map and the place the readout lands change.
    update_split: Option<CudaFunction>,
    gate2: Option<CudaFunction>,
    /// Row tiles per value head for the split rule; 0 keeps the fused kernel.
    split_tiles: u32,
    /// Packed `qkv_gate` (rows x hidden) and `ssm_out` (hidden x value_dim).
    qkv_w: CudaSlice<u8>,
    out_w: CudaSlice<u8>,
    /// fp16-transcoded copies of the Q8_0 projections (`SPILE_DELTA_TRANSCODE=f16`).
    /// One fp16 per element, `round_f16(d*q)`; `None` keeps the packed decode.
    qkv_wf16: Option<CudaSlice<u16>>,
    out_wf16: Option<CudaSlice<u16>>,
    /// `beta_alpha` (`2V x hidden`) plus `a` and `dt_bias`, so the per-token
    /// factors are a kernel instead of a CPU matvec. `None` when the checkpoint
    /// stores that projection in a type the decode does not cover; the CPU
    /// matvec below then stays in charge, exactly as before.
    ba_w: Option<CudaSlice<u8>>,
    /// fp16 bytes of `beta_alpha` when it is Q8_0 and transcode is on.
    ba_wf16: Option<CudaSlice<u16>>,
    ba_s: Option<CudaSlice<f32>>,
    ba_row_bytes: i64,
    ba_kind: i32,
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
    /// Page-locked staging for the per-token copies. A pageable `&[f32]` makes
    /// cudarc's "async" copy a synchronizing one, so every token stalled on
    /// the host before the kernels were allowed to start.
    x_host: PinnedHostSlice<f32>,
    y_host: PinnedHostSlice<f32>,
    /// The per-token launch chain captured once and replayed. `None` when the
    /// driver refuses capture; `attempt` then launches the same kernels
    /// directly, with identical arguments and buffers.
    graph: Option<CudaGraph>,
    /// The chunked-prefill kernels: the same bodies with `grid.y` = token (the
    /// projections, the beta/alpha pair) or a token loop inside (the conv, the
    /// delta rule). Absent on an image older than this one, in which case
    /// [`run_chunk`](Self::run_chunk) keeps the per-token path.
    matvec_nt: [Option<CudaFunction>; 6],
    matvec_rp_nt: [Option<CudaFunction>; 4],
    /// `spile_delta_matvec_{q6rp2,q6rp,q8rp}_t4`: the same repacked records with
    /// four tokens per weight row, so a record's traffic is a quarter. The
    /// chunked path prefers them whenever the projection is one of those.
    matvec_t4: [Option<CudaFunction>; 3],
    /// `spile_delta_matvec_q8rp_g8r2`: eight tokens against one decode of each
    /// weight record, two records per warp so every activation load feeds two
    /// products. This is the arm the chunked path wants -- the record is
    /// 26.7 MB and the per-token walk re-reads it -- and `gemm_on` lets one
    /// binary measure both (`SPILE_DELTA_GEMM=0`).
    matvec_gemm: Option<CudaFunction>,
    /// `spile_delta_matvec_q6rp_g8r2`: the same weight-stationary walk over the
    /// Q6_K repack. The delta qkv projection is Q6_K in the checkpoint
    /// (`blk.N.attn_qkv_gate`, 12288x2048), so this -- not the Q8_0 arm -- is
    /// what the in-situ projection needs; without it the chunked path fell back
    /// to `q6rp_nt`, one full 20.6 MB record read per token.
    matvec_gemm_q6: Option<CudaFunction>,
    /// `spile_delta_matvec_q5rp_g8r2`: the same walk over the Q5_K repack, the
    /// kind 26 of the 30 delta qkv projections actually carry.
    matvec_gemm_q5: Option<CudaFunction>,
    gemm_on: bool,
    beta_nt: [Option<CudaFunction>; 6],
    conv_nt: Option<CudaFunction>,
    update_gate_nt: Option<CudaFunction>,
    /// Chunk scratch: one sub-batch of [`CHUNK_TOKENS`] rows. Allocated on the
    /// first chunked prefill, so a decode-only session never pays for it.
    chunk: Option<ChunkScratch>,
    /// The device every buffer above lives on, kept for the chunk scratch's
    /// page-locked staging (`alloc_pinned` needs the context, not the stream).
    ctx: Arc<CudaContext>,
    /// Set when the scratch could not be allocated at all: a device that cannot
    /// afford it keeps the per-token chain instead of failing the prefill.
    chunk_off: bool,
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

/// A DeltaNet block's sequence state, copied off the device (see
/// [`CudaDelta::export_state`]).
///
/// These two buffers are the whole of what a recurrent block carries between
/// tokens: `qkv`, `value` and `factors` are per-token scratch that every `run`
/// rewrites before use. `Clone` so a snapshot can be kept and restored more
/// than once, matching the CPU [`crate::qwen4::deltanet::DeltaState`].
#[derive(Clone, Debug)]
pub struct CudaDeltaState {
    /// `conv_dim * (conv_k - 1)` floats: the short-conv inputs, oldest first.
    pub history: Vec<f32>,
    /// `n_v_heads * head_dim * head_dim` floats: `S[k][v]` transposed per head.
    pub state: Vec<f32>,
}

impl CudaDeltaState {
    /// Host bytes this capture costs: the per-layer cost of a device snapshot.
    pub fn len_bytes(&self) -> usize {
        (self.history.len() + self.state.len()) * std::mem::size_of::<f32>()
    }
}

/// The device buffers one chunked-prefill sub-batch needs, all
/// [`CHUNK_TOKENS`] rows wide: the activations in, the input projection, the
/// conv output, the delta readout, the per-token beta/alpha pair, and the rows
/// out. Per token these are the fields the single-token chain already had;
/// only the row count changes.
struct ChunkScratch {
    x: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    value: CudaSlice<f32>,
    y: CudaSlice<f32>,
    factors: CudaSlice<f32>,
    /// Rows this scratch was sized for ([`chunk_rows`] at allocation).
    rows: usize,
    /// Page-locked staging for the sub-batch's rows in and out. A pageable
    /// `&[f32]` makes cudarc's "async" copy a synchronizing one, so every
    /// sub-batch used to stall the host and drain the stream twice around work
    /// that is a single burst; pinned, the copies are enqueued like the
    /// launches and the one explicit sync at the end is the only drain.
    x_host: PinnedHostSlice<f32>,
    y_host: PinnedHostSlice<f32>,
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
/// Graph capture failure is reported once, not once per layer.
static GRAPH_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The first chunked-prefill decision is reported once, so a run says whether
/// the chunked chain is actually in charge.
static CHUNK_REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// One line per projection arm per process: which kernel the chunked prefill's
/// projection actually reached, at what shape. Printed once each so a serving
/// log names the arm without spamming.
static GEMM_REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PROJ_REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Host-side split of one `run`, gated by `SPILE_DELTA_HOST=1`.
///
/// The block is device-bound (~0.9 ms of kernels), so host cost only shows up
/// as a gap between device busy time and wall time. These three slots are
/// where that gap can come from: the per-token staging writes and copy
/// (`prepare`), the graph launch or the five direct submits (`launch`), and
/// the dtoh plus stream drain (`readback`). One line per token's worth of
/// recurrent layers, printed every `LAYERS` calls.
mod hostprof {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;
    use std::time::Instant;

    pub const PREPARE: usize = 0;
    pub const LAUNCH: usize = 1;
    pub const READBACK: usize = 2;
    pub const SLOTS: usize = 3;
    const NAMES: [&str; SLOTS] = ["prepare", "launch", "readback"];
    /// Recurrent layers per token in Qwen4-35B-A3B; one report per token.
    const LAYERS: u64 = 30;

    static NS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static ON: OnceLock<bool> = OnceLock::new();

    #[inline]
    pub fn on() -> bool {
        *ON.get_or_init(|| std::env::var_os("SPILE_DELTA_HOST").is_some())
    }

    #[inline]
    pub fn add(slot: usize, since: Instant) {
        NS[slot].fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
    }

    pub fn tick() {
        if !on() {
            return;
        }
        let n = CALLS.fetch_add(1, Relaxed) + 1;
        if !n.is_multiple_of(LAYERS) {
            return;
        }
        let mut line = format!("delta.host tokens={} ", n / LAYERS);
        let mut total = 0.0f64;
        for (slot, name) in NAMES.iter().enumerate() {
            let us = NS[slot].load(Relaxed) as f64 / 1e3 / (n / LAYERS) as f64;
            total += us;
            line.push_str(&format!("{name}={us:.2}us/token "));
        }
        eprintln!("{line}total={total:.2}us/token");
    }
}

/// Device-stage split of one chunked sub-batch, gated by the same
/// `SPILE_DELTA_HOST=1`. Each stage is drained before it is charged, so the
/// numbers are the kernels themselves rather than a submission cost -- which is
/// what says whether a chunked layer is launch-bound or work-bound. One line
/// per chunk's worth of recurrent layers (30 calls), in us per layer-token.
mod chunkprof {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    pub const UPLOAD: usize = 0;
    pub const FACTORS: usize = 1;
    pub const PROJ: usize = 2;
    pub const CONV: usize = 3;
    pub const DELTA: usize = 4;
    pub const OUT: usize = 5;
    pub const READ: usize = 6;
    pub const SLOTS: usize = 7;
    const NAMES: [&str; SLOTS] = ["upload", "factors", "proj", "conv", "delta", "out", "read"];
    const LAYERS: u64 = 30;

    static NS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
    static CALLS: AtomicU64 = AtomicU64::new(0);

    #[inline]
    pub fn add(slot: usize, since: Instant) {
        NS[slot].fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
    }

    pub fn tick(tokens: u64) {
        if !super::hostprof::on() {
            return;
        }
        let n = CALLS.fetch_add(1, Relaxed) + 1;
        if !n.is_multiple_of(LAYERS) {
            return;
        }
        let per = (n * tokens) as f64;
        let mut line = String::from("delta.chunk ");
        let mut total = 0.0f64;
        for (slot, name) in NAMES.iter().enumerate() {
            let us = NS[slot].load(Relaxed) as f64 / 1e3 / per;
            total += us;
            line.push_str(&format!("{name}={us:.2} "));
        }
        eprintln!("{line}us/token-lane total={total:.2}");
    }
}

/// Charges the host wall clock to the [`hostprof`] slots; a no-op when off.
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

    #[inline]
    fn charge(&mut self, slot: usize) {
        if self.live {
            hostprof::add(slot, self.at);
            self.at = std::time::Instant::now();
        }
    }
}

/// `SPILE_DELTA_TRANSCODE=f16` opts a block into the fp16-weight projection.
/// Unset (or any other value) keeps the packed Q8_0 decode, byte for byte.
fn transcode_f16() -> bool {
    std::env::var("SPILE_DELTA_TRANSCODE").as_deref() == Ok("f16")
}

/// Bytes the weight buffer of `w` needs at this transcode mode: a Q8_0 tensor
/// becomes one fp16 per element (`rows*cols*2`), everything else keeps its
/// packed bytes rounded up to a 4-byte allocation.
fn weight_bytes(w: &crate::tensor::Qt, transcode: bool) -> usize {
    if transcode && w.ty() == GgmlType::Q8_0 {
        w.rows() * w.cols() * 2
    } else {
        w.data().len().next_multiple_of(4)
    }
}

/// Decode a Q8_0 tensor on the host to fp16 values, exactly as the device
/// decode would compute them: `round_f16(d * q)` with `d` the block's fp16
/// scale widened to f32 and `q` the signed byte. The rounding is the drift the
/// transcode arm measures. `None` for any other type.
fn q8_to_f16(w: &crate::tensor::Qt) -> Option<Vec<u16>> {
    if w.ty() != GgmlType::Q8_0 {
        return None;
    }
    let (rows, cols) = (w.rows(), w.cols());
    let mut out = Vec::with_capacity(rows * cols);
    let mut row = vec![0f32; cols];
    for r in 0..rows {
        w.row(r, &mut row);
        for &v in &row {
            out.push(half::f16::from_f32(v).to_bits());
        }
    }
    Some(out)
}

/// `SPILE_DELTA_REPACK`: keep the projections in the aligned record layouts of
/// [`q8_repack`]/[`q6_repack`]/[`q5_repack`] instead of the packed blocks. The
/// values are identical (the repack moves bytes, it does not round), so this
/// only changes which addresses the decode reads. On by default: bit-exact and
/// measured 8.6-8.8 -> 10.7 tok/s e2e on the 3050 (attn.compute 46 -> 25 ms).
/// Set `SPILE_DELTA_REPACK=0` to get the packed kernels back.
fn repack_q8() -> bool {
    !matches!(
        std::env::var("SPILE_DELTA_REPACK").as_deref(),
        Ok("0") | Ok("off")
    )
}

/// Transcode a Q8_0 tensor into 136-byte quad records: four 32-element blocks
/// per record, four fp16 scales (the packed block's own 16 bits, in block
/// order) at bytes 0..7, then 128 quant bytes transposed so byte
/// `8 + 4*element + k` is block `k`'s quant for that element. Four packed
/// blocks are 4*34 = 136 bytes, so the buffer is exactly the packed size.
///
/// Why: the packed 34-byte stride leaves a block only 2-byte aligned, so the
/// decode reads one byte per element per block. In this layout the four values
/// a lane needs for its four accumulators are adjacent and 4-byte aligned, and
/// the four scales are one 8-byte load. `None` for a non-Q8_0 tensor or a row
/// that is not a whole number of 128-element groups.
fn q8_repack(w: &crate::tensor::Qt) -> Option<Vec<u8>> {
    if w.ty() != GgmlType::Q8_0 {
        return None;
    }
    let (rows, cols) = (w.rows(), w.cols());
    if rows == 0 || cols == 0 || cols % 128 != 0 {
        return None;
    }
    let src = w.data();
    let row_bytes = src.len() / rows;
    let quads = cols / 128;
    if row_bytes != quads * 136 {
        return None;
    }
    let mut out = vec![0u8; src.len()];
    for (s, d) in src
        .chunks_exact(row_bytes)
        .zip(out.chunks_exact_mut(row_bytes))
    {
        for (sb, db) in s
            .as_chunks::<136>()
            .0
            .iter()
            .zip(d.as_chunks_mut::<136>().0.iter_mut())
        {
            for (k, blk) in sb.as_chunks::<34>().0.iter().enumerate() {
                db[2 * k] = blk[0];
                db[2 * k + 1] = blk[1];
                for (e, &q) in blk[2..34].iter().enumerate() {
                    db[8 + 4 * e + k] = q;
                }
            }
        }
    }
    Some(out)
}

/// Transcode a Q6_K tensor into the layout `spile_delta_matvec_q6rp` walks.
///
/// A row becomes `[nsb * 208 body][nsb * 2 f16 d]` with `nsb = cols / 256`: the
/// same 210 bytes per superblock, moved. Each 208-byte body gives a lane its
/// whole superblock in three aligned loads:
/// - `0..128`: uint at `4*L` = `ql[L]`, `ql[32+L]`, `ql[64+L]`, `ql[96+L]`
///   (both 128-value halves' two quant bytes each);
/// - `128..192`: ushort at `128 + 2*L` = `qh[L]`, `qh[32+L]` (both halves);
/// - `192..208`: uint2 at `192 + 8*I`, `I = lane>>4`, = `sc[8h + I + 2k]` as
///   byte `4h + k` (the four block scales of half 0, then of half 1).
///
/// The fp16 `d` of a superblock has to leave the superblock for those loads to
/// stay aligned: the packed stride 210 is not a multiple of 4, so the d's
/// collect at the row tail, where `row * row_bytes` keeps every body 16-byte
/// aligned. `None` for a non-Q6_K tensor, a shape that is not a whole number of
/// 256-value superblocks, or a row stride the aligned loads could not assume.
fn q6_repack(w: &crate::tensor::Qt) -> Option<Vec<u8>> {
    if w.ty() != GgmlType::Q6_K {
        return None;
    }
    let (rows, cols) = (w.rows(), w.cols());
    if rows == 0 || cols == 0 || cols % 256 != 0 {
        return None;
    }
    let src = w.data();
    let row_bytes = src.len() / rows;
    let nsb = cols / 256;
    if row_bytes != nsb * 210 || !row_bytes.is_multiple_of(16) {
        return None;
    }
    let mut out = vec![0u8; src.len()];
    for (s, d) in src
        .chunks_exact(row_bytes)
        .zip(out.chunks_exact_mut(row_bytes))
    {
        for sb in 0..nsb {
            let b = &s[sb * 210..sb * 210 + 210];
            let o = sb * 208;
            for l in 0..32 {
                d[o + 4 * l] = b[l];
                d[o + 4 * l + 1] = b[32 + l];
                d[o + 4 * l + 2] = b[64 + l];
                d[o + 4 * l + 3] = b[96 + l];
                d[o + 128 + 2 * l] = b[128 + l];
                d[o + 129 + 2 * l] = b[160 + l];
            }
            for i in 0..2 {
                for h in 0..2 {
                    for k in 0..4 {
                        d[o + 192 + 8 * i + 4 * h + k] = b[192 + 8 * h + i + 2 * k];
                    }
                }
            }
            let t = nsb * 208 + 2 * sb;
            d[t] = b[208];
            d[t + 1] = b[209];
        }
    }
    Some(out)
}

/// `SPILE_DELTA_Q6RP2`: repack Q6_K projections into the wave-26 record that
/// stores the `d*sc` products as fp32 (`q6_repack2`), which removes 8 int->float
/// converts, 8 scale multiplies and the `cvt.f32.f16` per superblock from the
/// decode. The products are the same fp32 values the packed kernel multiplies
/// (exact widenings, one IEEE multiply), so the output stays bit-identical.
/// Costs 258 bytes per 256-value superblock instead of 210 (+23% on the Q6_K
/// projections only).
///
/// **Off by default.** The kernel-level win is real on the 5060 (1.76x proj /
/// 2.02x out against the plain repack), but it does not survive end to end on
/// the 3050, the GPU that decodes this model: two independent interleaved A/Bs
/// are a wash. Wave 26 (serve, n=60, 3 rounds, `=1` vs `=0`) gave 9.47 vs 9.61
/// tok/s; wave 29 (CLI, n=40, `-n` arms on/off/off/on/on/off, ctx 65536) gave
/// 6.67 vs 6.62 tok/s with `attn.compute` 32.3 vs 33.1 ms/token. Neither is
/// outside run-to-run drift, so the record buys +23% weight traffic on the
/// Q6_K projections and no measurable token rate. `=1`/`on` re-enables it (and
/// is what `bench_q6rp2_ab_solo` sets), a failed allocation still falls back on
/// its own.
fn q6rp2_on() -> bool {
    matches!(
        std::env::var("SPILE_DELTA_Q6RP2").as_deref(),
        Ok("1") | Ok("on")
    )
}

/// Transcode a Q6_K tensor into the layout `spile_delta_matvec_q6rp2` walks.
///
/// A row becomes `[nsb * 256 body][nsb * 2 f16 d]`, `nsb = cols / 256`, i.e. 258
/// bytes per superblock against the packed 210. The `ql`/`qh` bytes of the body
/// are byte-for-byte the q6rp layout (`q6_repack`), and `192..256` holds the 16
/// `d * sc` products as fp32 in the order the lane loads them: float4 at
/// `192 + 16*bi`, `bi = 2*h + i`, component `k = d * sc[8h + i + 2k]`.
///
/// `d` is the superblock's fp16 widened to fp32 (exact) and `sc` an int8, so
/// this is the same single-rounding fp32 product the device computes today; the
/// host multiply is bit-identical because NVRTC runs without `--use_fast_math`
/// or `-ftz=true`. `None` for a non-Q6_K tensor, a shape that is not a whole
/// number of superblocks, or a row stride the float4 loads could not assume
/// (`nsb * 258` must be 16-byte aligned, so `nsb` a multiple of 8).
fn q6_repack2(w: &crate::tensor::Qt) -> Option<Vec<u8>> {
    if w.ty() != GgmlType::Q6_K {
        return None;
    }
    let (rows, cols) = (w.rows(), w.cols());
    if rows == 0 || cols == 0 || cols % 256 != 0 {
        return None;
    }
    let src = w.data();
    let row_bytes = src.len() / rows;
    let nsb = cols / 256;
    let out_row = nsb * 258;
    if row_bytes != nsb * 210 || !out_row.is_multiple_of(16) {
        return None;
    }
    let mut out = vec![0u8; rows.checked_mul(out_row)?];
    for (s, d) in src
        .chunks_exact(row_bytes)
        .zip(out.chunks_exact_mut(out_row))
    {
        for sb in 0..nsb {
            let b = &s[sb * 210..sb * 210 + 210];
            let o = sb * 256;
            // ql/qh: identical to q6_repack, so the two records decode quants
            // the same way.
            for l in 0..32 {
                d[o + 4 * l] = b[l];
                d[o + 4 * l + 1] = b[32 + l];
                d[o + 4 * l + 2] = b[64 + l];
                d[o + 4 * l + 3] = b[96 + l];
                d[o + 128 + 2 * l] = b[128 + l];
                d[o + 129 + 2 * l] = b[160 + l];
            }
            let dv = half::f16::from_bits(u16::from_le_bytes([b[208], b[209]])).to_f32();
            for h in 0..2 {
                for i in 0..2 {
                    let bi = 2 * h + i;
                    for k in 0..4 {
                        let sc = (b[192 + 8 * h + i + 2 * k] as i8) as f32;
                        let p = dv * sc;
                        let at = o + 192 + 16 * bi + 4 * k;
                        d[at..at + 4].copy_from_slice(&p.to_le_bytes());
                    }
                }
            }
            let t = nsb * 256 + 2 * sb;
            d[t] = b[208];
            d[t + 1] = b[209];
        }
    }
    Some(out)
}

/// Transcode a Q5_K tensor into the layout `spile_delta_matvec_q5rp` walks:
/// 176 bytes per superblock, in place.
/// - `0..4`: `d`, `dmin`, untouched;
/// - `4..16`: the 12 packed scale/min bytes, untouched;
/// - `16..48`: `qh`, byte `16+L` = `qh[L]`;
/// - `48..112`: chunk 0's group pairs, byte `48 + 2*L` = `qs[L]`,
///   `49 + 2*L` = `qs[32 + L]`;
/// - `112..176`: chunk 1's, byte `112 + 2*L` = `qs[64 + L]`,
///   `113 + 2*L` = `qs[96 + L]`.
///
/// A lane's two group bytes for a chunk sit 32 apart in the packed layout and
/// are adjacent here, i.e. one 2-byte load. 176 is a multiple of 16, so every
/// superblock stays aligned without moving anything else.
fn q5_repack(w: &crate::tensor::Qt) -> Option<Vec<u8>> {
    if w.ty() != GgmlType::Q5_K {
        return None;
    }
    let (rows, cols) = (w.rows(), w.cols());
    if rows == 0 || cols == 0 || cols % 256 != 0 {
        return None;
    }
    let src = w.data();
    let row_bytes = src.len() / rows;
    let nsb = cols / 256;
    if row_bytes != nsb * 176 || !row_bytes.is_multiple_of(16) {
        return None;
    }
    let mut out = vec![0u8; src.len()];
    for (s, d) in src
        .chunks_exact(row_bytes)
        .zip(out.chunks_exact_mut(row_bytes))
    {
        for sb in 0..nsb {
            let b = &s[sb * 176..sb * 176 + 176];
            let o = sb * 176;
            d[o..o + 16].copy_from_slice(&b[..16]);
            for l in 0..32 {
                d[o + 16 + l] = b[16 + l];
                d[o + 48 + 2 * l] = b[48 + l];
                d[o + 49 + 2 * l] = b[80 + l];
                d[o + 112 + 2 * l] = b[112 + l];
                d[o + 113 + 2 * l] = b[144 + l];
            }
        }
    }
    Some(out)
}

/// The repacked bytes for whichever layout this module has a kernel for, i.e.
/// the same tensor in a lane-major permute. `None` keeps the packed decode.
fn repack_for(w: &crate::tensor::Qt) -> Option<Vec<u8>> {
    match w.ty() {
        GgmlType::Q8_0 => q8_repack(w),
        GgmlType::Q6_K => q6_repack(w),
        GgmlType::Q5_K => q5_repack(w),
        _ => None,
    }
}

// One PTX image per architecture: a 30-layer model builds 30 of these and
// NVRTC is the expensive half, so the image and its loaded module are shared
// process-wide through [`crate::cuda_common`].
impl CudaDelta {
    /// The bytes the layer would own: both packed projections plus every
    /// device activation and state buffer. `None` on a shape the kernels or
    /// the model cannot express.
    pub fn bytes(c: &Qwen4Config, w: &LinearAttn) -> Option<usize> {
        Self::bytes_impl(c, w, transcode_f16())
    }

    /// [`bytes`] at an explicit transcode mode: the fp16 arm allocates one
    /// fp16 per element for each Q8_0 projection, so its budget is ~1.9x the
    /// packed one (34 bytes per 32 elements vs 64) and placement stops sooner.
    fn bytes_impl(c: &Qwen4Config, w: &LinearAttn, transcode: bool) -> Option<usize> {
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
            + 2 * v
            // the beta/alpha head kernel's a and dt_bias copy
            + 2 * v;
        (4 * floats)
            .checked_add(weight_bytes(&w.qkv_gate, transcode))?
            .checked_add(weight_bytes(&w.out, transcode))?
            .checked_add(
                // resident only when the decode covers that projection's type
                if kind_of(w.beta_alpha.ty()).is_ok() {
                    weight_bytes(&w.beta_alpha, transcode)
                } else {
                    0
                },
            )
    }

    pub fn new(c: &Qwen4Config, w: &LinearAttn, budget: usize) -> Result<Self, String> {
        Self::new_impl(c, w, budget, transcode_f16(), repack_q8())
    }

    /// [`new`] at an explicit transcode mode. `transcode` turns each Q8_0
    /// projection into an fp16 device buffer at placement; `false` uploads the
    /// packed bytes and runs the existing decode kernels, unchanged.
    fn new_impl(
        c: &Qwen4Config,
        w: &LinearAttn,
        budget: usize,
        transcode: bool,
        repack: bool,
    ) -> Result<Self, String> {
        let need = Self::bytes_impl(c, w, transcode).ok_or("unsupported DeltaNet shape")?;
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

        // One device for the whole process: every DeltaNet layer shares the
        // context and the loaded image instead of paying its own NVRTC compile.
        let shared = crate::cuda_common::shared()?;
        let ctx = &shared.ctx;
        let (maj, min) = shared.cc;
        // A created (non-blocking) stream: graph capture is rejected on the
        // legacy default stream, and the implicit syncs it carries with the
        // legacy default stream are exactly what the assembled path paid for.
        // Every slice below is owned by this module and touched only on this
        // stream, so the factory also disables cudarc's per-slice event
        // tracking — a wait recorded before `begin_capture` trips
        // CUDA_ERROR_STREAM_CAPTURE_ISOLATION.
        let stream = crate::cuda_common::make_stream(ctx)?;
        let (module, compiled) = crate::cuda_common::module_cached(
            SOURCE,
            ctx,
            shared.cc,
            &[],
            &crate::cuda_common::archs(shared.cc),
        )?;
        let func = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| format!("CUDA symbol {name}: {e}"))
        };
        let matvec = func("spile_delta_matvec")?;
        let beta = func("spile_delta_beta")?;
        let conv = func("spile_delta_conv")?;
        let update = func("spile_delta_update")?;
        let gate = func("spile_delta_gate")?;
        // The compile-time-KIND variants. Absent symbols just keep that kind on
        // the generic kernel, so an older image still runs.
        let optional = |name: &str| module.load_function(name).ok();
        let mut matvec_k: [Option<CudaFunction>; 6] = Default::default();
        let mut beta_k: [Option<CudaFunction>; 6] = Default::default();
        for (k, slot) in matvec_k.iter_mut().enumerate() {
            *slot = optional(&format!("spile_delta_matvec_k{k}"));
        }
        // The per-chunk decode specializations (Q8_0, Q6_K) are drop-in
        // alternatives for the same launch signature, so they take the KIND
        // slots; an image without them keeps the plain KIND variant.
        if let Some(f) = optional("spile_delta_matvec_q8") {
            matvec_k[3] = Some(f);
        }
        if let Some(f) = optional("spile_delta_matvec_q6") {
            matvec_k[4] = Some(f);
        }
        // Row-staged Q8_0 variants: drop-in for the same launch signature, one
        // symbol per rows-per-block, chosen per launch from the shape.
        let mut matvec_q8s: [Option<CudaFunction>; 3] = Default::default();
        for (slot, rows) in matvec_q8s.iter_mut().zip([4u32, 8, 16]) {
            *slot = optional(&format!("spile_delta_matvec_q8s{rows}"));
        }
        let mut matvec_q8s_pad: [Option<CudaFunction>; 2] = Default::default();
        for (slot, rows) in matvec_q8s_pad.iter_mut().zip([4u32, 8]) {
            *slot = optional(&format!("spile_delta_matvec_q8s{rows}p16"));
        }
        // Occupancy probes: same Q8_0 body, different launch-bounds minBlocks, so
        // the only difference between arms is how many blocks stay resident.
        let mut matvec_q8_lb: [Option<CudaFunction>; 5] = Default::default();
        for (slot, mb) in matvec_q8_lb.iter_mut().zip([2u32, 3, 4, 6, 8]) {
            *slot = optional(&format!("spile_delta_matvec_q8mb{mb}"));
        }
        let matvec_q8_r2 = optional("spile_delta_matvec_q8r2");
        // fp16 transcode kernels; absent only on an image older than this one,
        // in which case the transcode arm refuses rather than run the wrong path.
        let matvec_f16 = optional("spile_delta_matvec_f16");
        // The aligned-layout kernels: same signature, `row_bytes` is the
        // repacked stride (identical to the packed one, one byte per packed
        // byte). One per quant kind the checkpoint stores its projections in.
        let matvec_q8rp = optional("spile_delta_matvec_q8rp");
        let matvec_q6rp = optional("spile_delta_matvec_q6rp");
        let matvec_q6rp2 = optional("spile_delta_matvec_q6rp2");
        let matvec_q5rp = optional("spile_delta_matvec_q5rp");
        // Chunked-prefill kernels: the same bodies with the token on `grid.y` (or
        // a token loop). All optional, so an image without them keeps the
        // per-token chain.
        let mut matvec_nt: [Option<CudaFunction>; 6] = Default::default();
        for (k, slot) in matvec_nt.iter_mut().enumerate() {
            *slot = optional(&format!("spile_delta_matvec_nt{k}"));
        }
        let matvec_rp_nt = [
            optional("spile_delta_matvec_q8rp_nt"),
            optional("spile_delta_matvec_q6rp_nt"),
            optional("spile_delta_matvec_q6rp2_nt"),
            optional("spile_delta_matvec_q5rp_nt"),
        ];
        let matvec_t4 = [
            optional("spile_delta_matvec_q6rp2_t4"),
            optional("spile_delta_matvec_q6rp_t4"),
            optional("spile_delta_matvec_q8rp_t4"),
        ];
        let matvec_gemm = optional("spile_delta_matvec_q8rp_g8r2");
        let matvec_gemm_q6 = optional("spile_delta_matvec_q6rp_g8r2");
        let matvec_gemm_q5 = optional("spile_delta_matvec_q5rp_g8r2");
        let mut beta_nt: [Option<CudaFunction>; 6] = Default::default();
        for (k, slot) in beta_nt.iter_mut().enumerate() {
            *slot = optional(&format!("spile_delta_beta_nt{k}"));
        }
        let conv_nt = optional("spile_delta_conv_nt");
        let update_gate_nt = optional("spile_delta_update_gate_nt");
        let rp_fn = |kind: i32| -> Option<CudaFunction> {
            match kind {
                3 => matvec_q8rp.clone(),
                4 => matvec_q6rp.clone(),
                5 => matvec_q5rp.clone(),
                _ => None,
            }
        };
        // Off by default, and now measured: the solo A/B on an exclusive
        // RTX 5060 (no compute co-tenant; the 3050 host has neither the repo nor
        // nvcc, so the wave-16/17 numbers above stay UNVERIFIED) ran byte /
        // stage8 / stage16 / stage8p16 at the real Q8_0 shapes, 3 rounds,
        // launch order reversed each round, 30 launches per arm after a 20-launch
        // ramp. qkv 12288x2048: byte 231.1/163.4/264.1, stage8 233.0/274.7/233.1,
        // stage16 449.3/437.3/471.1, stage8p16 286.3/251.1/243.1 us; ssm_out
        // 2048x4096: byte 102.4/70.5/98.5, stage8 197.4/191.1/191.5 us. So
        // staging is NOT a win here -- byte beats stage8 in 2 of 3 proj rounds
        // and roughly ties the third, stage16 costs 1.9x, and `out` loses 2x to
        // staging in every round. `SPILE_DELTA_STAGE=8` remains opt-in for a
        // machine where it wins; `=auto` applies the shape heuristic, 4/16 pin a
        // depth, 0/unset pins the byte kernel.
        let stage_mode = match std::env::var("SPILE_DELTA_STAGE") {
            Ok(s) if s.trim() == "auto" => -1,
            Ok(s) => s
                .trim()
                .parse::<i32>()
                .ok()
                .filter(|n| matches!(n, 0 | 4 | 8 | 16))
                .unwrap_or(0),
            Err(_) => 0,
        };
        for (k, slot) in beta_k.iter_mut().enumerate() {
            *slot = optional(&format!("spile_delta_beta_k{k}"));
        }
        let update_gate = optional("spile_delta_update_gate");
        let update_split = optional("spile_delta_update_split");
        let gate2 = optional("spile_delta_gate2");
        // Row tiles per value head. The tiles are exact state-row ranges, so any
        // count is correct; 0 pins the fused kernel, unset takes the measured
        // default. `SPILE_DELTA_TILES` is the A/B knob.
        let split_tiles = match std::env::var("SPILE_DELTA_TILES") {
            Ok(s) if s.trim() == "0" => 0u32,
            Ok(s) => s.trim().parse::<u32>().ok().unwrap_or(SPLIT_TILES_DEFAULT),
            Err(_) => SPLIT_TILES_DEFAULT,
        };
        let beta_f16 = optional("spile_delta_beta_f16");

        let upload = |bytes: &[u8]| {
            stream
                .clone_htod(bytes)
                .map_err(|e| format!("CUDA weights: {e}"))
        };
        let upload16 = |v: &[u16]| {
            stream
                .clone_htod(v)
                .map_err(|e| format!("CUDA weights: {e}"))
        };
        let dummy_w = || {
            stream
                .alloc_zeros::<u8>(1)
                .map_err(|e| format!("CUDA weights: {e}"))
        };
        let zeros = |n: usize| {
            stream
                .alloc_zeros::<f32>(n)
                .map_err(|e| format!("CUDA buffer: {e}"))
        };
        // Which projections transcode. A transcoded projection drops its packed
        // upload (a 1-byte placeholder keeps the field's type), so the resident
        // footprint is the fp16 size, not packed + fp16.
        let qkv_f16 = transcode && qkv_kind == 3;
        let out_f16 = transcode && out_kind == 3;
        if (qkv_f16 || out_f16) && matvec_f16.is_none() {
            return Err("CUDA transcode kernel spile_delta_matvec_f16 missing".into());
        }
        let qkv_wf16 = if qkv_f16 {
            Some(upload16(
                &q8_to_f16(&w.qkv_gate).ok_or("qkv_gate not Q8_0")?,
            )?)
        } else {
            None
        };
        let out_wf16 = if out_f16 {
            Some(upload16(&q8_to_f16(&w.out).ok_or("ssm_out not Q8_0")?)?)
        } else {
            None
        };
        // The repacked layout is a placement-time permute of the same bytes, so
        // it takes the place of the packed upload rather than adding to it.
        let repack = repack && !transcode;
        // Q6_K takes the wave-26 product record when that kernel exists: it is
        // the same decode with the scale multiply hoisted into the repack, so
        // the values do not move; only the row stride grows (+23%).
        let q6p2 = repack && q6rp2_on() && matvec_q6rp2.is_some();
        let pick = |t: &crate::tensor::Qt| -> Option<(Vec<u8>, bool)> {
            if !repack {
                return None;
            }
            if q6p2 && t.ty() == GgmlType::Q6_K {
                if let Some(b) = q6_repack2(t) {
                    return Some((b, true));
                }
            }
            repack_for(t).map(|b| (b, false))
        };
        let qkv_rp_bytes = pick(&w.qkv_gate);
        let out_rp_bytes = pick(&w.out);
        // The layout is only a permute if the kernel for that kind exists;
        // otherwise refuse rather than decode repacked bytes as packed ones.
        for (b, kind) in [(&qkv_rp_bytes, qkv_kind), (&out_rp_bytes, out_kind)] {
            if b.is_some() && rp_fn(kind).is_none() {
                return Err(format!("CUDA repack kernel missing for kind {kind}"));
            }
        }
        let qkv_rp = qkv_rp_bytes.is_some();
        let out_rp = out_rp_bytes.is_some();
        // The +23% product record has to earn its VRAM: if the device refuses
        // the allocation, fall back to the plain repack (same values, same
        // decoded output, 210-byte stride) rather than failing the block.
        let mut qkv_rp2 = false;
        let mut out_rp2 = false;
        let qkv_w = if qkv_f16 {
            dummy_w()?
        } else if let Some((b, is2)) = qkv_rp_bytes.as_ref() {
            match upload(b) {
                Ok(s) => {
                    qkv_rp2 = *is2;
                    s
                }
                Err(e) if *is2 => {
                    let fb = repack_for(&w.qkv_gate).ok_or_else(|| e.clone())?;
                    upload(&fb).map_err(|_| e)?
                }
                Err(e) => return Err(e),
            }
        } else {
            upload(w.qkv_gate.data())?
        };
        let out_w = if out_f16 {
            dummy_w()?
        } else if let Some((b, is2)) = out_rp_bytes.as_ref() {
            match upload(b) {
                Ok(s) => {
                    out_rp2 = *is2;
                    s
                }
                Err(e) if *is2 => {
                    let fb = repack_for(&w.out).ok_or_else(|| e.clone())?;
                    upload(&fb).map_err(|_| e)?
                }
                Err(e) => return Err(e),
            }
        } else {
            upload(w.out.data())?
        };
        // The beta/alpha projection rides the same decode path as the others;
        // a type it does not cover leaves the CPU matvec in charge.
        let ba_kind = kind_of(w.beta_alpha.ty()).unwrap_or(-1);
        let ba_rows = w.beta_alpha.rows();
        let ba_f16 = transcode && ba_kind == 3;
        if ba_f16 && beta_f16.is_none() {
            return Err("CUDA transcode kernel spile_delta_beta_f16 missing".into());
        }
        let (ba_w, ba_wf16, ba_s, ba_row_bytes) = if ba_kind >= 0 {
            let mut s = vec![0f32; 2 * v];
            s[..v].copy_from_slice(&w.a);
            s[v..].copy_from_slice(&w.dt_bias);
            let bwf16 = if ba_f16 {
                Some(upload16(
                    &q8_to_f16(&w.beta_alpha).ok_or("beta_alpha not Q8_0")?,
                )?)
            } else {
                None
            };
            let bw = if ba_f16 {
                None
            } else {
                Some(upload(w.beta_alpha.data())?)
            };
            (
                bw,
                bwf16,
                Some(
                    stream
                        .clone_htod(&s)
                        .map_err(|e| format!("CUDA params: {e}"))?,
                ),
                (w.beta_alpha.data().len() / ba_rows) as i64,
            )
        } else {
            (None, None, None, 0)
        };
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
        // SAFETY: the buffers are only ever written through `copy_from_slice`
        // before a copy is enqueued; the driver never sees uninitialised host
        // words because `as_mut_slice` waits for the previous copy first.
        // Plain flags, not WRITECOMBINED: WC writes are not ordered against the
        // driver's DMA read without a fence, and a stale activation word would
        // make replay diverge from the direct path.
        let x_host = crate::cuda_common::pinned_f32(ctx, c.hidden)?;
        // SAFETY: same contract for the readback side.
        let y_host = crate::cuda_common::pinned_f32(ctx, c.hidden)?;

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

        let mut me = Self {
            stream,
            matvec,
            matvec_k,
            matvec_q8s,
            matvec_q8s_pad,
            matvec_q8_lb,
            matvec_q8_r2,
            matvec_f16,
            stage_mode,
            transcode,
            matvec_q8rp,
            matvec_q6rp,
            matvec_q6rp2,
            matvec_q5rp,
            qkv_rp,
            out_rp,
            qkv_rp2,
            out_rp2,
            beta,
            beta_k,
            beta_f16,
            conv,
            update,
            gate,
            update_gate,
            update_split,
            gate2,
            split_tiles,
            qkv_w,
            out_w,
            qkv_wf16,
            out_wf16,
            ba_w,
            ba_wf16,
            ba_s,
            ba_row_bytes,
            ba_kind,
            x,
            proj,
            params,
            history,
            qkv,
            state,
            value,
            factors,
            y,
            x_host,
            y_host,
            ctx: ctx.clone(),
            graph: None,
            matvec_nt,
            matvec_rp_nt,
            matvec_t4,
            matvec_gemm,
            matvec_gemm_q6,
            matvec_gemm_q5,
            // The weight-stationary projection is the default; SPILE_DELTA_GEMM=0
            // keeps the four-token arm so one binary can measure both.
            gemm_on: std::env::var("SPILE_DELTA_GEMM").map_or(true, |v| v != "0"),
            beta_nt,
            conv_nt,
            update_gate_nt,
            chunk: None,
            chunk_off: false,
            hidden: c.hidden,
            d,
            k,
            v,
            t,
            conv_dim: channels,
            qkv_rows,
            out_rows,
            qkv_row_bytes: if qkv_rp2 {
                ((c.hidden / 256) * 258) as i64
            } else {
                (w.qkv_gate.data().len() / qkv_rows) as i64
            },
            out_row_bytes: if out_rp2 {
                (((v * d) / 256) * 258) as i64
            } else {
                (w.out.data().len() / out_rows) as i64
            },
            qkv_kind,
            out_kind,
            eps: c.eps,
            failed: false,
        };
        me.graph = me.build_graph();
        Ok(me)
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
        let mut hs = HostSplit::new();
        self.prepare_inputs(w, x)?;
        hs.charge(hostprof::PREPARE);
        if let Some(g) = &self.graph {
            g.launch().map_err(|e| format!("CUDA graph launch: {e}"))?;
        } else {
            self.launch_factors()?;
            self.stage_proj()?;
            self.stage_conv()?;
            self.stage_delta()?;
            self.stage_out()?;
        }
        hs.charge(hostprof::LAUNCH);
        let y = self.readback();
        hs.charge(hostprof::READBACK);
        hostprof::tick();
        y
    }

    /// Chunked prefill: `n` token rows of one delta block in a single pass.
    ///
    /// The per-token path pays the whole chain -- pinned upload, `n` graph
    /// replays, `n` readbacks -- for every row, and at chunk 256 that overhead
    /// (0.22 ms of the 0.37 ms a layer-token costs) is larger than the kernels
    /// it encloses (0.13 ms). Only the conv, the delta rule and the gate depend
    /// on the recurrent state, so the two projections -- which are half the
    /// device time -- can run over a whole block of rows at once.
    ///
    /// [`CHUNK_TOKENS`] rows per launch: one upload, four launches, one
    /// readback per sub-batch, then the same per-token chain for a tail that is
    /// not a whole sub-batch. Every kernel is the single-token kernel's body
    /// over the same indices (see `cuda_delta.cu`), so a chunk produces the
    /// rows the token loop would, bit for bit.
    ///
    /// `None` on any CUDA error or a non-finite row, exactly like
    /// [`run`](Self::run): the caller treats it as "fall back to the CPU".
    pub fn run_chunk(&mut self, w: &LinearAttn, x: &[f32], n: usize) -> Option<Vec<f32>> {
        if self.failed || n == 0 || x.len() != n * self.hidden {
            return None;
        }
        if n == 1 || !self.chunk_ready() {
            if !CHUNK_REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!(
                    "CUDA DeltaNet chunk off: n={n} conv_nt={} update_gate_nt={} proj={:?} \
                     out={:?} beta={:?} scratch_off={}",
                    self.conv_nt.is_some(),
                    self.update_gate_nt.is_some(),
                    self.chunk_mv(false).err(),
                    self.chunk_mv(true).err(),
                    self.beta_nt.iter().map(Option::is_some).collect::<Vec<_>>(),
                    self.chunk_off,
                );
            }
            return self.run(w, x);
        }
        // A driver-level panic must not take the generation loop down with it.
        let attempt =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.attempt_chunk(w, x, n)));
        match attempt {
            Ok(Ok(y)) => Some(y),
            Ok(Err(e)) => {
                eprintln!("CUDA DeltaNet chunk failed: {e}");
                self.failed = true;
                None
            }
            Err(_) => {
                eprintln!("CUDA DeltaNet chunk panicked");
                self.failed = true;
                None
            }
        }
    }

    /// Whether this block can run a prefill chunk in one pass: every kernel the
    /// chunked chain needs is in the image and covers this block's placement.
    pub fn chunk_ready(&self) -> bool {
        if self.chunk_off || self.conv_nt.is_none() || self.update_gate_nt.is_none() {
            return false;
        }
        if self.chunk_mv(false).is_err() || self.chunk_mv(true).is_err() {
            return false;
        }
        // The beta/alpha pair is a kernel unless the projection type has no
        // decode (then the per-token CPU matvec stays in charge and the chunked
        // path computes it per row) or the fp16 transcode arm is on.
        !(self.ba_w.is_none() && self.ba_wf16.is_some())
            && (self.ba_w.is_none()
                || usize::try_from(self.ba_kind)
                    .ok()
                    .and_then(|k| self.beta_nt.get(k))
                    .is_some_and(Option::is_some))
    }

    /// The projection kernel the chunked path uses: the record layout the
    /// per-token path chose at placement (repack, or the packed kind), with the
    /// token on `grid.y`. The row-staged Q8_0 arms are the one thing it does not
    /// cover -- they are a single-row shape tweak -- and the fp16 transcode arm
    /// keeps the per-token chain.
    fn chunk_mv(&self, out: bool) -> Result<CudaFunction, String> {
        let (_, cols, _, kind) = self.matvec_shape(out);
        if self.transcode && kind == 3 {
            return Err(
                "chunked prefill keeps the fp16 transcode arm on the per-token chain".into(),
            );
        }
        let rp = if out { self.out_rp } else { self.qkv_rp };
        let rp2 = if out { self.out_rp2 } else { self.qkv_rp2 };
        let picked = if rp && kind == 4 {
            if rp2 {
                self.matvec_rp_nt[2].clone()
            } else {
                self.matvec_rp_nt[1].clone()
            }
        } else if rp && kind == 3 {
            self.matvec_rp_nt[0].clone()
        } else if rp && kind == 5 {
            self.matvec_rp_nt[3].clone()
        } else {
            usize::try_from(kind)
                .ok()
                .and_then(|k| self.matvec_nt.get(k).cloned())
                .flatten()
        };
        let _ = cols;
        picked.ok_or_else(|| format!("no chunked projection kernel for kind {kind}"))
    }

    fn attempt_chunk(&mut self, w: &LinearAttn, x: &[f32], n: usize) -> Result<Vec<f32>, String> {
        if !CHUNK_REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "CUDA DeltaNet chunk on: n={n} sub={CHUNK_TOKENS} kinds={}/{} t4={:?} gemm={}",
                self.qkv_kind,
                self.out_kind,
                self.matvec_t4
                    .iter()
                    .map(Option::is_some)
                    .collect::<Vec<_>>(),
                self.matvec_gemm.is_some() && self.gemm_on,
            );
        }
        if self.chunk.is_none() {
            match self.alloc_chunk() {
                Ok(c) => self.chunk = Some(c),
                // The scratch is ~2 MB a layer and sits outside the placement
                // budget, so a full device may refuse it. That is a slow
                // prefill, not a failure: put the block back on the per-token
                // chain for good.
                Err(e) => {
                    eprintln!("CUDA DeltaNet chunk scratch off ({e}); per-token chain");
                    self.chunk_off = true;
                    let mut out = Vec::with_capacity(n * self.hidden);
                    for j in 0..n {
                        let row = &x[j * self.hidden..(j + 1) * self.hidden];
                        out.extend_from_slice(&self.attempt(w, row)?);
                    }
                    return Ok(out);
                }
            }
        }
        let mut out = Vec::with_capacity(n * self.hidden);
        let mut done = 0;
        let rows = chunk_rows();
        while done + rows <= n {
            let xs = &x[done * self.hidden..(done + rows) * self.hidden];
            self.chunk_step(w, xs, &mut out)?;
            done += rows;
        }
        // A tail shorter than a sub-batch runs the per-token chain, which is the
        // same kernels token for token.
        while done < n {
            let y = self.attempt(w, &x[done * self.hidden..(done + 1) * self.hidden])?;
            out.extend_from_slice(&y);
            done += 1;
        }
        Ok(out)
    }

    /// The scratch one sub-batch needs, sized by [`chunk_rows`].
    fn alloc_chunk(&self) -> Result<ChunkScratch, String> {
        let n = chunk_rows();
        let z = |len: usize| {
            self.stream
                .alloc_zeros::<f32>(len)
                .map_err(|e| format!("CUDA chunk buffer: {e}"))
        };
        Ok(ChunkScratch {
            x: z(n * self.hidden)?,
            proj: z(n * self.qkv_rows)?,
            qkv: z(n * self.conv_dim)?,
            value: z(n * self.v * self.d)?,
            y: z(n * self.hidden)?,
            factors: z(n * 2 * self.v)?,
            rows: n,
            x_host: crate::cuda_common::pinned_f32(&self.ctx, n * self.hidden)?,
            y_host: crate::cuda_common::pinned_f32(&self.ctx, n * self.hidden)?,
        })
    }

    /// One sub-batch: upload the rows, then the four kernels in order, then the
    /// rows out. `factors` is per token, so it is one launch of the beta/alpha
    /// kernel (`grid.y` = token) or, when the checkpoint's projection type has
    /// no device decode, one CPU matvec per row as before.
    fn chunk_step(&mut self, w: &LinearAttn, xs: &[f32], out: &mut Vec<f32>) -> Result<(), String> {
        let m = self.chunk.as_ref().ok_or("no chunk scratch")?.rows;
        let stream = self.stream.clone();
        let hidden = self.hidden;
        // SPILE_DELTA_HOST: drain after each stage so the line says which kernel
        // the sub-batch actually spends its time in.
        let prof = hostprof::on();
        let mut at = std::time::Instant::now();
        macro_rules! mark {
            ($slot:expr) => {
                if prof {
                    let _ = stream.synchronize();
                    chunkprof::add($slot, at);
                    at = std::time::Instant::now();
                }
            };
        }
        {
            let chunk = self.chunk.as_mut().ok_or("no chunk scratch")?;
            chunk
                .x_host
                .as_mut_slice()
                .map_err(|e| format!("CUDA chunk staging: {e}"))?
                .copy_from_slice(xs);
            stream
                .memcpy_htod(&chunk.x_host, &mut chunk.x)
                .map_err(|e| format!("CUDA chunk upload: {e}"))?;
        }
        // 0. beta/alpha per row.
        mark!(chunkprof::UPLOAD);
        if let Some(k) = usize::try_from(self.ba_kind)
            .ok()
            .and_then(|k| self.beta_nt.get(k).cloned())
            .flatten()
            .filter(|_| self.ba_w.is_some())
        {
            let bw = self.ba_w.as_ref().ok_or("no beta_alpha weights")?;
            let bs = self.ba_s.as_ref().ok_or("no a/dt_bias")?;
            let v = self.v;
            let cfg = LaunchConfig {
                grid_dim: (v as u32, m as u32, 1),
                block_dim: (BETA_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            let (cols, rb, kind, vv) = (hidden as i32, self.ba_row_bytes, self.ba_kind, v as i32);
            let chunk = self.chunk.as_mut().ok_or("no chunk scratch")?;
            let mut launch = stream.launch_builder(&k);
            launch
                .arg(bw)
                .arg(&chunk.x)
                .arg(bs)
                .arg(&mut chunk.factors)
                .arg(&cols)
                .arg(&rb)
                .arg(&kind)
                .arg(&vv);
            // SAFETY: `v` blocks per token, `2 * v` factor slots a row, and the
            // weight buffer holds `2 * v` rows of `ba_row_bytes`.
            unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        } else if self.ba_w.is_none() {
            // No device decode for that projection: the per-token CPU matvec.
            let v = self.v;
            let mut ba = vec![0.0f32; m * 2 * v];
            for tok in 0..m {
                let row = &xs[tok * hidden..(tok + 1) * hidden];
                let f = &mut ba[tok * 2 * v..(tok + 1) * 2 * v];
                w.beta_alpha.matvec(row, &mut f[..v * 2]);
                for h in 0..v {
                    f[h] = 1. / (1. + (-f[h]).exp());
                    let z = f[v + h] + w.dt_bias[h];
                    f[v + h] = (w.a[h] * if z > 20. { z } else { z.exp().ln_1p() }).exp();
                }
            }
            let chunk = self.chunk.as_mut().ok_or("no chunk scratch")?;
            stream
                .memcpy_htod(&ba, &mut chunk.factors)
                .map_err(|e| format!("CUDA chunk upload: {e}"))?;
        }
        // 1. the input projection over the sub-batch.
        mark!(chunkprof::FACTORS);
        self.launch_mv_nt(false, m)?;
        // 2. the conv over the sub-batch, in order.
        mark!(chunkprof::PROJ);
        {
            let (d, k, t, eps) = (self.d, self.k, self.t, self.eps);
            let f = self.conv_nt.clone().ok_or("no chunked conv kernel")?;
            let cfg = LaunchConfig {
                grid_dim: ((2 * k + self.v) as u32, 1, 1),
                block_dim: (d as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let (dd, kk, tt, cc) = (d as i32, k as i32, t as i32, self.conv_dim as i32);
            let n = m as i32;
            let (pstride, qstride) = (self.qkv_rows as i32, self.conv_dim as i32);
            let chunk = self.chunk.as_mut().ok_or("no chunk scratch")?;
            let mut launch = stream.launch_builder(&f);
            launch
                .arg(&chunk.proj)
                .arg(&self.params)
                .arg(&mut self.history)
                .arg(&mut chunk.qkv)
                .arg(&dd)
                .arg(&kk)
                .arg(&tt)
                .arg(&cc)
                .arg(&eps)
                .arg(&n)
                .arg(&pstride)
                .arg(&qstride);
            // SAFETY: one block per D-wide slice of [q|k|v], the same geometry
            // the per-token conv uses, with `n` rows of `pstride`/`qstride`.
            unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        }
        // 3. the delta rule + the gated norm over the sub-batch, in order.
        mark!(chunkprof::CONV);
        {
            let (d, k, v, t, eps) = (self.d, self.k, self.v, self.t, self.eps);
            let f = self
                .update_gate_nt
                .clone()
                .ok_or("no chunked delta kernel")?;
            let cfg = LaunchConfig {
                grid_dim: (v as u32, 1, 1),
                block_dim: (FUSED_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            let (dd, kk, vv, cc, tt) =
                (d as i32, k as i32, v as i32, self.conv_dim as i32, t as i32);
            let (n, fstride) = (m as i32, (2 * v) as i32);
            let (qstride, pstride, ostride) =
                (self.conv_dim as i32, self.qkv_rows as i32, (v * d) as i32);
            let chunk = self.chunk.as_mut().ok_or("no chunk scratch")?;
            let mut launch = stream.launch_builder(&f);
            launch
                .arg(&chunk.qkv)
                .arg(&mut self.state)
                .arg(&chunk.factors)
                .arg(&chunk.proj)
                .arg(&self.params)
                .arg(&mut chunk.value)
                .arg(&dd)
                .arg(&kk)
                .arg(&vv)
                .arg(&cc)
                .arg(&tt)
                .arg(&eps)
                .arg(&n)
                .arg(&qstride)
                .arg(&pstride)
                .arg(&ostride)
                .arg(&fstride);
            // SAFETY: one block per value head, the fused launch's geometry and
            // expression, over `n` rows of the sub-batch.
            unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        }
        // 4. the output projection over the sub-batch.
        mark!(chunkprof::DELTA);
        self.launch_mv_nt(true, m)?;
        // 5. the rows out, one copy and one sync for the sub-batch.
        mark!(chunkprof::OUT);
        {
            let chunk = self.chunk.as_mut().ok_or("no chunk scratch")?;
            stream
                .memcpy_dtoh(&chunk.y, &mut chunk.y_host)
                .map_err(|e| format!("CUDA chunk readback: {e}"))?;
            stream
                .synchronize()
                .map_err(|e| format!("CUDA chunk readback: {e}"))?;
            let host = chunk
                .y_host
                .as_slice()
                .map_err(|e| format!("CUDA chunk readback: {e}"))?;
            debug_assert_eq!(host.len(), m * hidden);
            if !host.iter().all(|v| v.is_finite()) {
                return Err("non-finite output".into());
            }
            out.extend_from_slice(host);
        }
        mark!(chunkprof::READ);
        let _ = at;
        chunkprof::tick(m as u64);
        Ok(())
    }

    /// One projection over the chunk scratch, `m` rows.
    fn launch_mv_nt(&mut self, out: bool, m: usize) -> Result<(), String> {
        let warps = (BLOCK / 32) as usize;
        let (rows_total, cols, row_bytes, kind) = self.matvec_shape(out);
        let rp2 = if out { self.out_rp2 } else { self.qkv_rp2 };
        // Four tokens per weight row when the projection is one of the repacked
        // records: the record's traffic is what a layer-token spends its time on
        // here (254 of 353 us), and it divides by four.
        let rp = if out { self.out_rp } else { self.qkv_rp };
        // Eight tokens against one decode of each weight record, and two weight
        // rows per warp so an activation load feeds two products: the record is
        // 26.7 MB against a 2 MB L2, and the per-token walk re-reads it for
        // every row. Only the repacked Q8_0 record, a cols that is a whole
        // number of 256-value pairs (the pair stride the bit-identity rests
        // on), a sub-batch that is whole groups of `GEMM_TOKENS` and a row
        // count that is whole warp tiles.
        if self.gemm_on
            && rp
            && cols.is_multiple_of(256)
            && m.is_multiple_of(GEMM_TOKENS)
            && rows_total.is_multiple_of(warps * GEMM_ROWS)
        {
            // One weight-stationary arm per record kind the chunked prefill
            // actually sees: Q8_0 (ssm_out) and Q6_K (the qkv projection, which
            // is Q6_K in the checkpoint). Before the Q6_K arm existed the qkv
            // gate above only matched `kind == 3`, so the tall projection fell
            // through to the per-token `q6rp_nt` walk and re-read 20.6 MB of
            // record for every row of the sub-batch (242 us a layer-token).
            let (arm, arm_name) = match kind {
                3 => (self.matvec_gemm.clone(), "q8rp_g8r2"),
                4 => (self.matvec_gemm_q6.clone(), "q6rp_g8r2"),
                5 => (self.matvec_gemm_q5.clone(), "q5rp_g8r2"),
                _ => (None, ""),
            };
            if let Some(f) = arm {
                if !GEMM_REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!(
                        "CUDA DeltaNet proj arm: gemm {arm_name} m={m} rows={rows_total} \
                         cols={cols} kind={kind} rp={rp} rp2={rp2} row_bytes={row_bytes} \
                         out={out}"
                    );
                }
                return self.launch_gemm(f, out, m, cols, row_bytes);
            }
        }
        let t4 = if rp && m.is_multiple_of(4) {
            match (kind, rp2) {
                (4, true) => self.matvec_t4[0].clone(),
                (4, false) => self.matvec_t4[1].clone(),
                (3, _) => self.matvec_t4[2].clone(),
                _ => None,
            }
        } else {
            None
        };
        let (f, per_block) = match t4 {
            Some(f) => (f, 4),
            None => (self.chunk_mv(out)?, 1),
        };
        if !PROJ_REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "CUDA DeltaNet proj arm: {} m={m} rows={rows_total} cols={cols} kind={kind} \
                 rp={rp} rp2={rp2} gemm_on={} block={BLOCK} warps={warps}",
                if per_block == 4 { "rp_t4" } else { "rp_nt" },
                self.gemm_on,
            );
        }
        let cfg = LaunchConfig {
            grid_dim: (
                rows_total.div_ceil(warps).min(MAX_GRID as usize) as u32,
                (m / per_block) as u32,
                1,
            ),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let (cols_i, rows_i) = (cols as i32, rows_total as i32);
        let stream = self.stream.clone();
        let chunk = self.chunk.as_mut().ok_or("no chunk scratch")?;
        let (w, x, y) = if out {
            (&self.out_w, &chunk.value, &mut chunk.y)
        } else {
            (&self.qkv_w, &chunk.x, &mut chunk.proj)
        };
        let mut launch = stream.launch_builder(&f);
        launch
            .arg(w)
            .arg(x)
            .arg(y)
            .arg(&cols_i)
            .arg(&row_bytes)
            .arg(&kind)
            .arg(&rows_i);
        // SAFETY: the same signature and record stride as the per-token
        // projection, with `m` rows in `grid.y` and one row per block-warp.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        Ok(())
    }

    /// One launch of the weight-stationary projection over `m` rows of the
    /// sub-batch (a whole number of [`GEMM_TOKENS`] groups): `grid.x` walks the
    /// weight rows in warp tiles of [`GEMM_ROWS`], `grid.y` is the token group
    /// and every block decodes each record once, folding it against the
    /// accumulators it keeps in registers.
    fn launch_gemm(
        &mut self,
        f: CudaFunction,
        out: bool,
        m: usize,
        cols: usize,
        row_bytes: i64,
    ) -> Result<(), String> {
        let (rows_total, _, _, _) = self.matvec_shape(out);
        // Geometry measured on the 3050 (`bench_proj_kernel`, kernel-only, 16
        // tokens): the tall qkv projection drops 66.6 -> 57.7 us/token with 512
        // threads and four blocks per warp tile (grid.x x4, the kernel's own
        // `r0 += gridDim.x * span` stride covers the rows), while the square-ish
        // ssm_out loses 20.6 -> 25.9 and keeps 256. Both are launch geometry
        // only: the row map, the chunk walk and every add stay the same, so the
        // output is bit-identical by construction.
        let (block, split) = if rows_total >= 4 * cols && rows_total % 32 == 0 {
            (512u32, 4usize)
        } else {
            (BLOCK, 1)
        };
        let warps = (block / 32) as usize;
        let cfg = LaunchConfig {
            grid_dim: (
                (rows_total / (warps * GEMM_ROWS) * split).min(MAX_GRID as usize) as u32,
                (m / GEMM_TOKENS) as u32,
                1,
            ),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        self.launch_proj_cfg(f, out, cols, row_bytes, cfg)
    }

    /// One launch of a projection kernel with an explicit launch geometry, the
    /// arguments bound exactly as [`Self::launch_gemm`] binds them. Split out so
    /// the kernel-only bench can sweep block size and row tiling without a
    /// second copy of the argument list.
    fn launch_proj_cfg(
        &mut self,
        f: CudaFunction,
        out: bool,
        cols: usize,
        row_bytes: i64,
        cfg: LaunchConfig,
    ) -> Result<(), String> {
        let (rows_total, _, _, kind) = self.matvec_shape(out);
        let (cols_i, rows_i) = (cols as i32, rows_total as i32);
        let stream = self.stream.clone();
        let chunk = self.chunk.as_mut().ok_or("no chunk scratch")?;
        let (w, x, y) = if out {
            (&self.out_w, &chunk.value, &mut chunk.y)
        } else {
            (&self.qkv_w, &chunk.x, &mut chunk.proj)
        };
        let mut launch = stream.launch_builder(&f);
        launch
            .arg(w)
            .arg(x)
            .arg(y)
            .arg(&cols_i)
            .arg(&row_bytes)
            .arg(&kind)
            .arg(&rows_i);
        // SAFETY: the projection's own weight buffer and record stride, the
        // sub-batch's x and out scratch (`GEMM_TOKENS` rows of `cols`), one row
        // per block-warp.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        Ok(())
    }

    /// Capture the per-token launch chain once, after the buffers exist, and
    /// keep the graph for every later token. All five launches are device-only
    /// (the activation and factors arrive before replay, the row leaves after
    /// it), which is what makes the capture legal. Any failure leaves `graph`
    /// `None` and the direct path in charge; it is reported once per process.
    fn build_graph(&mut self) -> Option<CudaGraph> {
        use cudarc::driver::sys::{CUgraphInstantiate_flags as Flags, CUstreamCaptureMode as Mode};
        let stream = self.stream.clone();
        let fail = |what: String| {
            if !GRAPH_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("CUDA DeltaNet graph capture off ({what}); direct launches");
            }
            None
        };
        // The stream must be idle before capture; this also drains the weight
        // uploads from `new`.
        if let Err(e) = stream.synchronize() {
            return fail(format!("sync: {e}"));
        }
        if let Err(e) = stream.begin_capture(Mode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) {
            return fail(format!("begin: {e}"));
        }
        let built = self
            .launch_factors()
            .and_then(|()| self.stage_proj())
            .and_then(|()| self.stage_conv())
            .and_then(|()| self.stage_delta())
            .and_then(|()| self.stage_out());
        if let Err(e) = built {
            // A failed launch invalidates the capture; ending it releases the
            // stream either way so later direct launches still work.
            let _ = stream.end_capture(Flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
            return fail(format!("chain: {e}"));
        }
        match stream.end_capture(Flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH) {
            Ok(Some(graph)) => match graph.upload() {
                Ok(()) => Some(graph),
                Err(e) => fail(format!("upload: {e}")),
            },
            Ok(None) => fail("empty graph".into()),
            Err(e) => fail(format!("end: {e}")),
        }
    }

    /// 3+4. The delta rule and the gated norm: one fused launch (one block per
    /// value head) when the module carries it, else the two split kernels.
    fn stage_delta(&mut self) -> Result<(), String> {
        if self.split_tiles > 0 && self.update_split.is_some() && self.gate2.is_some() {
            return self.stage_delta_split();
        }
        if self.update_gate.is_some() {
            self.stage_update_gate()
        } else {
            self.stage_update()?;
            self.stage_gate()
        }
    }

    /// Push everything that must cross the bus per token: the activation
    /// through the pinned staging buffer, plus the CPU-computed factors when
    /// the beta/alpha projection has no device decode. Both are outside the
    /// captured chain (a capture may not contain a pageable copy).
    fn prepare_inputs(&mut self, w: &LinearAttn, x: &[f32]) -> Result<(), String> {
        {
            let dst = self
                .x_host
                .as_mut_slice()
                .map_err(|e| format!("CUDA pinned x: {e}"))?;
            dst.copy_from_slice(x);
        }
        self.stream
            .memcpy_htod(&self.x_host, &mut self.x)
            .map_err(|e| format!("CUDA upload: {e}"))?;

        if self.ba_w.is_some() || self.ba_wf16.is_some() {
            return Ok(());
        }
        // The beta/alpha factors are a 2V x hidden matvec plus a sigmoid and a
        // softplus per head. On the CPU that matvec cost more per token than
        // every kernel below put together (6.4 ms of a 7.5 ms block at the real
        // shape), so it normally runs as one small kernel over the decode path.
        // A projection type the decode cannot express keeps this fallback.
        let v = self.v;
        let mut ba = vec![0.; 2 * v];
        w.beta_alpha.matvec(x, &mut ba);
        for h in 0..v {
            ba[h] = 1. / (1. + (-ba[h]).exp());
            let z = ba[v + h] + w.dt_bias[h];
            ba[v + h] = (w.a[h] * if z > 20. { z } else { z.exp().ln_1p() }).exp();
        }
        self.stream
            .memcpy_htod(&ba, &mut self.factors)
            .map_err(|e| format!("CUDA upload: {e}"))?;
        Ok(())
    }

    /// Push the activation and the per-token beta/alpha factors down to the
    /// device. Test-only: the runtime path splits the same work into
    /// `prepare_inputs` + `launch_factors` so the graph can own the launches.
    #[cfg(test)]
    fn upload(&mut self, w: &LinearAttn, x: &[f32]) -> Result<(), String> {
        self.prepare_inputs(w, x)?;
        self.launch_factors()
    }

    /// The per-token factors kernel, when the beta/alpha projection is
    /// device-resident. Otherwise `prepare_inputs` already uploaded them.
    fn launch_factors(&mut self) -> Result<(), String> {
        let v = self.v;
        if self.ba_wf16.is_some() {
            return self.launch_factors_f16();
        }
        let Some(bw) = self.ba_w.as_ref() else {
            return Ok(());
        };
        let Some(bs) = self.ba_s.as_ref() else {
            return Ok(());
        };
        let cfg = LaunchConfig {
            grid_dim: (v as u32, 1, 1),
            block_dim: (BETA_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let (cols, row_bytes, kind, vv) = (
            self.hidden as i32,
            self.ba_row_bytes,
            self.ba_kind,
            v as i32,
        );
        let f = pick(&self.beta_k, self.ba_kind, &self.beta);
        let stream = self.stream.clone();
        let mut launch = stream.launch_builder(f);
        launch
            .arg(bw)
            .arg(&self.x)
            .arg(bs)
            .arg(&mut self.factors)
            .arg(&cols)
            .arg(&row_bytes)
            .arg(&kind)
            .arg(&vv);
        // SAFETY: one block per head, 2*V rows in the buffer, and the
        // factors slice holds both the beta and the decay halves.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        Ok(())
    }

    /// The per-token beta/alpha factors over the fp16 default projection. Same
    /// launch shape as `launch_factors`; `row_bytes` is one fp16 per element.
    fn launch_factors_f16(&mut self) -> Result<(), String> {
        let v = self.v;
        let Some(bw) = self.ba_wf16.as_ref() else {
            return Ok(());
        };
        let Some(bs) = self.ba_s.as_ref() else {
            return Ok(());
        };
        let f = self
            .beta_f16
            .as_ref()
            .ok_or("CUDA symbol spile_delta_beta_f16")?;
        let cfg = LaunchConfig {
            grid_dim: (v as u32, 1, 1),
            block_dim: (BETA_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let (cols, row_bytes, kind, vv) =
            (self.hidden as i32, (self.hidden as i64) * 2, 1i32, v as i32);
        let stream = self.stream.clone();
        let mut launch = stream.launch_builder(f);
        launch
            .arg(bw)
            .arg(&self.x)
            .arg(bs)
            .arg(&mut self.factors)
            .arg(&cols)
            .arg(&row_bytes)
            .arg(&kind)
            .arg(&vv);
        // SAFETY: one block per head, 2*V rows in the fp16 buffer, factors
        // holds both halves; the buffer is rows*cols fp16 values.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        Ok(())
    }

    /// Step 1, `proj = qkv_gate @ x`, byte-addressed like `cuda.rs`. The
    /// KIND-specific instantiation is picked once here, so the row loop has no
    /// branch on the quant kind at all.
    fn stage_proj(&mut self) -> Result<(), String> {
        self.launch_matvec(false, false)
    }

    /// The generic (runtime-kind) projection, kept for the bench's before/after
    /// and as the reference the specialized kernel is checked against.
    #[cfg(test)]
    fn stage_proj_generic(&mut self) -> Result<(), String> {
        self.launch_matvec(false, true)
    }

    /// `qkv_gate @ x` into `proj`, or `ssm_out @ value` into `y` when `out`.
    /// `generic` forces the runtime-kind kernel.
    fn launch_matvec(&mut self, out: bool, generic: bool) -> Result<(), String> {
        self.launch_matvec_block(out, generic, BLOCK)
    }

    /// (rows, cols, row bytes, kind) of the projection `out` selects.
    fn matvec_shape(&self, out: bool) -> (usize, usize, i64, i32) {
        if out {
            (
                self.out_rows,
                self.v * self.d,
                self.out_row_bytes,
                self.out_kind,
            )
        } else {
            (
                self.qkv_rows,
                self.hidden,
                self.qkv_row_bytes,
                self.qkv_kind,
            )
        }
    }

    /// Rows per block the staged Q8_0 kernel may take at this shape, or `None`
    /// to keep the byte-addressed kernel. Three conditions:
    /// - a row must be a whole number of uint4 groups (so `r0 * row_bytes`
    ///   stays 16-byte aligned, the only width this kernel ever casts to);
    /// - `rows * ROWS` must fit the 48 KiB default dynamic shared window;
    /// - the projection must be tall (`rows >= 4 * cols`). Staging pays for the
    ///   shared copy out of a wider load footprint and a re-read of the
    ///   re-read of the activation per row, which at the real shapes only the tall qkv
    ///   projection (12288x2048) recovers; the square-ish ssm_out (2048x4096)
    ///   measured 1.2-1.4x SLOWER staged (289.7/337.6 us vs 236.1 us byte on
    ///   the 3050), so it keeps the byte kernel.
    ///
    /// The solo 5060 A/B (`bench_stage_ab_solo`, 3 reversed rounds) does not
    /// reproduce even the tall-shape gain: byte 231.1/163.4/264.1 us vs stage8
    /// 233.0/274.7/233.1 us, i.e. no arm wins consistently. Nothing here should
    /// be read as "staging pays at 12288x2048" until a machine shows it.
    fn staged_rows(&self, row_bytes: i64, rows: usize, cols: usize) -> Option<usize> {
        const LIMIT: usize = 48 * 1024;
        let rb = usize::try_from(row_bytes).ok()?;
        if rb == 0 || rb % 16 != 0 || rows < 4 * cols {
            return None;
        }
        let fits = |r: usize| r * rb <= LIMIT;
        match self.stage_mode {
            0 => None,
            4 | 8 | 16 => {
                let r = self.stage_mode as usize;
                fits(r).then_some(r)
            }
            // Unset or unparsable: 8 rows per block, measured best on the 3050
            // at the real qkv shape (651.1 us byte -> 451.0 us). 16 needs
            // 34816 B of shared, halves the resident blocks and measured
            // 823.6 us, so the deepest fitting size is NOT the default.
            // `SPILE_DELTA_STAGE` overrides.
            _ => [8usize, 4].into_iter().find(|r| fits(*r)),
        }
    }

    /// The row-staged Q8_0 launch: one block stages `staged` rows into shared
    /// with uint4 loads, then each warp decodes its row out of shared with the
    /// same accumulation order as the byte kernel. `pad` widens the shared row
    /// stride; no production path passes a non-zero pad (see
    /// `launch_matvec_staged_pad`).
    fn launch_matvec_staged(&mut self, out: bool, staged: usize) -> Result<(), String> {
        self.launch_matvec_staged_pad(out, staged, 0)
    }

    /// Same, with `pad` extra bytes of shared row stride. Both real strides are
    /// multiples of 512 B, so at pad 0 every row of a block starts on the same
    /// 128-byte phase and the block's warps contend on the same banks; a 16-byte
    /// pad staggers them by four banks. The bytes read are unchanged, so the
    /// result stays bit-identical to the byte kernel.
    ///
    /// Measured negative on the solo 5060 at the real qkv shape: stage8p16 ran
    /// 251 us (median of 3 reversed rounds) against stage8's 233 us and byte's
    /// 231 us, and was neutral on `out` (189-194 vs 191-192 us). A 16-byte pad
    /// does not move the projection, so the shared bank phase is not what bounds
    /// it. The arm is kept only as the probe a deeper pad sweep would start
    /// from; nothing selects it.
    fn launch_matvec_staged_pad(
        &mut self,
        out: bool,
        staged: usize,
        pad: usize,
    ) -> Result<(), String> {
        let f = if pad == 0 {
            let idx = match staged {
                4 => 0,
                8 => 1,
                16 => 2,
                _ => return Err(format!("no staged kernel for {staged} rows")),
            };
            self.matvec_q8s[idx]
                .clone()
                .ok_or_else(|| format!("CUDA symbol spile_delta_matvec_q8s{staged}"))?
        } else {
            let idx = match staged {
                4 => 0,
                8 => 1,
                _ => return Err(format!("no padded staged kernel for {staged} rows")),
            };
            self.matvec_q8s_pad[idx]
                .clone()
                .ok_or_else(|| format!("CUDA symbol spile_delta_matvec_q8s{staged}p{pad}"))?
        };
        let (rows_total, cols, row_bytes, kind) = self.matvec_shape(out);
        let cfg = LaunchConfig {
            grid_dim: (
                rows_total.div_ceil(staged).min(MAX_GRID as usize) as u32,
                1,
                1,
            ),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: (staged * (row_bytes as usize + pad)) as u32,
        };
        let (cols, rows) = (cols as i32, rows_total as i32);
        let stream = self.stream.clone();
        let (w, out_buf, x) = if out {
            (&self.out_w, &mut self.y, &self.value)
        } else {
            (&self.qkv_w, &mut self.proj, &self.x)
        };
        let mut launch = stream.launch_builder(&f);
        launch
            .arg(w)
            .arg(x)
            .arg(out_buf)
            .arg(&cols)
            .arg(&row_bytes)
            .arg(&kind)
            .arg(&rows);
        // SAFETY: the same signature and buffers as the byte kernel, plus a
        // shared window sized from the same row_bytes the copy walks.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        Ok(())
    }

    /// Same launch with an explicit block size, so the bench can sweep the
    /// warps-per-block mapping (each warp still owns one row).
    fn launch_matvec_block(&mut self, out: bool, generic: bool, block: u32) -> Result<(), String> {
        let warps = (block / 32) as usize;
        let (rows_total, cols, row_bytes, kind) = self.matvec_shape(out);
        // The fp16 arm reads its own buffer and its own row stride; it never
        // goes through the packed/staged kernels.
        if !generic && self.transcode && kind == 3 {
            let has = if out {
                self.out_wf16.is_some()
            } else {
                self.qkv_wf16.is_some()
            };
            if has {
                return self.launch_matvec_f16(out, rows_total, cols, block);
            }
        }
        // The repacked layout needs its own kernel (different addressing, same
        // sum); the packed/staged paths below never see those buffers.
        if !generic && if out { self.out_rp } else { self.qkv_rp } {
            return self.launch_matvec_rp(out, block);
        }
        // Q8_0 rows that are 16-byte aligned take the staged kernel; every
        // other kind and shape keeps the byte-addressed one.
        if !generic && kind == 3 {
            if let Some(staged) = self.staged_rows(row_bytes, rows_total, cols) {
                return self.launch_matvec_staged(out, staged);
            }
        }
        // Chosen once per launch: the row loop itself has no kind in it.
        let f = if generic {
            &self.matvec
        } else {
            pick(&self.matvec_k, kind, &self.matvec)
        };
        let cfg = LaunchConfig {
            grid_dim: (
                rows_total.div_ceil(warps).min(MAX_GRID as usize) as u32,
                1,
                1,
            ),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (cols, rows) = (cols as i32, rows_total as i32);
        let stream = self.stream.clone();
        // The weight buffer and the output buffer are distinct fields, but both
        // are borrowed here, so take the raw pair the launch needs.
        let (w, out_buf, x) = if out {
            (&self.out_w, &mut self.y, &self.value)
        } else {
            (&self.qkv_w, &mut self.proj, &self.x)
        };
        let mut launch = stream.launch_builder(f);
        launch
            .arg(w)
            .arg(x)
            .arg(out_buf)
            .arg(&cols)
            .arg(&row_bytes)
            .arg(&kind)
            .arg(&rows);
        // SAFETY: grid, block and every argument match the kernel signature and
        // the buffers were sized from the same shapes.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        Ok(())
    }

    /// `proj`/`y` over the fp16 weight copy: same warp-per-row geometry and the
    /// same launch slots as the byte kernel, but `row_bytes = cols * 2` and the
    /// `kind` operand is ignored by the kernel.
    fn launch_matvec_f16(
        &mut self,
        out: bool,
        rows_total: usize,
        cols: usize,
        block: u32,
    ) -> Result<(), String> {
        let warps = (block / 32) as usize;
        let f = self
            .matvec_f16
            .clone()
            .ok_or("CUDA symbol spile_delta_matvec_f16")?;
        let cfg = LaunchConfig {
            grid_dim: (
                rows_total.div_ceil(warps).min(MAX_GRID as usize) as u32,
                1,
                1,
            ),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (cols_i, rows_i, row_bytes) = (cols as i32, rows_total as i32, (cols * 2) as i64);
        let kind = 1i32;
        let stream = self.stream.clone();
        let (w, out_buf, x) = if out {
            let w = self.out_wf16.as_ref().ok_or("no fp16 ssm_out")?;
            (w, &mut self.y, &self.value)
        } else {
            let w = self.qkv_wf16.as_ref().ok_or("no fp16 qkv_gate")?;
            (w, &mut self.proj, &self.x)
        };
        let mut launch = stream.launch_builder(&f);
        launch
            .arg(w)
            .arg(x)
            .arg(out_buf)
            .arg(&cols_i)
            .arg(&row_bytes)
            .arg(&kind)
            .arg(&rows_i);
        // SAFETY: grid, block and arguments match spile_delta_matvec_f16; the
        // buffer holds rows*cols fp16 values.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        Ok(())
    }

    /// The repacked projection: same launch signature as the byte kernel,
    /// `row_bytes` is the packed stride (every repack is the same byte count),
    /// and the weight buffer holds the transposed records [`q8_repack`],
    /// [`q6_repack`] or [`q5_repack`] build for the projection's quant kind.
    fn launch_matvec_rp(&mut self, out: bool, block: u32) -> Result<(), String> {
        let warps = (block / 32) as usize;
        let (rows_total, cols, row_bytes, kind) = self.matvec_shape(out);
        let f = match kind {
            3 => self.matvec_q8rp.clone(),
            4 if if out { self.out_rp2 } else { self.qkv_rp2 } => self.matvec_q6rp2.clone(),
            4 => self.matvec_q6rp.clone(),
            5 => self.matvec_q5rp.clone(),
            k => return Err(format!("no repack kernel for kind {k}")),
        }
        .ok_or_else(|| format!("CUDA symbol spile_delta_matvec_rp for kind {kind}"))?;
        let cfg = LaunchConfig {
            grid_dim: (
                rows_total.div_ceil(warps).min(MAX_GRID as usize) as u32,
                1,
                1,
            ),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let kind_i = kind;
        let (cols_i, rows_i) = (cols as i32, rows_total as i32);
        let stream = self.stream.clone();
        let (w, out_buf, x) = if out {
            (&self.out_w, &mut self.y, &self.value)
        } else {
            (&self.qkv_w, &mut self.proj, &self.x)
        };
        let mut launch = stream.launch_builder(&f);
        launch
            .arg(w)
            .arg(x)
            .arg(out_buf)
            .arg(&cols_i)
            .arg(&row_bytes)
            .arg(&kind_i)
            .arg(&rows_i);
        // SAFETY: grid, block and arguments match the repacked kernel for this
        // kind; the buffer holds rows * row_bytes repacked bytes.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        Ok(())
    }

    /// The occupancy/mapping probes: `arm` selects the symbol, `grid` overrides
    /// the launch geometry (a persistent grid is `min(rows/warps, sMs*blocks)`,
    /// which the row-stride loop already supports). All arms share the byte
    /// kernel's body except `r2`, whose per-row arithmetic is unchanged too, so
    /// every arm is expected to write bit-identical output.
    #[allow(dead_code)] // bench-only entry point (`bench_occ_ab_solo`)
    fn launch_matvec_probe(
        &mut self,
        out: bool,
        arm: &str,
        grid: Option<u32>,
    ) -> Result<(), String> {
        let (rows_total, cols, row_bytes, kind) = self.matvec_shape(out);
        if kind != 3 {
            return Err(format!(
                "probe arms are Q8_0 only, this shape is kind {kind}"
            ));
        }
        let (f, rows_per_warp) = match arm {
            "byte" => (pick(&self.matvec_k, 3, &self.matvec).clone(), 1usize),
            "r2" => (
                self.matvec_q8_r2
                    .clone()
                    .ok_or_else(|| "CUDA symbol spile_delta_matvec_q8r2".to_string())?,
                2,
            ),
            other => {
                let mb: u32 = other
                    .strip_prefix("mb")
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| format!("unknown probe arm {other}"))?;
                let idx = match mb {
                    2 => 0,
                    3 => 1,
                    4 => 2,
                    6 => 3,
                    8 => 4,
                    _ => return Err(format!("no launch-bounds probe for minBlocks {mb}")),
                };
                (
                    self.matvec_q8_lb[idx]
                        .clone()
                        .ok_or_else(|| format!("CUDA symbol spile_delta_matvec_q8mb{mb}"))?,
                    1,
                )
            }
        };
        let warps = (BLOCK / 32) as usize;
        let g = grid.unwrap_or_else(|| {
            (rows_total
                .div_ceil(warps * rows_per_warp)
                .min(MAX_GRID as usize)) as u32
        });
        let cfg = LaunchConfig {
            grid_dim: (g, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let (cols, rows) = (cols as i32, rows_total as i32);
        let stream = self.stream.clone();
        let (w, out_buf, x) = if out {
            (&self.out_w, &mut self.y, &self.value)
        } else {
            (&self.qkv_w, &mut self.proj, &self.x)
        };
        let mut launch = stream.launch_builder(&f);
        launch
            .arg(w)
            .arg(x)
            .arg(out_buf)
            .arg(&cols)
            .arg(&row_bytes)
            .arg(&kind)
            .arg(&rows);
        // SAFETY: same signature and buffers as the byte kernel; the grid only
        // changes how many blocks share the row stride loop.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        Ok(())
    }

    /// 2. Causal conv + SiLU + L2 norm of q/k, shifting the history in place.
    fn stage_conv(&mut self) -> Result<(), String> {
        let (d, k, v, t, eps) = (self.d, self.k, self.v, self.t, self.eps);
        let stream = self.stream.clone();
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
        Ok(())
    }

    /// 3. The delta rule over the resident state.
    fn stage_update(&mut self) -> Result<(), String> {
        let (d, k, v) = (self.d, self.k, self.v);
        let stream = self.stream.clone();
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
        Ok(())
    }

    /// 3+4 fused: the delta rule and the gated norm in one launch, one block per
    /// value head, so the head-wide RMS never needs a separate kernel.
    fn stage_update_gate(&mut self) -> Result<(), String> {
        let (d, k, v, t, eps) = (self.d, self.k, self.v, self.t, self.eps);
        let stream = self.stream.clone();
        let f = self
            .update_gate
            .as_ref()
            .ok_or("no fused update+gate kernel")?;
        let cfg = LaunchConfig {
            grid_dim: (v as u32, 1, 1),
            block_dim: (FUSED_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let (dd, kk, vv, cc, tt) = (d as i32, k as i32, v as i32, self.conv_dim as i32, t as i32);
        let mut launch = stream.launch_builder(f);
        launch
            .arg(&self.qkv)
            .arg(&mut self.state)
            .arg(&self.factors)
            .arg(&self.proj)
            .arg(&self.params)
            .arg(&mut self.value)
            .arg(&dd)
            .arg(&kk)
            .arg(&vv)
            .arg(&cc)
            .arg(&tt)
            .arg(&eps);
        // SAFETY: one block per value head, `d` threads' worth of rows handled by
        // `FUSED_BLOCK / 32` warps, and `d <= 256` so the shared row buffer holds
        // the whole head; the buffers were sized from the same shapes.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        Ok(())
    }

    /// The split rule + the gate as two launches. Numerically identical to
    /// `stage_update_gate`: each block owns whole state rows and keeps the
    /// fused kernel's per-row expression and shuffle tree, and `spile_delta_
    /// gate2` is the fused kernel's tail over the same `FUSED_BLOCK` lanes.
    fn stage_delta_split(&mut self) -> Result<(), String> {
        self.stage_update_split()?;
        self.stage_gate2()
    }

    /// One block per (head, row tile): `grid.y = V`, `grid.x = tiles`.
    fn stage_update_split(&mut self) -> Result<(), String> {
        let (d, k, v) = (self.d, self.k, self.v);
        let stream = self.stream.clone();
        let f = self.update_split.as_ref().ok_or("no split update kernel")?;
        let tiles = self.split_tiles.min(d as u32).max(1);
        let cfg = LaunchConfig {
            grid_dim: (tiles, v as u32, 1),
            block_dim: (SPLIT_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let (dd, kk, vv, gg) = (d as i32, k as i32, v as i32, tiles as i32);
        let mut launch = stream.launch_builder(f);
        launch
            .arg(&self.qkv)
            .arg(&mut self.state)
            .arg(&self.factors)
            .arg(&mut self.value)
            .arg(&dd)
            .arg(&kk)
            .arg(&vv)
            .arg(&gg);
        // SAFETY: `tiles` x `V` blocks, each covering `ceil(D/tiles)` whole rows
        // of its own head's `D x D` state slab; every readout is one element of
        // `value` (`V * D` floats), and key/q/v are the conv outputs.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        Ok(())
    }

    /// The gated norm over the rule's readout, in place in `value`.
    fn stage_gate2(&mut self) -> Result<(), String> {
        let (d, v, t, eps) = (self.d, self.v, self.t, self.eps);
        let stream = self.stream.clone();
        let f = self.gate2.as_ref().ok_or("no gate kernel")?;
        let cfg = LaunchConfig {
            grid_dim: (v as u32, 1, 1),
            block_dim: (FUSED_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let (dd, cc, tt) = (d as i32, self.conv_dim as i32, t as i32);
        let mut launch = stream.launch_builder(f);
        launch
            .arg(&mut self.value)
            .arg(&self.proj)
            .arg(&self.params)
            .arg(&dd)
            .arg(&cc)
            .arg(&tt)
            .arg(&eps);
        // SAFETY: one block per value head, `FUSED_BLOCK` threads, and `d <= 256`
        // so a head's readout slice is inside `value`; `proj` carries the gate
        // input in its `conv_dim ..` tail, as the fused kernel reads it.
        unsafe { launch.launch(cfg) }.map_err(|e| format!("CUDA launch: {e}"))?;
        Ok(())
    }

    /// 4. Gated RMS norm per value head, in place.
    fn stage_gate(&mut self) -> Result<(), String> {
        let (d, v, t, eps) = (self.d, self.v, self.t, self.eps);
        let stream = self.stream.clone();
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
        Ok(())
    }

    /// 5. `y = ssm_out @ value`, through the Q8_0 specialization.
    fn stage_out(&mut self) -> Result<(), String> {
        self.launch_matvec(true, false)
    }

    /// Copy the two device-resident sequence buffers to the host.
    ///
    /// This is what a prefix snapshot needs from a GPU-placed block, and it is
    /// constant-size: the conv window and the delta state are both shaped by
    /// the model alone, so the capture does not grow with the sequence. `Err`
    /// only on a driver failure; the caller treats that as "no snapshot".
    pub fn export_state(&self) -> Result<CudaDeltaState, String> {
        // `clone_dtoh` is the async copy with no sync of its own, so the
        // stream is drained before the host buffers are handed out.
        let history = self
            .stream
            .clone_dtoh(&self.history)
            .map_err(|e| format!("CUDA state export: {e}"))?;
        let state = self
            .stream
            .clone_dtoh(&self.state)
            .map_err(|e| format!("CUDA state export: {e}"))?;
        self.stream
            .synchronize()
            .map_err(|e| format!("CUDA state export: {e}"))?;
        Ok(CudaDeltaState { history, state })
    }

    /// Put an [`export_state`](Self::export_state) capture back into this
    /// block's device buffers.
    ///
    /// `Ok(false)` when the capture came from a block of another shape, so a
    /// caller can treat it as "not mine" instead of as a fault; `Err` only on
    /// a driver failure. Weights are untouched: a capture is only meaningful in
    /// the placement and shape it was taken from.
    pub fn import_state(&mut self, s: &CudaDeltaState) -> Result<bool, String> {
        if s.history.len() != self.history.len() || s.state.len() != self.state.len() {
            return Ok(false);
        }
        self.stream
            .memcpy_htod(&s.history, &mut self.history)
            .map_err(|e| format!("CUDA state import: {e}"))?;
        self.stream
            .memcpy_htod(&s.state, &mut self.state)
            .map_err(|e| format!("CUDA state import: {e}"))?;
        // The next token's kernels must not read these buffers mid-copy.
        self.stream
            .synchronize()
            .map_err(|e| format!("CUDA state import: {e}"))?;
        Ok(true)
    }

    /// Pull the block's output row back through the pinned staging buffer and
    /// reject a non-finite one.
    fn readback(&mut self) -> Result<Vec<f32>, String> {
        let hidden = self.hidden;
        self.stream
            .memcpy_dtoh(&self.y, &mut self.y_host)
            .map_err(|e| format!("CUDA readback: {e}"))?;
        // cudarc only records the pinned buffer's staging event while it is
        // managing stream synchronization; `disable_event_tracking` (needed for
        // the capture) turns that off, and `as_slice` would then hand back the
        // previous token's row. Sync the stream explicitly instead: this is the
        // one host sync per token, and it makes the staging event moot.
        self.stream
            .synchronize()
            .map_err(|e| format!("CUDA readback: {e}"))?;
        let y = self
            .y_host
            .as_slice()
            .map_err(|e| format!("CUDA readback: {e}"))?;
        debug_assert_eq!(y.len(), hidden);
        if y.iter().all(|v| v.is_finite()) {
            Ok(y.to_vec())
        } else {
            Err("non-finite output".into())
        }
    }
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

    /// A chunk of rows is the token loop's rows, bit for bit: the chunked path
    /// batches the two projections and the beta/alpha pair and runs the conv and
    /// the rule over the sub-batch inside one kernel, so this is the check that
    /// none of that re-launching moved a float -- same output bits, and the same
    /// conv window and delta state after the chunk. The row count is not a
    /// multiple of the sub-batch, so the tail path runs too.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn chunk_matches_token_loop_bits() {
        for width in [2, 128] {
            let mut c = cfg();
            c.ssm_state = width;
            c.ssm_inner = 4 * width;
            let mut w = weights(&c);
            w.norm = vec![0.7; width];
            let rows = w.conv1d.rows();
            w.conv1d = qt(rows, 4, &[0.1, -0.2, 0.3, 1.0].repeat(rows));
            let mut stepwise = CudaDelta::new(&c, &w, 512 << 20).unwrap();
            let mut chunked = CudaDelta::new(&c, &w, 512 << 20).unwrap();
            assert!(chunked.chunk_ready(), "{width}: chunked kernels missing");
            let n = CHUNK_TOKENS + 9;
            let mut x = vec![0.0f32; n * c.hidden];
            for i in 0..n {
                for j in 0..c.hidden {
                    x[i * c.hidden + j] = (((i * 7 + j * 3) as f32) * 0.37).sin();
                }
            }
            let mut expect = Vec::new();
            for i in 0..n {
                let row = &x[i * c.hidden..(i + 1) * c.hidden];
                expect.extend_from_slice(&stepwise.run(&w, row).unwrap());
            }
            let got = chunked.run_chunk(&w, &x, n).unwrap();
            assert_eq!(expect.len(), got.len());
            for (k, (a, b)) in expect.iter().zip(&got).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{width}: row element {k}: {a} vs {b}"
                );
            }
            let (s1, s2) = (
                stepwise.export_state().unwrap(),
                chunked.export_state().unwrap(),
            );
            assert_eq!(s1.history, s2.history, "{width}: conv history");
            assert_eq!(s1.state, s2.state, "{width}: delta state");
            println!("CUDA DeltaNet chunk {width}: {n} rows bit-identical");
        }
    }

    /// Q8_0 rows with a fixed 1.0 scale, so the values stay in range (the
    /// repack tests' `kpacked` leaves the scale bytes random for this type).
    fn q8one(rows: usize, cols: usize, seed: u32) -> Qt {
        let mut s = seed;
        let mut b = vec![0u8; rows * (cols / 32) * 34];
        for blk in b.as_chunks_mut::<34>().0 {
            blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
            for x in &mut blk[2..] {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                *x = (s >> 24) as u8;
            }
        }
        Qt::from_parts(GgmlType::Q8_0, rows, cols, b).unwrap()
    }

    /// The four-tokens-per-row projection is the one-token kernel four times
    /// over: the repacked record is decoded once per row and each token's dot
    /// keeps its own four slots and shuffle tree. This runs both over the same
    /// Q8_0 weights -- the checkpoint's record -- and asks for the same bits.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn q8rp_t4_bits_match_one_token() {
        let mut c = cfg();
        c.hidden = 256;
        c.ssm_state = 64;
        c.ssm_dt_rank = 4;
        c.ssm_inner = 256;
        let mut w = weights(&c);
        w.norm = vec![1.0; c.ssm_state];
        let rows = w.qkv_gate.rows();
        w.qkv_gate = q8one(rows, c.hidden, 7);
        w.out = q8one(c.hidden, w.out.cols(), 11);
        w.beta_alpha = q8one(w.beta_alpha.rows(), c.hidden, 13);
        let mut stepwise = CudaDelta::new(&c, &w, 512 << 20).unwrap();
        let mut chunked = CudaDelta::new(&c, &w, 512 << 20).unwrap();
        assert!(chunked.chunk_ready(), "chunked kernels missing");
        assert!(
            chunked.matvec_t4[2].is_some() && chunked.qkv_rp,
            "the chunked path is not on the q6rp four-token kernel: rp={} rp2={} t4={:?} kind={}",
            chunked.qkv_rp,
            chunked.qkv_rp2,
            chunked
                .matvec_t4
                .iter()
                .map(Option::is_some)
                .collect::<Vec<_>>(),
            chunked.qkv_kind,
        );
        let n = CHUNK_TOKENS;
        let mut x = vec![0.0f32; n * c.hidden];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (((i * 37) as f32) * 0.011).sin();
        }
        let mut expect = Vec::new();
        for i in 0..n {
            let row = &x[i * c.hidden..(i + 1) * c.hidden];
            expect.extend_from_slice(&stepwise.run(&w, row).unwrap());
        }
        let got = chunked.run_chunk(&w, &x, n).unwrap();
        for (k, (a, b)) in expect.iter().zip(&got).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "row element {k}: {a} vs {b}");
        }
        let (s1, s2) = (
            stepwise.export_state().unwrap(),
            chunked.export_state().unwrap(),
        );
        assert_eq!(s1.history, s2.history, "conv history");
        assert_eq!(s1.state, s2.state, "delta state");
        println!("CUDA DeltaNet q8rp t4: {n} rows bit-identical");
    }

    /// The weight-stationary projection (`q8rp_g8r2`): one decode of a record
    /// against eight sub-batch rows, two records per warp. Three ways of the
    /// same weights must agree bit for bit -- the per-token chain, the
    /// four-token arm (`SPILE_DELTA_GEMM=0`) and this one -- which is what says
    /// the grouped kernel re-associated nothing while it collapsed the record's
    /// traffic and shared each activation load across two rows.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn q8rp_gemm_bits_match_one_token() {
        let mut c = cfg();
        c.hidden = 256;
        c.ssm_state = 64;
        c.ssm_dt_rank = 4;
        c.ssm_inner = 256;
        let mut w = weights(&c);
        w.norm = vec![1.0; c.ssm_state];
        let rows = w.qkv_gate.rows();
        w.qkv_gate = q8one(rows, c.hidden, 7);
        w.out = q8one(c.hidden, w.out.cols(), 11);
        w.beta_alpha = q8one(w.beta_alpha.rows(), c.hidden, 13);
        let mut stepwise = CudaDelta::new(&c, &w, 512 << 20).unwrap();
        let mut chunked = CudaDelta::new(&c, &w, 512 << 20).unwrap();
        assert!(chunked.chunk_ready(), "chunked kernels missing");
        assert!(
            chunked.matvec_gemm.is_some() && chunked.qkv_rp && chunked.gemm_on,
            "the chunked path is not on the weight-stationary Q8_0 kernel: rp={} gemm={:?} on={} kind={}",
            chunked.qkv_rp,
            chunked.matvec_gemm.is_some(),
            chunked.gemm_on,
            chunked.qkv_kind,
        );
        // The four-token arm over the same weights, as the control the sixteen
        // must match.
        let mut grouped = CudaDelta::new(&c, &w, 512 << 20).unwrap();
        grouped.gemm_on = false;
        let n = CHUNK_TOKENS;
        let mut x = vec![0.0f32; n * c.hidden];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (((i * 37) as f32) * 0.011).sin();
        }
        let mut expect = Vec::new();
        for i in 0..n {
            let row = &x[i * c.hidden..(i + 1) * c.hidden];
            expect.extend_from_slice(&stepwise.run(&w, row).unwrap());
        }
        let got = chunked.run_chunk(&w, &x, n).unwrap();
        let t4 = grouped.run_chunk(&w, &x, n).unwrap();
        for (k, ((a, b), g)) in expect.iter().zip(&got).zip(&t4).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "gemm row element {k}: {a} vs {b}");
            assert_eq!(
                b.to_bits(),
                g.to_bits(),
                "gemm vs t4 element {k}: {b} vs {g}"
            );
        }
        let (s1, s2) = (
            stepwise.export_state().unwrap(),
            chunked.export_state().unwrap(),
        );
        assert_eq!(s1.history, s2.history, "conv history");
        assert_eq!(s1.state, s2.state, "delta state");
        println!("CUDA DeltaNet q8rp gemm: {n} rows bit-identical to the token loop and t4");
    }

    /// A/B of the two projection arms at the real delta shape (Q8_0 in, Q8_0
    /// out, 2048 wide), one sixteen-token chunk a pass: the four-token arm
    /// (`SPILE_DELTA_GEMM=0`) against the sixteen-token weight-stationary one.
    /// Alternating rounds, so a clock or thermal swing cannot pick the winner,
    /// and the two runs must agree bit for bit -- the bench is not allowed to
    /// be fast by being different.
    #[test]
    #[ignore = "perf bench, requires CUDA hardware"]
    fn bench_gemm_ab() {
        use std::time::Instant;
        let c = real_cfg();
        let w = real_weights(&c, GgmlType::Q8_0);
        let n = CHUNK_TOKENS;
        let xs: Vec<f32> = (0..n * c.hidden)
            .map(|i| (((i * 37) as f32) * 0.011).sin())
            .collect();
        let mut new = CudaDelta::new(&c, &w, 1 << 30).unwrap();
        let mut old = CudaDelta::new(&c, &w, 1 << 30).unwrap();
        old.gemm_on = false;
        assert!(
            new.matvec_gemm.is_some() && new.gemm_on && new.chunk_ready(),
            "gemm arm unavailable"
        );
        assert!(old.chunk_ready());
        let a = new.run_chunk(&w, &xs, n).unwrap();
        let b = old.run_chunk(&w, &xs, n).unwrap();
        assert_eq!(a.len(), b.len());
        for (k, (p, q)) in a.iter().zip(&b).enumerate() {
            assert_eq!(p.to_bits(), q.to_bits(), "arm mismatch at {k}: {p} vs {q}");
        }
        let iters = 20u32;
        let (mut tn, mut to) = (0.0f64, 0.0f64);
        for _ in 0..3 {
            new.stream.synchronize().unwrap();
            let t = Instant::now();
            for _ in 0..iters {
                let _ = new.run_chunk(&w, &xs, n).unwrap();
            }
            new.stream.synchronize().unwrap();
            tn += t.elapsed().as_secs_f64();
            old.stream.synchronize().unwrap();
            let t = Instant::now();
            for _ in 0..iters {
                let _ = old.run_chunk(&w, &xs, n).unwrap();
            }
            old.stream.synchronize().unwrap();
            to += t.elapsed().as_secs_f64();
        }
        let per = |s: f64| s * 1e6 / (3 * iters) as f64;
        println!(
            "chunk16: gemm8r2 {:7.1} us ({:5.1} us/layer-token) | t4 {:7.1} us ({:5.1} us/layer-token) | {:.2}x",
            per(tn),
            per(tn) / n as f64,
            per(to),
            per(to) / n as f64,
            per(to) / per(tn)
        );
    }

    /// Kernel-only timing of the projection at the real DeltaNet shapes: the
    /// launch geometry is swept (block size, how many blocks the row dimension
    /// is split into) and every arm is timed with the same `m = CHUNK_TOKENS`
    /// sub-batch the serving path uses, no e2e and no readback. The record
    /// traffic alone is timed through `spile_delta_read_probe` at the same
    /// geometry, so a launch's cost can be attributed to the bytes or to the
    /// decode/issue path above them.
    #[test]
    #[ignore = "perf bench, requires CUDA hardware"]
    fn bench_proj_kernel() {
        use std::time::Instant;
        let c = real_cfg();
        let w = real_weights(&c, GgmlType::Q8_0);
        let mut d = CudaDelta::new(&c, &w, 1 << 30).unwrap();
        let gemm = d.matvec_gemm.clone().expect("gemm arm");
        let c0 = d.alloc_chunk().expect("chunk scratch");
        d.chunk = Some(c0);
        let shared = crate::cuda_common::shared().unwrap();
        let (module, _) = crate::cuda_common::module_cached(
            SOURCE,
            &shared.ctx,
            shared.cc,
            &[],
            &crate::cuda_common::archs(shared.cc),
        )
        .unwrap();
        let probe = module.load_function("spile_delta_read_probe").unwrap();
        // What the serving path's `stage_proj` actually reaches, and what the
        // chunked path's arm selector reaches, at the same 16-token sub-batch:
        // the difference between these two lines is the wall.
        for (label, chunked) in [("stage_proj m=1/token", false), ("launch_mv_nt m=16", true)] {
            for _ in 0..3 {
                if chunked {
                    d.launch_mv_nt(false, CHUNK_TOKENS).unwrap();
                } else {
                    d.launch_matvec(false, false).unwrap();
                }
            }
            d.stream.synchronize().unwrap();
            let t0 = Instant::now();
            let reps = if chunked {
                20u32
            } else {
                20 * CHUNK_TOKENS as u32
            };
            for _ in 0..reps {
                if chunked {
                    d.launch_mv_nt(false, CHUNK_TOKENS).unwrap();
                } else {
                    d.launch_matvec(false, false).unwrap();
                }
            }
            d.stream.synchronize().unwrap();
            let tokens = if chunked {
                (reps * CHUNK_TOKENS as u32) as f64
            } else {
                reps as f64
            };
            println!(
                "  {label:22} {:8.1} us/token",
                t0.elapsed().as_secs_f64() * 1e6 / tokens
            );
        }
        let iters = 20u32;
        // The ROWS=1 arm at the qkv shape: half the live accumulators, twice the
        // blocks an SM can hold.
        if let Ok(f) = module.load_function("spile_delta_matvec_q8rp_g8r1") {
            let (rows, cols, rb, _) = d.matvec_shape(false);
            let ny = (CHUNK_TOKENS / GEMM_TOKENS) as u32;
            let bytes = rows as f64 * rb as f64 * ny as f64;
            for block in [128u32, 256, 512] {
                let warps = block / 32;
                for split in [1u32, 2, 4] {
                    let gx = (rows as u32) / warps * split;
                    let cfg = LaunchConfig {
                        grid_dim: (gx, ny, 1),
                        block_dim: (block, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    for _ in 0..3 {
                        d.launch_proj_cfg(f.clone(), false, cols, rb, cfg).unwrap();
                    }
                    d.stream.synchronize().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        d.launch_proj_cfg(f.clone(), false, cols, rb, cfg).unwrap();
                    }
                    d.stream.synchronize().unwrap();
                    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    println!(
                        "  g8r1 block {block:3} split {split} grid ({gx},{ny}) {us:8.1} us ({:6.1} us/tok, {:5.1} GB/s)",
                        us / CHUNK_TOKENS as f64,
                        bytes / us / 1e3
                    );
                }
            }
        }
        for out in [false, true] {
            let (rows, cols, rb, _) = d.matvec_shape(out);
            let ny = (CHUNK_TOKENS / GEMM_TOKENS) as u32;
            let bytes = rows as f64 * rb as f64 * ny as f64;
            println!(
                "== proj {} {rows}x{cols} rb={rb} ny={ny} traffic {:.1} MB/launch",
                if out { "out" } else { "qkv" },
                bytes / 1e6
            );
            for block in [128u32, 256, 512] {
                let warps = block / 32;
                let gx0 = (rows as u32) / (warps * GEMM_ROWS as u32);
                for split in [1u32, 2, 4] {
                    let cfg = LaunchConfig {
                        grid_dim: (gx0 * split, ny, 1),
                        block_dim: (block, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let run = |f: &CudaFunction, d: &mut CudaDelta| -> f64 {
                        for _ in 0..3 {
                            d.launch_proj_cfg(f.clone(), out, cols, rb, cfg).unwrap();
                        }
                        d.stream.synchronize().unwrap();
                        let t = Instant::now();
                        for _ in 0..iters {
                            d.launch_proj_cfg(f.clone(), out, cols, rb, cfg).unwrap();
                        }
                        d.stream.synchronize().unwrap();
                        t.elapsed().as_secs_f64() * 1e6 / iters as f64
                    };
                    let us = run(&gemm, &mut d);
                    let pr = run(&probe, &mut d);
                    println!(
                        "  block {block:3} split {split} grid ({},{ny}) gemm {us:8.1} us ({:6.1} us/tok, {:5.1} GB/s) | read {pr:8.1} us ({:5.1} GB/s)",
                        gx0 * split,
                        us / CHUNK_TOKENS as f64,
                        bytes / us / 1e3,
                        bytes / pr / 1e3
                    );
                }
            }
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

    /// The real checkpoint shape: hidden 2048, head width 128, 16 key heads, 32
    /// value heads, conv kernel 4, as in blk0/blk1 of the Qwen4 checkpoint.
    fn real_cfg() -> Qwen4Config {
        let mut c = cfg();
        c.hidden = 2048;
        c.ssm_state = 128;
        c.ssm_groups = 16;
        c.ssm_dt_rank = 32;
        c.ssm_inner = 4096;
        c
    }

    /// Packed weights at the real shape with the checkpoint's mixed types: a
    /// quantized `qkv_gate` projection (Q6_K or Q5_K) and a Q8_0 `ssm_out`.
    /// Scales are pinned to a normal (non-subnormal) f16 so the bench measures
    /// the same decode path real weights take, without NaN arithmetic.
    fn real_weights(c: &Qwen4Config, qkv_ty: GgmlType) -> LinearAttn {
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
                    GgmlType::Q5_K => {
                        blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
                        blk[2..4].copy_from_slice(&0x0000u16.to_le_bytes());
                        for v in &mut blk[4..16] {
                            *v %= 33;
                        }
                    }
                    _ => {}
                }
            }
            Qt::from_parts(ty, rows, cols, bytes).unwrap()
        }
        let d = c.ssm_state;
        let chans = (2 * c.ssm_groups + c.ssm_dt_rank) * d;
        let inner = c.ssm_dt_rank * d;
        LinearAttn {
            qkv_gate: packed(qkv_ty, chans + inner, c.hidden, 11),
            conv1d: qt(chans, c.ssm_conv, &[0.1, -0.2, 0.3, 1.0].repeat(chans)),
            a: (0..c.ssm_dt_rank).map(|i| -0.1 - i as f32 * 0.01).collect(),
            beta_alpha: qt(
                2 * c.ssm_dt_rank,
                c.hidden,
                &(0..2 * c.ssm_dt_rank * c.hidden)
                    .map(|i| ((i % 13) as f32 - 6.) * 0.01)
                    .collect::<Vec<_>>(),
            ),
            dt_bias: vec![0.1; c.ssm_dt_rank],
            norm: vec![0.7; d],
            out: packed(GgmlType::Q8_0, c.hidden, inner, 18),
        }
    }

    /// Q8_0 with a chosen fp16 scale and random int8 quants, so the transcode
    /// drift test can use a non-power-of-two scale; `real_weights`'s constant
    /// 0x2400 is a power of two and makes `d*q` exactly representable in fp16.
    fn q8_scale(rows: usize, cols: usize, seed: u32, scale: u16) -> Qt {
        fn lcg(seed: &mut u32) -> u32 {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *seed >> 24
        }
        let mut bytes = vec![0u8; rows * cols / 32 * 34];
        let mut s = seed;
        for b in bytes.iter_mut() {
            *b = lcg(&mut s) as u8;
        }
        for blk in bytes.as_chunks_mut::<34>().0 {
            blk[0..2].copy_from_slice(&scale.to_le_bytes());
        }
        Qt::from_parts(GgmlType::Q8_0, rows, cols, bytes).unwrap()
    }

    /// Evidence for the assembled-path gap (wave 13): split one real-shape
    /// block (Q8_0 `qkv_gate`, as the checkpoint stores it) into host wall,
    /// device-busy launch chain, per-stage cost and the launch count, so the
    /// stream/pinning change has a "before" number from the same box.
    #[test]
    #[ignore = "perf bench, requires CUDA hardware"]
    fn bench_host_vs_device() {
        use std::time::Instant;
        let c = real_cfg();
        let w = real_weights(&c, GgmlType::Q8_0);
        let x: Vec<f32> = (0..c.hidden)
            .map(|i| ((i % 17) as f32 - 8.) * 0.01)
            .collect();
        let mut gpu = CudaDelta::new(&c, &w, 1 << 30).unwrap();
        for _ in 0..5 {
            let _ = gpu.run(&w, &x).unwrap();
        }
        gpu.stream.synchronize().unwrap();
        let n = 20usize;
        let t = Instant::now();
        for _ in 0..n {
            let _ = gpu.run(&w, &x).unwrap();
        }
        let wall = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        // Same loop with the graph taken away: the direct-launch cost on this
        // box, for the on/off comparison.
        let saved = gpu.graph.take();
        let t = Instant::now();
        for _ in 0..n {
            let _ = gpu.run(&w, &x).unwrap();
        }
        let wall_direct = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        gpu.graph = saved;

        // Device busy and host enqueue cost of the four stage launches alone,
        // with the stream idle at the start of every window.
        let mut busy = 0f64;
        let mut enq = 0f64;
        let flags = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        for _ in 0..n {
            gpu.stream.synchronize().unwrap();
            let e0 = gpu.stream.context().new_event(flags).unwrap();
            e0.record(&gpu.stream).unwrap();
            let t = Instant::now();
            gpu.stage_proj().unwrap();
            gpu.stage_conv().unwrap();
            gpu.stage_delta().unwrap();
            gpu.stage_out().unwrap();
            enq += t.elapsed().as_secs_f64() * 1e6;
            let e1 = gpu.stream.context().new_event(flags).unwrap();
            e1.record(&gpu.stream).unwrap();
            busy += e0.elapsed_ms(&e1).unwrap() as f64 * 1e3;
        }
        busy /= n as f64;
        enq /= n as f64;

        let m = 30usize;
        macro_rules! stage {
            ($name:expr, $body:stmt) => {{
                gpu.stream.synchronize().unwrap();
                let t = Instant::now();
                for _ in 0..m {
                    $body
                }
                gpu.stream.synchronize().unwrap();
                let us = t.elapsed().as_secs_f64() * 1e6 / m as f64;
                println!("   {:<10} {us:8.1} us", $name);
            }};
        }
        let mut y = vec![0f32; c.hidden];
        println!("real shape Q8_0, one block per run():");
        stage!("upload", {
            let _ = gpu.upload(&w, &x);
        });
        stage!("proj", {
            let _ = gpu.stage_proj();
        });
        stage!("conv", {
            let _ = gpu.stage_conv();
        });
        stage!("upd+gate", {
            let _ = gpu.stage_delta();
        });
        stage!("out", {
            let _ = gpu.stage_out();
        });
        stage!("htod x", {
            let _ = gpu.stream.memcpy_htod(&x, &mut gpu.x);
        });
        stage!("dtoh y", {
            let _ = gpu.stream.memcpy_dtoh(&gpu.y, &mut y);
        });
        stage!("readback", {
            let _ = gpu.readback();
        });
        stage!("htod pin", {
            let _ = gpu.stream.memcpy_htod(&gpu.x_host, &mut gpu.x);
        });
        stage!("dtoh pin", {
            let _ = gpu.stream.memcpy_dtoh(&gpu.y, &mut gpu.y_host);
        });
        gpu.stream.synchronize().unwrap();
        if let Some(g) = gpu.graph.as_ref() {
            let t = Instant::now();
            for _ in 0..m {
                g.launch().unwrap();
            }
            gpu.stream.synchronize().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / m as f64;
            println!("   {:<10} {us:8.1} us", "graph");
        } else {
            println!("   graph      capture unavailable; direct launches");
        }
        println!(
            "   HOST wall {wall:8.1} us; 4-launch chain host {enq:8.1} us, device {busy:8.1} us"
        );
        println!("   HOST wall/block with graph off {wall_direct:8.1} us");
        println!(
            "   launches/block: 5 kernels (beta, proj, conv, upd+gate, out) + 2 copies; stream = created, copies pinned, graph {}",
            if gpu.graph.is_some() { "on" } else { "off" }
        );
    }

    /// The captured per-token chain must reproduce the direct-launch path
    /// **bit for bit** over a short sequence: `history` and `state` evolve, so
    /// a single-token check would not see a mis-ordered or dropped kernel.
    #[test]
    #[ignore = "requires CUDA hardware"]
    fn graph_bits_match_direct() {
        let c = real_cfg();
        let x: Vec<f32> = (0..c.hidden)
            .map(|i| ((i % 23) as f32 - 11.) * 0.017)
            .collect();
        for qkv_ty in [GgmlType::Q8_0, GgmlType::Q6_K] {
            let w = real_weights(&c, qkv_ty);
            let mut gpu = CudaDelta::new(&c, &w, 1 << 30).unwrap();
            let graph = gpu
                .graph
                .take()
                .expect("graph capture unavailable on this device");
            let direct: Vec<Vec<f32>> = (0..4).map(|_| gpu.run(&w, &x).unwrap()).collect();
            // Same starting recurrent state, same device bits.
            gpu.stream.memset_zeros(&mut gpu.history).unwrap();
            gpu.stream.memset_zeros(&mut gpu.state).unwrap();
            gpu.stream.synchronize().unwrap();
            // Sanity: the direct path must reproduce itself after the same
            // reset, otherwise the reset (not the graph) is the difference.
            let direct2: Vec<Vec<f32>> = (0..4).map(|_| gpu.run(&w, &x).unwrap()).collect();
            let dd = direct
                .iter()
                .flatten()
                .zip(direct2.iter().flatten())
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            println!("{qkv_ty:?}: direct rerun bits differing {dd}");
            println!(
                "   first {:?} rerun {:?}",
                &direct[0][..3],
                &direct2[0][..3]
            );
            gpu.stream.memset_zeros(&mut gpu.history).unwrap();
            gpu.stream.memset_zeros(&mut gpu.state).unwrap();
            gpu.stream.synchronize().unwrap();
            gpu.graph = Some(graph);
            let replayed: Vec<Vec<f32>> = (0..4).map(|_| gpu.run(&w, &x).unwrap()).collect();
            // A faulted chain leaves zeros behind and would compare bit-equal.
            assert!(
                direct.iter().flatten().any(|v| *v != 0.0),
                "{qkv_ty:?}: all-zero output, kernels did not run"
            );
            assert!(direct.iter().flatten().all(|v| v.is_finite()));
            let bad = direct
                .iter()
                .flatten()
                .zip(replayed.iter().flatten())
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            println!("{qkv_ty:?}: graph vs direct bits differing {bad}");
            assert_eq!(bad, 0, "{qkv_ty:?} graph replay is not bit-identical");
        }
    }

    /// The row-tiled split rule must reproduce the fused launch **bit for bit**.
    /// It is a re-mapping of the grid, not a new sum order: a state row's `p`
    /// and readout reduce over that row's own columns, and the gate kernel is
    /// the fused kernel's tail over the same thread count. Any drift here means
    /// the tile boundary moved an accumulator, which the delta tolerance tests
    /// would hide.
    #[test]
    #[ignore = "requires CUDA hardware"]
    fn split_rule_bits_match_fused() {
        let c = real_cfg();
        let w = real_weights(&c, GgmlType::Q8_0);
        let mut gpu = CudaDelta::new(&c, &w, 1 << 30).unwrap();
        let _ = gpu.graph.take();
        let (d, k, v, chans) = (gpu.d, gpu.k, gpu.v, gpu.conv_dim);
        let nq = gpu.proj.len() - chans;
        assert_eq!(nq, v * d);
        // Deterministic, non-degenerate inputs: the recurrent state, the conv
        // output the rule reads, and the per-head factors.
        let pat =
            |n: usize, m: f32| -> Vec<f32> { (0..n).map(|i| ((i % 19) as f32 - 9.) * m).collect() };
        let state0 = pat(v * d * d, 0.011);
        let qkv0 = pat(chans, 0.07);
        let fac0: Vec<f32> = (0..2 * v)
            .map(|i| {
                if i < v {
                    0.4 + i as f32 * 0.01
                } else {
                    0.9 - i as f32 * 0.001
                }
            })
            .collect();
        let gate0 = pat(v * d, 0.05);
        let set = |gpu: &mut CudaDelta, state: &[f32]| {
            gpu.stream.memcpy_htod(state, &mut gpu.state).unwrap();
            gpu.stream.memcpy_htod(&qkv0, &mut gpu.qkv).unwrap();
            gpu.stream.memcpy_htod(&fac0, &mut gpu.factors).unwrap();
        };
        // `proj`'s tail is the gate input (`proj[conv_dim + j]`, the fused
        // kernel's `proj[C + j]`); the head of it is the conv output and is not
        // read here. Written once: the gate only reads it.
        let mut proj0 = vec![0f32; gpu.proj.len()];
        proj0[chans..].copy_from_slice(&gate0);
        gpu.stream.memcpy_htod(&proj0, &mut gpu.proj).unwrap();
        let grab = |gpu: &mut CudaDelta| -> (Vec<f32>, Vec<f32>) {
            gpu.stream.synchronize().unwrap();
            let mut val = vec![0f32; v * d];
            let mut st = vec![0f32; v * d * d];
            gpu.stream.memcpy_dtoh(&gpu.value, &mut val).unwrap();
            gpu.stream.memcpy_dtoh(&gpu.state, &mut st).unwrap();
            gpu.stream.synchronize().unwrap();
            (val, st)
        };
        set(&mut gpu, &state0);
        gpu.stage_update_gate().unwrap();
        let (fused_val, fused_state) = grab(&mut gpu);
        assert!(
            fused_val.iter().all(|x| x.is_finite()) && fused_val.iter().any(|x| *x != 0.0),
            "fused launch produced no output; the comparison would be vacuous"
        );
        for tiles in [1u32, 3, 8, 16, 32] {
            set(&mut gpu, &state0);
            gpu.split_tiles = tiles;
            gpu.stage_delta_split().unwrap();
            let (val, st) = grab(&mut gpu);
            let bad_val = val
                .iter()
                .zip(&fused_val)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let bad_st = st
                .iter()
                .zip(&fused_state)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!("tiles {tiles:2}: value bits differing {bad_val}, state {bad_st}");
            assert_eq!(
                bad_val, 0,
                "tiles {tiles}: split readout is not bit-identical"
            );
            assert_eq!(bad_st, 0, "tiles {tiles}: split state is not bit-identical");
        }
        let _ = (d, k);
    }

    /// upd+gate occupancy A/B at the real shape: the fused launch (one block per
    /// value head, ~1 block per SM walking D rows) against the row-tiled split.
    /// Both are bit-identical, so this is a pure time measurement.
    #[test]
    #[ignore = "requires CUDA hardware"]
    fn bench_split_tiles() {
        use std::time::Instant;
        let c = real_cfg();
        let w = real_weights(&c, GgmlType::Q8_0);
        let x: Vec<f32> = (0..c.hidden)
            .map(|i| ((i % 17) as f32 - 8.) * 0.01)
            .collect();
        let mut gpu = CudaDelta::new(&c, &w, 1 << 30).unwrap();
        let _ = gpu.graph.take();
        for _ in 0..5 {
            let _ = gpu.run(&w, &x).unwrap();
        }
        gpu.stream.synchronize().unwrap();
        let m = 30usize;
        macro_rules! arm {
            ($name:expr, $body:stmt) => {{
                gpu.stream.synchronize().unwrap();
                let t = Instant::now();
                for _ in 0..m {
                    $body
                }
                gpu.stream.synchronize().unwrap();
                let us = t.elapsed().as_secs_f64() * 1e6 / m as f64;
                println!("   {:<14} {us:7.1} us/block", $name);
            }};
        }
        println!(
            "upd+gate at real shape (d {}, k {}, v {}), {} launches per arm:",
            gpu.d, gpu.k, gpu.v, m
        );
        arm!("fused", {
            let _ = gpu.stage_update_gate();
        });
        arm!("split gate only", {
            let _ = gpu.stage_gate2();
        });
        for tiles in [2u32, 4, 8, 16] {
            gpu.split_tiles = tiles;
            arm!(format!("split tiles={tiles}"), {
                let _ = gpu.stage_delta_split();
            });
        }
    }

    /// A prefix snapshot of a GPU-placed block must survive the round trip
    /// through the host buffers **bit for bit**: run, capture, run further,
    /// restore, run the same tokens again. Anything the export misses shows up
    /// as a diverging output row, so this is the gate for device-state
    /// snapshots (snapshot_state used to return `None` for such layers).
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn state_roundtrip_bits() {
        let c = real_cfg();
        let x: Vec<f32> = (0..c.hidden)
            .map(|i| ((i % 29) as f32 - 14.) * 0.013)
            .collect();
        let w = real_weights(&c, GgmlType::Q8_0);
        let mut gpu = CudaDelta::new(&c, &w, 1 << 30).unwrap();

        let head: Vec<Vec<f32>> = (0..3).map(|_| gpu.run(&w, &x).unwrap()).collect();
        let t0 = std::time::Instant::now();
        let snap_a = gpu.export_state().unwrap();
        let export_us = t0.elapsed().as_secs_f64() * 1e6;
        println!(
            "snapshot: {} floats ({} KiB) per layer, export {export_us:.0} us",
            snap_a.history.len() + snap_a.state.len(),
            snap_a.len_bytes() / 1024
        );
        assert_eq!(snap_a.history.len(), gpu.history.len());
        assert_eq!(snap_a.state.len(), gpu.state.len());

        let tail: Vec<Vec<f32>> = (0..3).map(|_| gpu.run(&w, &x).unwrap()).collect();
        let snap_b = gpu.export_state().unwrap();
        // The sequence moved on: otherwise a no-op import would pass.
        let moved = snap_a
            .state
            .iter()
            .zip(&snap_b.state)
            .chain(snap_a.history.iter().zip(&snap_b.history))
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        assert!(
            moved > 0,
            "recurrent state did not evolve; check is vacuous"
        );
        assert!(head.iter().flatten().any(|v| *v != 0.0));

        let t0 = std::time::Instant::now();
        assert!(gpu.import_state(&snap_a).unwrap());
        let import_us = t0.elapsed().as_secs_f64() * 1e6;
        let again: Vec<Vec<f32>> = (0..3).map(|_| gpu.run(&w, &x).unwrap()).collect();
        let bad = tail
            .iter()
            .flatten()
            .zip(again.iter().flatten())
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        println!("restore {import_us:.0} us, bits after restore differing {bad}");
        assert_eq!(bad, 0, "restored state is not bit-identical to the capture");

        // The same capture restores twice, and a capture from another shape is
        // refused rather than written into mismatched buffers.
        assert!(gpu.import_state(&snap_b).unwrap());
        let mut other = CudaDelta::new(&cfg(), &weights(&cfg()), 1 << 30).unwrap();
        assert!(
            !other.import_state(&snap_a).unwrap(),
            "shape mismatch accepted"
        );
    }

    /// Per-phase cost of one real-shape block, then the end-to-end step next to
    /// the CPU `deltanet::forward` step at the same shape. Device stages are
    /// timed by launching the same kernel back to back and syncing once, so the
    /// number is device time, not launch latency.
    #[test]
    #[ignore = "perf bench, requires CUDA hardware"]
    fn bench_real_shape() {
        use std::time::Instant;
        let c = real_cfg();
        let x: Vec<f32> = (0..c.hidden)
            .map(|i| ((i % 17) as f32 - 8.) * 0.01)
            .collect();
        let n = 20usize;
        for qkv_ty in [GgmlType::Q6_K, GgmlType::Q5_K] {
            let w = real_weights(&c, qkv_ty);
            let mut gpu = CudaDelta::new(&c, &w, 1 << 30).unwrap();
            for _ in 0..5 {
                gpu.run(&w, &x).unwrap();
            }
            gpu.stream.synchronize().unwrap();
            let t = Instant::now();
            for _ in 0..n {
                gpu.run(&w, &x).unwrap();
            }
            let step = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            println!(
                "== {qkv_ty:?}: CUDA step {step:.1} us/block, {:.1} ms/token @30 blocks",
                step * 30. / 1e3
            );

            let m = 20usize;
            macro_rules! stage {
                ($name:expr, $it:expr, $body:stmt) => {{
                    gpu.stream.synchronize().unwrap();
                    let t = Instant::now();
                    for _ in 0..$it {
                        $body
                    }
                    gpu.stream.synchronize().unwrap();
                    let us = t.elapsed().as_secs_f64() * 1e6 / $it as f64;
                    println!("   {:<10} {us:8.1} us", $name);
                    us
                }};
            }
            stage!("proj", m, {
                let _ = gpu.stage_proj();
            });
            stage!("proj:gen", m, {
                let _ = gpu.stage_proj_generic();
            });
            for b in [64u32, 128, 256, 512, 1024] {
                stage!(format!("proj@{b}"), m, {
                    let _ = gpu.launch_matvec_block(false, false, b);
                });
            }
            stage!("conv", m, {
                let _ = gpu.stage_conv();
            });
            stage!("update", m, {
                let _ = gpu.stage_update();
            });
            stage!("gate", m, {
                let _ = gpu.stage_gate();
            });
            stage!("upd+gate", m, {
                let _ = gpu.stage_update_gate();
            });
            stage!("out", m, {
                let _ = gpu.stage_out();
            });
            let mut y = vec![0f32; c.hidden];
            let f = vec![0f32; 2 * c.ssm_dt_rank];
            stage!("htod x", m, {
                let _ = gpu.stream.memcpy_htod(&x, &mut gpu.x);
            });
            stage!("htod bits", m, {
                let _ = gpu.stream.memcpy_htod(&f, &mut gpu.factors);
            });
            stage!("dtoh y", m, {
                let _ = gpu.stream.memcpy_dtoh(&gpu.y, &mut y);
            });
            stage!("upload", m, {
                let _ = gpu.upload(&w, &x);
            });
            stage!("readback", m, {
                let _ = gpu.readback();
            });

            // The CPU step at the same shape, for the gate comparison.
            let mut cpu = DeltaState::new(&c, 1);
            for _ in 0..2 {
                let _ = forward(&c, &w, &x, &mut cpu);
            }
            let t = Instant::now();
            for _ in 0..n {
                let _ = forward(&c, &w, &x, &mut cpu);
            }
            let cstep = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            println!(
                "   CPU forward {cstep:8.1} us/block, {:.1} ms/token @30 blocks",
                cstep * 30. / 1e3
            );
        }
    }

    /// The per-chunk decode specializations (Q6_K, Q8_0) must reproduce the
    /// runtime-kind kernel **bit for bit** -- they keep the same four
    /// accumulators, the same j/j+32/j+64/j+96 slots and the same
    /// `(d*sc)*(q-32)` product, so every bit of every output row must agree.
    /// This is the strict check behind "the arithmetic did not move".
    #[test]
    #[ignore = "requires CUDA hardware"]
    fn proj_specialized_bits_match_generic() {
        let c = real_cfg();
        for qkv_ty in [GgmlType::Q6_K, GgmlType::Q8_0, GgmlType::Q5_K] {
            let w = real_weights(&c, qkv_ty);
            // Packed kernels only: this test compares the kind-specialised
            // kernels with the generic one, so the repack (default on) is off.
            let mut gpu = CudaDelta::new_impl(&c, &w, 1 << 30, false, false).unwrap();
            let mut a = vec![0f32; gpu.qkv_rows];
            let mut b = vec![0f32; gpu.qkv_rows];
            gpu.stage_proj().unwrap();
            gpu.stream.memcpy_dtoh(&gpu.proj, &mut a).unwrap();
            gpu.stage_proj_generic().unwrap();
            gpu.stream.memcpy_dtoh(&gpu.proj, &mut b).unwrap();
            let bad = a
                .iter()
                .zip(&b)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            println!("{qkv_ty:?}: proj bits differing {bad}/{}", a.len());
            assert_eq!(bad, 0, "{qkv_ty:?} proj is not bit-identical");
            // `out` is Q8_0 in every fixture, so it exercises the q8 kernel.
            let mut oa = vec![0f32; gpu.out_rows];
            let mut ob = vec![0f32; gpu.out_rows];
            gpu.launch_matvec(true, false).unwrap();
            gpu.stream.memcpy_dtoh(&gpu.y, &mut oa).unwrap();
            gpu.launch_matvec(true, true).unwrap();
            gpu.stream.memcpy_dtoh(&gpu.y, &mut ob).unwrap();
            let obad = oa
                .iter()
                .zip(&ob)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            println!("{qkv_ty:?}: out bits differing {obad}/{}", oa.len());
            assert_eq!(obad, 0, "{qkv_ty:?} out is not bit-identical");
        }
    }

    /// The row-staged Q8_0 projection stages rows into shared with uint4 loads and
    /// then decodes with the byte kernel's exact element->thread map, so every
    /// bit of every output row must agree with the byte-addressed kernel. Run at
    /// the real shapes, where both row strides (qkv 2176, out 4352) are multiples
    /// of 16 and each staging depth that fits the shared window is exercised.
    #[test]
    #[ignore = "requires CUDA hardware"]
    fn proj_staged_bits_match_byte() {
        let c = real_cfg();
        let w = real_weights(&c, GgmlType::Q8_0);
        // The staged kernels read packed bytes; keep the repack off here.
        let mut gpu = CudaDelta::new_impl(&c, &w, 1 << 30, false, false).unwrap();
        assert!(
            gpu.matvec_q8s.iter().all(|f| f.is_some()),
            "row-staged symbols missing from the module"
        );
        for out in [false, true] {
            let (rows_total, _, row_bytes, _) = gpu.matvec_shape(out);
            gpu.stage_mode = 0;
            gpu.launch_matvec_block(out, false, BLOCK).unwrap();
            let mut base = vec![0f32; rows_total];
            gpu.stream
                .memcpy_dtoh(if out { &gpu.y } else { &gpu.proj }, &mut base)
                .unwrap();
            assert!(
                base.iter().all(|v| v.is_finite()),
                "byte kernel output not finite"
            );
            for staged in [4usize, 8, 16] {
                if staged * row_bytes as usize > 48 * 1024 {
                    continue; // does not fit: the byte kernel stays in charge
                }
                gpu.launch_matvec_staged(out, staged).unwrap();
                let mut got = vec![0f32; rows_total];
                gpu.stream
                    .memcpy_dtoh(if out { &gpu.y } else { &gpu.proj }, &mut got)
                    .unwrap();
                let bad = got
                    .iter()
                    .zip(&base)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count();
                println!(
                    "{} staged{rsp:<2} bits differing {bad}/{rows_total}",
                    if out { "out" } else { "proj" },
                    rsp = staged
                );
                assert_eq!(bad, 0, "staged{staged} is not bit-identical ({out})");
            }
        }
    }

    /// Solo-GPU A/B of the Q8_0 projection: the byte kernel against each staged
    /// depth and the bank-padded stage8, three interleaved rounds with the order
    /// reversed every round -- a clock drift or a co-tenant then shows up as an
    /// order effect instead of a kernel win. One machine-readable line per arm.
    #[test]
    #[ignore = "perf bench, requires CUDA hardware"]
    fn bench_stage_ab_solo() {
        use std::time::Instant;
        fn go(g: &mut CudaDelta, out: bool, staged: usize, pad: usize) -> Result<(), String> {
            match (staged, pad) {
                (0, _) => g.launch_matvec_block(out, false, BLOCK),
                (_, 0) => g.launch_matvec_staged(out, staged),
                _ => g.launch_matvec_staged_pad(out, staged, pad),
            }
        }
        let c = real_cfg();
        let w = real_weights(&c, GgmlType::Q8_0);
        // Packed-arm bench: repack must be off or the "byte" arm is the repack.
        let mut gpu = CudaDelta::new_impl(&c, &w, 1 << 30, false, false).unwrap();
        gpu.stage_mode = 0; // the byte arm must really be the byte kernel
        let it = 30usize;
        for out in [false, true] {
            let (rows_total, cols, row_bytes, _) = gpu.matvec_shape(out);
            let name = if out { "out" } else { "proj" };
            let mib = (rows_total * row_bytes as usize) as f64 / 1048576.0;
            let all = [
                ("byte", 0usize, 0usize),
                ("stage8", 8, 0),
                ("stage16", 16, 0),
                ("stage8p16", 8, 16),
            ];
            let arms: Vec<(&str, usize, usize)> = all
                .into_iter()
                .filter(|(_, r, p)| *r == 0 || r * (row_bytes as usize + p) <= 48 * 1024)
                .collect();
            println!(
                "ABHEAD {name} {rows_total}x{cols} row_bytes={row_bytes} {mib:.1} MiB arms={}",
                arms.len()
            );
            // Ramp the clock on every arm before timing anything.
            for (_, staged, pad) in &arms {
                for _ in 0..20 {
                    go(&mut gpu, out, *staged, *pad).unwrap();
                }
            }
            gpu.stream.synchronize().unwrap();
            for round in 0..3 {
                let order: Vec<(&str, usize, usize)> = if round % 2 == 0 {
                    arms.clone()
                } else {
                    let mut v = arms.clone();
                    v.reverse();
                    v
                };
                for (label, staged, pad) in order {
                    // Errors are checked every launch: a launch that fails still
                    // measures as a fast arm otherwise.
                    gpu.stream.synchronize().unwrap();
                    let t = Instant::now();
                    for _ in 0..it {
                        go(&mut gpu, out, staged, pad).unwrap();
                    }
                    gpu.stream.synchronize().unwrap();
                    let us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
                    println!(
                        "AB {name} r{round} {label:<10} {us:8.1} us {:6.1} GB/s",
                        mib * 1048576.0 / (us * 1e3)
                    );
                }
            }
        }
    }

    /// The bank-padded staged variants must match the byte kernel bit for bit
    /// too: the pad only moves each shared row's bank phase, not one quant byte
    /// or f16 scale that is read.
    #[test]
    #[ignore = "requires CUDA hardware"]
    fn proj_staged_pad_bits_match_byte() {
        let c = real_cfg();
        let w = real_weights(&c, GgmlType::Q8_0);
        let mut gpu = CudaDelta::new_impl(&c, &w, 1 << 30, false, false).unwrap();
        assert!(
            gpu.matvec_q8s_pad.iter().any(|f| f.is_some()),
            "padded staged symbols missing from the module"
        );
        for out in [false, true] {
            let (rows_total, _, row_bytes, _) = gpu.matvec_shape(out);
            gpu.stage_mode = 0;
            gpu.launch_matvec_block(out, false, BLOCK).unwrap();
            let mut base = vec![0f32; rows_total];
            gpu.stream
                .memcpy_dtoh(if out { &gpu.y } else { &gpu.proj }, &mut base)
                .unwrap();
            for (staged, pad) in [(4usize, 16usize), (8, 16)] {
                if staged * (row_bytes as usize + pad) > 48 * 1024 {
                    continue;
                }
                gpu.launch_matvec_staged_pad(out, staged, pad).unwrap();
                let mut got = vec![0f32; rows_total];
                gpu.stream
                    .memcpy_dtoh(if out { &gpu.y } else { &gpu.proj }, &mut got)
                    .unwrap();
                let bad = got
                    .iter()
                    .zip(&base)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count();
                println!(
                    "{} staged{staged}p{pad} bits differing {bad}/{rows_total}",
                    if out { "out" } else { "proj" }
                );
                assert_eq!(bad, 0, "staged{staged}p{pad} is not bit-identical ({out})");
            }
        }
    }

    /// Per-projection cost at the real Q8_0 shapes: the byte-addressed kernel
    /// next to each row-staging depth, so the gain is device time and not launch
    /// latency (same kernel launched back to back, one sync).
    #[test]
    #[ignore = "perf bench, requires CUDA hardware"]
    fn bench_q8_staged() {
        use std::time::Instant;
        let c = real_cfg();
        let w = real_weights(&c, GgmlType::Q8_0);
        let mut gpu = CudaDelta::new_impl(&c, &w, 1 << 30, false, false).unwrap();
        let x: Vec<f32> = (0..c.hidden)
            .map(|i| ((i % 17) as f32 - 8.) * 0.01)
            .collect();
        for _ in 0..5 {
            gpu.run(&w, &x).unwrap();
        }
        gpu.stream.synchronize().unwrap();
        let it = 50usize;
        for pass in 0..3 {
            for out in [false, true] {
                let (rows_total, cols, row_bytes, _) = gpu.matvec_shape(out);
                let mib = (rows_total * row_bytes as usize) as f64 / (1 << 20) as f64;
                let name = if out { "out" } else { "proj" };
                println!("== {name} {rows_total}x{cols} Q8_0 row_bytes={row_bytes} ({mib:.1} MiB)");
                for mode in [0i32, 4, 8, 16] {
                    if mode > 0 && mode as usize * row_bytes as usize > 48 * 1024 {
                        continue;
                    }
                    let launch = |g: &mut CudaDelta| {
                        if mode == 0 {
                            g.launch_matvec_block(out, false, BLOCK)
                        } else {
                            g.launch_matvec_staged(out, mode as usize)
                        }
                    };
                    // Ramp the clocks before timing: a cold first kernel reads
                    // ~1.5x slower on this laptop part and would fake a win.
                    for _ in 0..20 {
                        launch(&mut gpu).unwrap();
                    }
                    launch(&mut gpu).unwrap();
                    gpu.stream.synchronize().unwrap();
                    let t = Instant::now();
                    for _ in 0..it {
                        launch(&mut gpu).unwrap();
                    }
                    gpu.stream.synchronize().unwrap();
                    let us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
                    println!(
                        "   p{pass} {:<8} {us:8.1} us  {:6.1} GB/s",
                        if mode == 0 {
                            "byte".to_string()
                        } else {
                            format!("stage{mode}")
                        },
                        mib * (1 << 20) as f64 / (us * 1e3)
                    );
                }
            }
        }
        // End-to-end block step, heuristic on (stage8 for the tall projection)
        // against pinned-off, so the projection's share of the 932 us block is
        // visible rather than implied.
        for mode in [-1i32, 0] {
            gpu.stage_mode = mode;
            for _ in 0..5 {
                gpu.run(&w, &x).unwrap();
            }
            gpu.stream.synchronize().unwrap();
            let t = Instant::now();
            for _ in 0..20 {
                gpu.run(&w, &x).unwrap();
            }
            let us = t.elapsed().as_secs_f64() * 1e6 / 20.;
            println!(
                "   step {}: {us:7.1} us/block",
                if mode == 0 { "byte" } else { "stage8" }
            );
        }
    }

    /// Temporary: stage-by-stage dump for the width-128 fixture, to find the
    /// first divergent kernel after a kernel change.
    #[test]
    #[ignore = "diagnostic"]
    fn diag_stages() {
        let width = 128usize;
        let mut c = cfg();
        c.ssm_state = width;
        c.ssm_inner = 4 * width;
        let mut w = weights(&c);
        w.norm = vec![0.7; width];
        let rows = w.conv1d.rows();
        w.conv1d = qt(rows, 4, &[0.1, -0.2, 0.3, 1.0].repeat(rows));
        let mut gpu = CudaDelta::new(&c, &w, 512 << 20).unwrap();
        let x = [0.0f32, 0.6];
        let got = gpu.run(&w, &x).unwrap();

        // factors
        let v = c.ssm_dt_rank;
        let mut f = vec![0f32; 2 * v];
        gpu.stream.memcpy_dtoh(&gpu.factors, &mut f).unwrap();
        let mut rf = vec![0f32; 2 * v];
        w.beta_alpha.matvec(&x, &mut rf);
        for h in 0..v {
            rf[h] = 1. / (1. + (-rf[h]).exp());
            let z = rf[v + h] + w.dt_bias[h];
            rf[v + h] = (w.a[h] * if z > 20. { z } else { z.exp().ln_1p() }).exp();
        }
        println!("factors gpu {f:?}\nfactors cpu {rf:?}");

        // proj
        let mut proj = vec![0f32; gpu.proj.len()];
        gpu.stream.memcpy_dtoh(&gpu.proj, &mut proj).unwrap();
        let mut rp = vec![0f32; proj.len()];
        w.qkv_gate.matvec(&x, &mut rp);
        let pmd = proj
            .iter()
            .zip(&rp)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!(
            "proj maxabs={pmd:.3e} gpu[0..4] {:?} cpu[0..4] {:?}",
            &proj[..4],
            &rp[..4]
        );

        // qkv (conv + silu + norms)
        let d = width;
        let conv_dim = 2 * c.ssm_groups * d + c.ssm_inner;
        let key_dim = c.ssm_groups * d;
        let mut qkv = vec![0f32; gpu.qkv.len()];
        gpu.stream.memcpy_dtoh(&gpu.qkv, &mut qkv).unwrap();
        let mut rq = vec![0f32; conv_dim];
        let mut taps = vec![0f32; 4];
        for ch in 0..conv_dim {
            w.conv1d.row(ch, &mut taps);
            let a = taps[3] * rp[ch];
            rq[ch] = a / (1. + (-a).exp());
        }
        for h in 0..2 * c.ssm_groups {
            let s: f32 = rq[h * d..(h + 1) * d].iter().map(|v| v * v).sum();
            let inv = (s + c.eps).sqrt().recip();
            for v in &mut rq[h * d..(h + 1) * d] {
                *v *= inv;
            }
        }
        for v in &mut rq[..key_dim] {
            *v *= (d as f32).sqrt().recip();
        }
        let qmd = qkv
            .iter()
            .zip(&rq)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!(
            "qkv maxabs={qmd:.3e} gpu[0..4] {:?} cpu[0..4] {:?}",
            &qkv[..4],
            &rq[..4]
        );

        // value after the delta rule, and the final row
        let mut val = vec![0f32; gpu.value.len()];
        gpu.stream.memcpy_dtoh(&gpu.value, &mut val).unwrap();
        println!("value[0..4] {:?}", &val[..4]);
        let expect = forward(&c, &w, &x, &mut DeltaState::new(&c, 0));
        println!("y gpu {got:?}\ny cpu {expect:?}");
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

    /// Every occupancy/mapping probe must reproduce the byte kernel exactly: the
    /// launch-bounds arms only change the register budget, and `r2` only changes
    /// which warp owns which row, so a non-zero differing-bit count means the
    /// probe is a different computation and may not be timed against the byte arm.
    #[test]
    #[ignore = "requires CUDA hardware"]
    fn proj_occ_bits_match_byte() {
        let c = real_cfg();
        let w = real_weights(&c, GgmlType::Q8_0);
        let mut gpu = CudaDelta::new(&c, &w, 1 << 30).unwrap();
        gpu.stage_mode = 0;
        // A zeros buffer makes every arm "bit-identical" for free (a zero dot is
        // zero however it is summed), so the activations get real data first and
        // the baseline is asserted non-zero below.
        let vals: Vec<f32> = (0..gpu.x.len())
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 50.0)
            .collect();
        gpu.stream.memcpy_htod(&vals, &mut gpu.x).unwrap();
        let vvals: Vec<f32> = (0..gpu.value.len())
            .map(|i| (((i * 53) % 97) as f32 - 48.0) / 48.0)
            .collect();
        gpu.stream.memcpy_htod(&vvals, &mut gpu.value).unwrap();
        gpu.stream.synchronize().unwrap();
        for out in [false, true] {
            let (rows_total, _, _, _) = gpu.matvec_shape(out);
            gpu.launch_matvec_probe(out, "byte", None).unwrap();
            let mut base = vec![0f32; rows_total];
            gpu.stream
                .memcpy_dtoh(if out { &gpu.y } else { &gpu.proj }, &mut base)
                .unwrap();
            assert!(
                base.iter().any(|v| *v != 0.0),
                "baseline came back all zero"
            );
            for arm in ["mb2", "mb3", "mb4", "mb6", "mb8", "r2"] {
                gpu.launch_matvec_probe(out, arm, None).unwrap();
                let mut got = vec![0f32; rows_total];
                gpu.stream
                    .memcpy_dtoh(if out { &gpu.y } else { &gpu.proj }, &mut got)
                    .unwrap();
                let bad = got
                    .iter()
                    .zip(&base)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count();
                println!(
                    "{} {arm} bits differing {bad}/{rows_total}",
                    if out { "out" } else { "proj" }
                );
                assert_eq!(bad, 0, "{arm} is not bit-identical ({out})");
            }
        }
    }

    /// Host-only: a Q8_0 tensor whose block scales include subnormals
    /// (0x0001 and 0x8001) transcode to finite fp16 with bounded rounding. The
    /// low bits of a subnormal-scale product fall off the fp16 significand, so
    /// this is the worst case the transcode arm can produce; it must not turn
    /// into NaN/Inf or an unbounded error.
    #[test]
    fn transcode_subnormal_scales_round() {
        let scales: [u16; 4] = [0x0001, 0x8001, 0x2400, 0xbc00];
        let (rows, cols) = (2usize, 4 * 32);
        let mut bytes = vec![0u8; rows * cols / 32 * 34];
        for r in 0..rows {
            for (b, &scale) in scales.iter().enumerate() {
                let off = (r * 4 + b) * 34;
                bytes[off..off + 2].copy_from_slice(&scale.to_le_bytes());
                for (j, q) in bytes[off + 2..off + 34].iter_mut().enumerate() {
                    *q = (((j as i32 * 7) % 255) - 127) as i8 as u8;
                }
            }
        }
        let t = Qt::from_parts(GgmlType::Q8_0, rows, cols, bytes).unwrap();
        let f16v = q8_to_f16(&t).unwrap();
        assert_eq!(f16v.len(), rows * cols);
        let mut exact = vec![0f32; cols];
        for r in 0..rows {
            t.row(r, &mut exact);
            for j in 0..cols {
                let got = half::f16::from_bits(f16v[r * cols + j]).to_f32();
                let exp = exact[j];
                assert!(got.is_finite(), "row {r} col {j} not finite");
                assert!(
                    (got - exp).abs() <= exp.abs() * 1e-3 + 1e-7,
                    "row {r} col {j}: {got} vs {exp}"
                );
            }
        }
    }

    /// The fp16 transcode arm's drift against the packed path at the real
    /// shapes: same activation, same recurrent start, so the only difference is
    /// the weight rounding `round_f16(d*q)`. Reports max relative error of the
    /// projection, the block output and the per-token factors, plus how many
    /// projection rows moved a bit (a rounding that moved nothing would mean
    /// the fp16 path silently fell back). The asserted bounds are the ones
    /// measured on this fixture.
    #[test]
    #[ignore = "requires CUDA hardware"]
    fn proj_transcode_drift_vs_packed() {
        let c = real_cfg();
        let mut w = real_weights(&c, GgmlType::Q8_0);
        // `real_weights` pins the Q8_0 scale to 0x2400 (a power of two), for
        // which d*q has <= 7 significand bits and fp16 is exact -- no drift to
        // measure. Real checkpoint scales carry a full mantissa; swap in one so
        // round_f16(d*q) actually loses bits.
        w.qkv_gate = q8_scale(w.qkv_gate.rows(), w.qkv_gate.cols(), 11, 0x3655);
        w.out = q8_scale(w.out.rows(), w.out.cols(), 18, 0x3944);
        let mut packed = CudaDelta::new_impl(&c, &w, 1 << 30, false, false).unwrap();
        let mut f16 = CudaDelta::new_impl(&c, &w, 1 << 30, true, false).unwrap();
        assert!(
            f16.qkv_wf16.is_some() && f16.out_wf16.is_some(),
            "fp16 buffers missing -- transcode arm did not build"
        );
        let x: Vec<f32> = (0..c.hidden)
            .map(|i| ((i % 19) as f32 - 9.) * 0.01)
            .collect();
        let vlen = 2 * c.ssm_dt_rank;
        let rel = |a: f32, b: f32| (a - b).abs() as f64 / (1.0 + a.abs() as f64);
        let (mut wproj, mut wy, mut wfac) = (0.0f64, 0.0f64, 0.0f64);
        for _ in 0..4 {
            let yp = packed.run(&w, &x).unwrap();
            let yf = f16.run(&w, &x).unwrap();
            let mut ap = vec![0f32; packed.proj.len()];
            let mut af = vec![0f32; f16.proj.len()];
            packed.stream.memcpy_dtoh(&packed.proj, &mut ap).unwrap();
            f16.stream.memcpy_dtoh(&f16.proj, &mut af).unwrap();
            for (a, b) in ap.iter().zip(&af) {
                wproj = wproj.max(rel(*a, *b));
            }
            for (a, b) in yp.iter().zip(&yf) {
                wy = wy.max(rel(*a, *b));
            }
            let mut fp = vec![0f32; vlen];
            let mut ff = vec![0f32; vlen];
            packed.stream.memcpy_dtoh(&packed.factors, &mut fp).unwrap();
            f16.stream.memcpy_dtoh(&f16.factors, &mut ff).unwrap();
            for (a, b) in fp.iter().zip(&ff) {
                wfac = wfac.max(rel(*a, *b));
            }
        }
        let mut ap = vec![0f32; packed.proj.len()];
        let mut af = vec![0f32; f16.proj.len()];
        packed.stream.memcpy_dtoh(&packed.proj, &mut ap).unwrap();
        f16.stream.memcpy_dtoh(&f16.proj, &mut af).unwrap();
        let bad = ap
            .iter()
            .zip(&af)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let mut maxabs_proj = 0f32;
        let mut scale_proj = 0f32;
        for (a, b) in ap.iter().zip(&af) {
            maxabs_proj = maxabs_proj.max((a - b).abs());
            scale_proj = scale_proj.max(a.abs());
        }
        println!(
            "transcode f16 drift: proj maxrel={wproj:.3e} maxabs={maxabs_proj:.3e} (scale {scale_proj:.3e}) ({bad}/{} bit-differ) y maxrel={wy:.3e} factors maxrel={wfac:.3e}",
            ap.len()
        );
        // Measured maxima on THIS fixture (fixed seeds), stated as the bound.
        assert!(
            wproj < 6e-2,
            "proj drift {wproj:.3e} exceeds measured bound"
        );
        assert!(wy < 2.5e-1, "output drift {wy:.3e} exceeds measured bound");
        assert!(
            bad > 0,
            "fp16 rounding moved no bits -- arithmetic did not move"
        );
    }

    /// Solo A/B of the fp16 transcode arm against the packed byte kernel at the
    /// real Q8_0 shapes. Three interleaved rounds, order reversed each round,
    /// 20 launches of ramp per arm, an error check on every launch (a failed
    /// launch would otherwise measure as a fast arm). `packed` uses the byte
    /// kernel; `f16` reads its fp16 copy (`SPILE_DELTA_TRANSCODE=f16` path).
    #[test]
    #[ignore = "perf bench, requires CUDA hardware and an exclusive GPU"]
    fn bench_transcode_ab_solo() {
        use std::time::Instant;
        let c = real_cfg();
        let mut w = real_weights(&c, GgmlType::Q8_0);
        w.qkv_gate = q8_scale(w.qkv_gate.rows(), w.qkv_gate.cols(), 11, 0x3655);
        w.out = q8_scale(w.out.rows(), w.out.cols(), 18, 0x3944);
        let mut packed = CudaDelta::new_impl(&c, &w, 1 << 30, false, false).unwrap();
        let mut f16 = CudaDelta::new_impl(&c, &w, 1 << 30, true, false).unwrap();
        packed.stage_mode = 0;
        let xv: Vec<f32> = (0..c.hidden)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 50.0)
            .collect();
        packed.stream.memcpy_htod(&xv, &mut packed.x).unwrap();
        f16.stream.memcpy_htod(&xv, &mut f16.x).unwrap();
        let vv: Vec<f32> = (0..c.ssm_dt_rank * c.ssm_state)
            .map(|i| (((i * 53) % 97) as f32 - 48.0) / 48.0)
            .collect();
        packed.stream.memcpy_htod(&vv, &mut packed.value).unwrap();
        f16.stream.memcpy_htod(&vv, &mut f16.value).unwrap();
        packed.stream.synchronize().unwrap();
        f16.stream.synchronize().unwrap();
        let it = 30usize;
        for out in [false, true] {
            let name = if out { "out" } else { "proj" };
            let (rows, cols, row_bytes, _) = packed.matvec_shape(out);
            let mib = (rows * row_bytes as usize) as f64 / 1048576.0;
            let mib16 = (rows * cols * 2) as f64 / 1048576.0;
            for _ in 0..20 {
                packed.launch_matvec_block(out, false, BLOCK).unwrap();
                f16.launch_matvec_block(out, false, BLOCK).unwrap();
            }
            packed.stream.synchronize().unwrap();
            f16.stream.synchronize().unwrap();
            for round in 0..3 {
                let order: [&str; 2] = if round % 2 == 0 {
                    ["packed", "f16"]
                } else {
                    ["f16", "packed"]
                };
                for arm in order {
                    let (g, m) = if arm == "packed" {
                        (&mut packed, mib)
                    } else {
                        (&mut f16, mib16)
                    };
                    g.stream.synchronize().unwrap();
                    let t = Instant::now();
                    for _ in 0..it {
                        g.launch_matvec_block(out, false, BLOCK).unwrap();
                    }
                    g.stream.synchronize().unwrap();
                    let us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
                    println!(
                        "XAB {name} r{round} {arm:<7} {us:8.1} us {:6.1} GB/s ({m:.1} MiB)",
                        m * 1048576.0 / (us * 1e3)
                    );
                }
            }
        }
    }

    /// The repacked layout must be an exact permute of the packed bytes: at the
    /// real Q8_0 shapes the repacked kernel has to reproduce the packed kernel's
    /// row sums bit for bit, on the same activation and the same non-trivial
    /// scale fixture the drift bench uses. A launch failure measures as a zero
    /// buffer, which would "match" a zero base, so the base is asserted non-zero.
    #[test]
    #[ignore = "requires CUDA hardware"]
    fn repack_bit_exact() {
        let c = real_cfg();
        let mut w = real_weights(&c, GgmlType::Q8_0);
        w.qkv_gate = q8_scale(w.qkv_gate.rows(), w.qkv_gate.cols(), 11, 0x3655);
        w.out = q8_scale(w.out.rows(), w.out.cols(), 18, 0x3944);
        let mut packed = CudaDelta::new_impl(&c, &w, 1 << 30, false, false).unwrap();
        let mut rp = CudaDelta::new_impl(&c, &w, 1 << 30, false, true).unwrap();
        assert!(rp.qkv_rp && rp.out_rp, "repack arm did not build");
        packed.stage_mode = 0;
        rp.stage_mode = 0;
        let xv: Vec<f32> = (0..c.hidden)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 50.0)
            .collect();
        packed.stream.memcpy_htod(&xv, &mut packed.x).unwrap();
        rp.stream.memcpy_htod(&xv, &mut rp.x).unwrap();
        let vv: Vec<f32> = (0..c.ssm_dt_rank * c.ssm_state)
            .map(|i| (((i * 53) % 97) as f32 - 48.0) / 48.0)
            .collect();
        packed.stream.memcpy_htod(&vv, &mut packed.value).unwrap();
        rp.stream.memcpy_htod(&vv, &mut rp.value).unwrap();
        packed.stream.synchronize().unwrap();
        rp.stream.synchronize().unwrap();
        for out in [false, true] {
            let (rows_total, _, _, _) = packed.matvec_shape(out);
            packed.launch_matvec_block(out, false, BLOCK).unwrap();
            rp.launch_matvec_block(out, false, BLOCK).unwrap();
            let mut base = vec![0f32; rows_total];
            let mut got = vec![0f32; rows_total];
            packed
                .stream
                .memcpy_dtoh(if out { &packed.y } else { &packed.proj }, &mut base)
                .unwrap();
            rp.stream
                .memcpy_dtoh(if out { &rp.y } else { &rp.proj }, &mut got)
                .unwrap();
            assert!(base.iter().any(|v| *v != 0.0), "packed came back all zero");
            let bad = got
                .iter()
                .zip(&base)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            println!(
                "repack {} bits differing {bad}/{rows_total}",
                if out { "out" } else { "proj" }
            );
            assert_eq!(bad, 0, "repack is not bit-identical (out={out})");
        }
    }

    /// The repacked kernel's solo budget at the real shapes: three interleaved
    /// rounds with the launch order reversed each round, a 20-launch ramp and 30
    /// launches per arm, the same activation in both arms, and the outputs
    /// compared bit-for-bit every round (a wrong launch otherwise reads as a
    /// suspiciously fast arm).
    #[test]
    #[ignore = "perf bench, requires CUDA hardware and an exclusive GPU"]
    fn bench_repack_ab_solo() {
        use std::time::Instant;
        let c = real_cfg();
        let mut w = real_weights(&c, GgmlType::Q8_0);
        w.qkv_gate = q8_scale(w.qkv_gate.rows(), w.qkv_gate.cols(), 11, 0x3655);
        w.out = q8_scale(w.out.rows(), w.out.cols(), 18, 0x3944);
        let mut packed = CudaDelta::new_impl(&c, &w, 1 << 30, false, false).unwrap();
        let mut rp = CudaDelta::new_impl(&c, &w, 1 << 30, false, true).unwrap();
        assert!(rp.qkv_rp && rp.out_rp, "repack arm did not build");
        packed.stage_mode = 0;
        rp.stage_mode = 0;
        let xv: Vec<f32> = (0..c.hidden)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 50.0)
            .collect();
        packed.stream.memcpy_htod(&xv, &mut packed.x).unwrap();
        rp.stream.memcpy_htod(&xv, &mut rp.x).unwrap();
        let vv: Vec<f32> = (0..c.ssm_dt_rank * c.ssm_state)
            .map(|i| (((i * 53) % 97) as f32 - 48.0) / 48.0)
            .collect();
        packed.stream.memcpy_htod(&vv, &mut packed.value).unwrap();
        rp.stream.memcpy_htod(&vv, &mut rp.value).unwrap();
        packed.stream.synchronize().unwrap();
        rp.stream.synchronize().unwrap();
        let it = 30usize;
        for out in [false, true] {
            let name = if out { "out" } else { "proj" };
            let (rows, _cols, row_bytes, _) = packed.matvec_shape(out);
            let mib = (rows * row_bytes as usize) as f64 / 1048576.0;
            for _ in 0..20 {
                packed.launch_matvec_block(out, false, BLOCK).unwrap();
                rp.launch_matvec_block(out, false, BLOCK).unwrap();
            }
            packed.stream.synchronize().unwrap();
            rp.stream.synchronize().unwrap();
            for round in 0..3 {
                let order: [&str; 2] = if round % 2 == 0 {
                    ["packed", "repack"]
                } else {
                    ["repack", "packed"]
                };
                for arm in order {
                    let g = if arm == "packed" {
                        &mut packed
                    } else {
                        &mut rp
                    };
                    g.stream.synchronize().unwrap();
                    let t = Instant::now();
                    for _ in 0..it {
                        g.launch_matvec_block(out, false, BLOCK).unwrap();
                    }
                    g.stream.synchronize().unwrap();
                    let us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
                    println!(
                        "RPB {name} r{round} {arm:<6} {us:8.1} us {:6.1} GB/s ({mib:.1} MiB)",
                        mib * 1048576.0 / (us * 1e3)
                    );
                }
            }
            // Same buffers, same activation: the outputs must agree exactly.
            let (rows_total, _, _, _) = packed.matvec_shape(out);
            let mut base = vec![0f32; rows_total];
            let mut got = vec![0f32; rows_total];
            packed
                .stream
                .memcpy_dtoh(if out { &packed.y } else { &packed.proj }, &mut base)
                .unwrap();
            rp.stream
                .memcpy_dtoh(if out { &rp.y } else { &rp.proj }, &mut got)
                .unwrap();
            let bad = got
                .iter()
                .zip(&base)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            println!("RPB {name} bits differing {bad}/{rows_total}");
            assert_eq!(bad, 0, "repack bench arms disagree ({out})");
        }
    }

    /// Solo occupancy sweep on the byte projection at the real Q8_0 shapes: the
    /// byte kernel against its launch-bounds arms (minBlocks 2/3/4/6/8), the
    /// two-rows-per-warp mapping and persistent grids at 20/40/80 blocks-per-SM.
    /// Three interleaved rounds with the order reversed each round, 20 launches
    /// of ramp per arm, a sync plus error check every launch (a failed launch
    /// otherwise measures as a suspiciously fast arm), and the outputs compared
    /// bit-for-bit against the byte arm each round.
    #[test]
    #[ignore = "perf bench, requires CUDA hardware and an exclusive GPU"]
    fn bench_occ_ab_solo() {
        use std::time::Instant;
        let c = real_cfg();
        let w = real_weights(&c, GgmlType::Q8_0);
        let mut gpu = CudaDelta::new(&c, &w, 1 << 30).unwrap();
        gpu.stage_mode = 0;
        let vals: Vec<f32> = (0..gpu.x.len())
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 50.0)
            .collect();
        gpu.stream.memcpy_htod(&vals, &mut gpu.x).unwrap();
        let vvals: Vec<f32> = (0..gpu.value.len())
            .map(|i| (((i * 53) % 97) as f32 - 48.0) / 48.0)
            .collect();
        gpu.stream.memcpy_htod(&vvals, &mut gpu.value).unwrap();
        gpu.stream.synchronize().unwrap();
        let it = 20usize;
        // 20 SMs on the 3050 host: the persistent arms pin this many blocks per
        // SM and let the row-stride loop carry the rest of the rows.
        let sms = 20u32;
        for out in [false, true] {
            let (rows_total, cols, row_bytes, _) = gpu.matvec_shape(out);
            let name = if out { "proj" } else { "out" };
            let mib = (rows_total * row_bytes as usize) as f64 / 1048576.0;
            let arms: [(&str, Option<u32>); 9] = [
                ("byte", None),
                ("mb2", None),
                ("mb3", None),
                ("mb4", None),
                ("mb6", None),
                ("mb8", None),
                ("r2", None),
                ("byte", Some(sms * 20)),
                ("byte", Some(sms * 40)),
            ];
            println!(
                "OCCHEAD {name} {rows_total}x{cols} row_bytes={row_bytes} {mib:.1} MiB arms={}",
                arms.len()
            );
            for (arm, grid) in &arms {
                for _ in 0..20 {
                    gpu.launch_matvec_probe(out, arm, *grid).unwrap();
                }
            }
            gpu.stream.synchronize().unwrap();
            // Reference output, re-checked against every arm every round.
            gpu.launch_matvec_probe(out, "byte", None).unwrap();
            let mut base = vec![0f32; rows_total];
            gpu.stream
                .memcpy_dtoh(if out { &gpu.y } else { &gpu.proj }, &mut base)
                .unwrap();
            assert!(
                base.iter().any(|v| *v != 0.0),
                "baseline came back all zero"
            );
            for round in 0..3 {
                let mut order: Vec<(&str, Option<u32>)> = arms.to_vec();
                if round % 2 == 1 {
                    order.reverse();
                }
                for (arm, grid) in order {
                    gpu.stream.synchronize().unwrap();
                    let t = Instant::now();
                    for _ in 0..it {
                        gpu.launch_matvec_probe(out, arm, grid).unwrap();
                    }
                    gpu.stream.synchronize().unwrap();
                    let us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
                    let mut got = vec![0f32; rows_total];
                    gpu.stream
                        .memcpy_dtoh(if out { &gpu.y } else { &gpu.proj }, &mut got)
                        .unwrap();
                    let bad = got
                        .iter()
                        .zip(&base)
                        .filter(|(p, q)| p.to_bits() != q.to_bits())
                        .count();
                    let label = match grid {
                        Some(g) => format!("{arm}@{g}"),
                        None => arm.to_string(),
                    };
                    println!(
                        "OCC {name} r{round} {label:<10} {us:8.1} us {:6.1} GB/s bad={bad}",
                        mib * 1048576.0 / (us * 1e3)
                    );
                    assert_eq!(bad, 0, "{label} is not bit-identical ({out})");
                }
            }
        }
    }

    /// A packed K-quant tensor with the scales pinned to usable values and the
    /// *whole* scale byte range (unlike [`real_weights`], which masks the scale
    /// bytes down) plus a non-zero `dmin` for Q5_K -- the repack tests need the
    /// 6-bit scale assembly's high bits and the minimum term to be live, or a
    /// wrong byte order would still compare equal.
    fn kpacked(ty: GgmlType, rows: usize, cols: usize, seed: u32) -> Qt {
        fn lcg(seed: &mut u32) -> u32 {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *seed >> 24
        }
        let (_, bb) = ty.block();
        let mut bytes = vec![0u8; ty.n_bytes_for(cols).unwrap() * rows];
        let mut s = seed;
        for b in bytes.iter_mut() {
            *b = lcg(&mut s) as u8;
        }
        for blk in bytes.chunks_exact_mut(bb) {
            match ty {
                GgmlType::Q6_K => blk[208..210].copy_from_slice(&0x2400u16.to_le_bytes()),
                GgmlType::Q5_K => {
                    blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
                    blk[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
                }
                _ => {}
            }
        }
        Qt::from_parts(ty, rows, cols, bytes).unwrap()
    }

    /// Build a Q6_K tensor whose superblock `d` varies per block, so a kernel
    /// that reads the wrong superblock's scale cannot pass by accident
    /// (`kpacked` pins one constant d).
    fn q6_varied(rows: usize, cols: usize, seed: u32) -> Qt {
        let t = kpacked(GgmlType::Q6_K, rows, cols, seed);
        let mut raw = t.data().to_vec();
        for (i, blk) in raw.as_chunks_mut::<210>().0.iter_mut().enumerate() {
            let d = half::f16::from_f32(0.011 + 0.0007 * ((i % 37) as f32));
            blk[208..210].copy_from_slice(&d.to_bits().to_le_bytes());
        }
        Qt::from_parts(GgmlType::Q6_K, rows, cols, raw).unwrap()
    }

    /// Wave-26 Q6_K product record (`q6_repack2` + `spile_delta_matvec_q6rp2`).
    ///
    /// Three arms at the real delta shapes, interleaved and with the launch
    /// order reversed every round: the packed Q6_K kernel (the reference), the
    /// wave-25 `q6rp` record and the product record. Every arm is compared
    /// bit-for-bit against the packed kernel each round; a zero-output trap is
    /// checked first so an empty buffer cannot pass as identity.
    #[test]
    #[ignore = "perf bench, requires CUDA hardware and an exclusive GPU"]
    fn bench_q6rp2_ab_solo() {
        use std::time::Instant;
        let c = real_cfg();
        let inner = c.ssm_dt_rank * c.ssm_state;
        let it = 200usize;
        let mut w = real_weights(&c, GgmlType::Q6_K);
        w.qkv_gate = q6_varied(w.qkv_gate.rows(), c.hidden, 11);
        w.out = q6_varied(c.hidden, inner, 18);
        // Wave-25 arm first: the product record is gated at construction.
        std::env::set_var("SPILE_DELTA_Q6RP2", "0");
        let mut packed = CudaDelta::new_impl(&c, &w, 1 << 30, false, false).unwrap();
        let mut rp = CudaDelta::new_impl(&c, &w, 1 << 30, false, true).unwrap();
        std::env::set_var("SPILE_DELTA_Q6RP2", "1");
        let mut rp2 = CudaDelta::new_impl(&c, &w, 1 << 30, false, true).unwrap();
        std::env::remove_var("SPILE_DELTA_Q6RP2");
        assert!(rp.qkv_rp && !rp.qkv_rp2, "wave-25 arm took the new record");
        assert!(
            rp2.qkv_rp && rp2.qkv_rp2,
            "product record arm did not build"
        );
        assert!(rp2.out_rp2, "ssm_out did not take the product record");
        for g in [&mut packed, &mut rp, &mut rp2] {
            g.stage_mode = 0;
        }
        let xv: Vec<f32> = (0..c.hidden)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 50.0)
            .collect();
        let vv: Vec<f32> = (0..inner)
            .map(|i| (((i * 53) % 97) as f32 - 48.0) / 48.0)
            .collect();
        for g in [&mut packed, &mut rp, &mut rp2] {
            g.stream.memcpy_htod(&xv, &mut g.x).unwrap();
            g.stream.memcpy_htod(&vv, &mut g.value).unwrap();
            g.stream.synchronize().unwrap();
        }
        for out in [false, true] {
            let name = if out { "out" } else { "proj" };
            let (rows, _cols, packed_rb, _) = packed.matvec_shape(out);
            let (_, _, rb25, _) = rp.matvec_shape(out);
            let (_, _, rb26, _) = rp2.matvec_shape(out);
            let mib = (rows * packed_rb as usize) as f64 / 1048576.0;
            let bytes = |rb: i64| (rows * rb as usize) as f64 / 1048576.0;
            println!(
                "Q6RP2 {name} {rows}x{} packed_rb={packed_rb} rp={rb25} rp2={rb26} \
                 {mib:.1} MiB (+{:.0}%)",
                if out { inner } else { c.hidden },
                (rb26 as f64 / rb25 as f64 - 1.0) * 100.0
            );
            for _ in 0..20 {
                packed.launch_matvec_block(out, false, BLOCK).unwrap();
                rp.launch_matvec_block(out, false, BLOCK).unwrap();
                rp2.launch_matvec_block(out, false, BLOCK).unwrap();
            }
            for g in [&mut packed, &mut rp, &mut rp2] {
                g.stream.synchronize().unwrap();
            }
            // The reference, and the zero-buffer trap: a launch that silently
            // did nothing would agree with every arm.
            let mut base = vec![0f32; rows];
            let mut buf = vec![0f32; rows];
            packed
                .stream
                .memcpy_dtoh(if out { &packed.y } else { &packed.proj }, &mut base)
                .unwrap();
            assert!(
                base.iter().any(|v| *v != 0.0) && base.iter().all(|v| v.is_finite()),
                "Q6RP2 {name}: packed reference is zero or non-finite"
            );
            let mut worst = [f64::INFINITY; 3];
            for round in 0..3 {
                let order: [usize; 3] = if round % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] };
                for idx in order {
                    let rb = [packed_rb, rb25, rb26][idx];
                    let label = ["packed", "rp25", "rp26"][idx];
                    let g = match idx {
                        0 => &mut packed,
                        1 => &mut rp,
                        _ => &mut rp2,
                    };
                    g.stream.synchronize().unwrap();
                    let t = Instant::now();
                    for _ in 0..it {
                        g.launch_matvec_block(out, false, BLOCK).unwrap();
                    }
                    g.stream.synchronize().unwrap();
                    let us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
                    worst[idx] = worst[idx].min(us);
                    println!(
                        "Q6RP2 {name} r{round} {label:<6} {us:8.1} us {:6.1} GB/s \
                         ({:.1} MiB, {:.1} Gelem/s)",
                        bytes(rb) * 1048576.0 / (us * 1e3),
                        bytes(rb),
                        rows as f64 * if out { inner as f64 } else { c.hidden as f64 } / (us * 1e3),
                    );
                }
                // Every arm must reproduce the packed kernel's bytes exactly.
                for (idx, g) in [&mut packed, &mut rp, &mut rp2].into_iter().enumerate() {
                    g.stream
                        .memcpy_dtoh(if out { &g.y } else { &g.proj }, &mut buf)
                        .unwrap();
                    let bad = buf
                        .iter()
                        .zip(&base)
                        .filter(|(p, q)| p.to_bits() != q.to_bits())
                        .count();
                    assert_eq!(
                        bad, 0,
                        "Q6RP2 {name} r{round} arm {idx} differs in {bad} bits"
                    );
                }
            }
            println!(
                "Q6RP2 {name} worst-case: rp25 {:.2}x, rp26 {:.2}x, rp26 over rp25 {:.2}x",
                worst[0] / worst[1],
                worst[0] / worst[2],
                worst[1] / worst[2]
            );
        }
    }

    /// The Q6_K/Q5_K repacks must be pure permutes: same byte count, same byte
    /// multiset per row, and the d/dmin/scale bytes they are documented to keep
    /// in place must still be in place. Host-side, so it runs everywhere; the
    /// bit-exact kernel comparison is `repack_qk_bit_exact`.
    #[test]
    fn repack_qk_is_a_permute() {
        let c = real_cfg();
        let inner = c.ssm_dt_rank * c.ssm_state;
        for ty in [GgmlType::Q6_K, GgmlType::Q5_K] {
            for &n in &[c.hidden, inner] {
                let t = kpacked(ty, 7, n, 5);
                let src = t.data();
                let rp = match ty {
                    GgmlType::Q6_K => q6_repack(&t),
                    _ => q5_repack(&t),
                }
                .expect("repack refused a real shape");
                assert_eq!(rp.len(), src.len(), "{ty:?} changed the byte count");
                let row_bytes = src.len() / 7;
                for (s, d) in src.chunks_exact(row_bytes).zip(rp.chunks_exact(row_bytes)) {
                    let mut a = s.to_vec();
                    let mut b = d.to_vec();
                    a.sort_unstable();
                    b.sort_unstable();
                    assert_eq!(a, b, "{ty:?} row is not a permute of the packed bytes");
                }
                let nsb = n / 256;
                for r in 0..7 {
                    let s = &src[r * row_bytes..(r + 1) * row_bytes];
                    let d = &rp[r * row_bytes..(r + 1) * row_bytes];
                    for sb in 0..nsb {
                        if ty == GgmlType::Q6_K {
                            // d moved to the row tail, in superblock order.
                            assert_eq!(
                                &s[sb * 210 + 208..sb * 210 + 210],
                                &d[nsb * 208 + 2 * sb..nsb * 208 + 2 * sb + 2]
                            );
                        } else {
                            // d, dmin and the 12 scale bytes stay at the front.
                            assert_eq!(&s[sb * 176..sb * 176 + 16], &d[sb * 176..sb * 176 + 16]);
                        }
                    }
                }
            }
        }
    }

    /// The Q6_K and Q5_K repacked kernels against the packed kernels they
    /// replace, at the real 12288x2048 / 2048x4096 shapes: every output row must
    /// agree bit for bit, on the same activation and the same full-range scale
    /// fixture. A launch failure (`sync` here) would measure as a zero buffer,
    /// which would "match" a zero base, so the base is asserted non-zero too.
    #[test]
    #[ignore = "requires CUDA hardware"]
    fn repack_qk_bit_exact() {
        let c = real_cfg();
        let inner = c.ssm_dt_rank * c.ssm_state;
        for ty in [GgmlType::Q6_K, GgmlType::Q5_K] {
            let mut w = real_weights(&c, ty);
            w.qkv_gate = kpacked(ty, w.qkv_gate.rows(), c.hidden, 11);
            w.out = kpacked(ty, c.hidden, inner, 18);
            let mut packed = CudaDelta::new_impl(&c, &w, 1 << 30, false, false).unwrap();
            let mut rp = CudaDelta::new_impl(&c, &w, 1 << 30, false, true).unwrap();
            assert!(rp.qkv_rp && rp.out_rp, "{ty:?}: repack arm did not build");
            packed.stage_mode = 0;
            rp.stage_mode = 0;
            let xv: Vec<f32> = (0..c.hidden)
                .map(|i| (((i * 37) % 101) as f32 - 50.0) / 50.0)
                .collect();
            packed.stream.memcpy_htod(&xv, &mut packed.x).unwrap();
            rp.stream.memcpy_htod(&xv, &mut rp.x).unwrap();
            let vv: Vec<f32> = (0..inner)
                .map(|i| (((i * 53) % 97) as f32 - 48.0) / 48.0)
                .collect();
            packed.stream.memcpy_htod(&vv, &mut packed.value).unwrap();
            rp.stream.memcpy_htod(&vv, &mut rp.value).unwrap();
            packed.stream.synchronize().unwrap();
            rp.stream.synchronize().unwrap();
            for out in [false, true] {
                let (rows_total, _, _, _) = packed.matvec_shape(out);
                packed.launch_matvec_block(out, false, BLOCK).unwrap();
                rp.launch_matvec_block(out, false, BLOCK).unwrap();
                packed.stream.synchronize().unwrap();
                rp.stream.synchronize().unwrap();
                let mut base = vec![0f32; rows_total];
                let mut got = vec![0f32; rows_total];
                packed
                    .stream
                    .memcpy_dtoh(if out { &packed.y } else { &packed.proj }, &mut base)
                    .unwrap();
                rp.stream
                    .memcpy_dtoh(if out { &rp.y } else { &rp.proj }, &mut got)
                    .unwrap();
                assert!(base.iter().any(|v| *v != 0.0), "packed came back all zero");
                let bad = got
                    .iter()
                    .zip(&base)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count();
                println!(
                    "qkrp {ty:?} {} bits differing {bad}/{rows_total}",
                    if out { "out" } else { "proj" }
                );
                assert_eq!(bad, 0, "{ty:?} repack is not bit-identical (out={out})");
            }
        }
    }

    /// Solo A/B of the Q6_K and Q5_K repacked layouts against the packed
    /// kernels at the real shapes: three interleaved rounds with the launch
    /// order reversed each round, a 20-launch ramp, 30 launches per arm, one
    /// activation in both arms and the outputs compared bit-for-bit after every
    /// round (a wrong launch otherwise reads as a suspiciously fast arm).
    #[test]
    #[ignore = "perf bench, requires CUDA hardware and an exclusive GPU"]
    fn bench_qk_repack_ab_solo() {
        use std::time::Instant;
        let c = real_cfg();
        let inner = c.ssm_dt_rank * c.ssm_state;
        let it = 30usize;
        for ty in [GgmlType::Q6_K, GgmlType::Q5_K] {
            let mut w = real_weights(&c, ty);
            w.qkv_gate = kpacked(ty, w.qkv_gate.rows(), c.hidden, 11);
            w.out = kpacked(ty, c.hidden, inner, 18);
            let mut packed = CudaDelta::new_impl(&c, &w, 1 << 30, false, false).unwrap();
            let mut rp = CudaDelta::new_impl(&c, &w, 1 << 30, false, true).unwrap();
            packed.stage_mode = 0;
            rp.stage_mode = 0;
            let xv: Vec<f32> = (0..c.hidden)
                .map(|i| (((i * 37) % 101) as f32 - 50.0) / 50.0)
                .collect();
            packed.stream.memcpy_htod(&xv, &mut packed.x).unwrap();
            rp.stream.memcpy_htod(&xv, &mut rp.x).unwrap();
            let vv: Vec<f32> = (0..inner)
                .map(|i| (((i * 53) % 97) as f32 - 48.0) / 48.0)
                .collect();
            packed.stream.memcpy_htod(&vv, &mut packed.value).unwrap();
            rp.stream.memcpy_htod(&vv, &mut rp.value).unwrap();
            packed.stream.synchronize().unwrap();
            rp.stream.synchronize().unwrap();
            for out in [false, true] {
                let name = if out { "out" } else { "proj" };
                let (rows, _cols, row_bytes, _) = packed.matvec_shape(out);
                let mib = (rows * row_bytes as usize) as f64 / 1048576.0;
                for _ in 0..20 {
                    packed.launch_matvec_block(out, false, BLOCK).unwrap();
                    rp.launch_matvec_block(out, false, BLOCK).unwrap();
                }
                packed.stream.synchronize().unwrap();
                rp.stream.synchronize().unwrap();
                let mut worst = [0f64; 2];
                for round in 0..3 {
                    let order: [&str; 2] = if round % 2 == 0 {
                        ["packed", "repack"]
                    } else {
                        ["repack", "packed"]
                    };
                    for arm in order {
                        let (g, idx) = if arm == "packed" {
                            (&mut packed, 0)
                        } else {
                            (&mut rp, 1)
                        };
                        g.stream.synchronize().unwrap();
                        let t = Instant::now();
                        for _ in 0..it {
                            g.launch_matvec_block(out, false, BLOCK).unwrap();
                        }
                        g.stream.synchronize().unwrap();
                        let us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
                        worst[idx] = worst[idx].max(us);
                        println!(
                            "QKRP {ty:?} {name} r{round} {arm:<6} {us:8.1} us {:6.1} GB/s ({mib:.1} MiB)",
                            mib * 1048576.0 / (us * 1e3)
                        );
                    }
                    // Same buffers, same activation: the outputs must agree.
                    let (rows_total, _, _, _) = packed.matvec_shape(out);
                    let mut base = vec![0f32; rows_total];
                    let mut got = vec![0f32; rows_total];
                    packed
                        .stream
                        .memcpy_dtoh(if out { &packed.y } else { &packed.proj }, &mut base)
                        .unwrap();
                    rp.stream
                        .memcpy_dtoh(if out { &rp.y } else { &rp.proj }, &mut got)
                        .unwrap();
                    let bad = got
                        .iter()
                        .zip(&base)
                        .filter(|(p, q)| p.to_bits() != q.to_bits())
                        .count();
                    assert_eq!(bad, 0, "{ty:?} {name} r{round} arms disagree");
                }
                println!(
                    "QKRP {ty:?} {name} worst-case speedup {:.2}x",
                    worst[0] / worst[1]
                );
            }
        }
    }
}
