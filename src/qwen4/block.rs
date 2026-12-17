//! The assembled Qwen4 forward: embedding, then every block in order, then the
//! output hyper-connection and lm head.
//!
//! The authority is transformers' `Qwen4ExpTextModel.forward` and
//! `Qwen4ExpTextDecoderLayer.forward` (`modeling_qwen4_exp.py`). The flow is
//! reference-stated:
//!
//! 1. The token embedding row, repeated once per hyper-connection stream
//!    (`hidden_states.repeat(1, 1, hc_count)`).
//! 2. Per block, in order: the PLE delta on the streams
//!    (`hidden_states + ple(...)`) when the block owns a PLE layer, then the
//!    attention half - hyper-connection mix into the sublayer, attention or
//!    DeltaNet, hyper-connection apply - and the same mix / run / apply for the
//!    MoE half.
//! 3. The output hyper-connection (`hyper_connection_mixer`, built with
//!    `use_combine=False`, so it only mixes) and the lm head.
//!
//! Inferred or local conventions:
//!
//! - `Qwen4Config::ple_layers` is read here as zero-based block indices, the
//!   same index `Qwen4Model::load` uses to name `blk.<i>.ple_*`; the reference's
//!   `ple_layer_ids` are one-based.
//! - The reference keeps the PLE token context in the cache (conv state 2);
//!   [`ModelState`] keeps the last `ple_ngram` tokens itself.
//! - The MTP (`nextn`) head is not part of this forward: the reference's
//!   `Qwen4ExpForCausalLM` ignores `mtp.*` on load, and its forward only runs
//!   the decoder layers plus the lm head.

use crate::cache::ExpertCache;
use crate::config::Config;
use crate::qwen4::{
    attention, deltanet, hc, moe, ple, Hc, LayerKind, Qwen4Config, Qwen4Layer, Qwen4Model,
};

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Phase timings for `SPILE_PROFILE`, in seconds: attention half, MoE half,
/// output head. Accumulated across positions and reset when read.
static TIMES: OnceLock<Mutex<[f64; 3]>> = OnceLock::new();

fn times() -> &'static Mutex<[f64; 3]> {
    TIMES.get_or_init(|| Mutex::new([0.0; 3]))
}

/// Sub-phase timers inside the attention half (and its MoE mirror), in seconds.
/// Only touched when `SPILE_PROFILE` is set; each call site is one
/// `Instant::now()` pair around work that already exists.
pub(crate) const SUB_SLOTS: usize = 12;
pub(crate) const SUB_PLE: usize = 0;
pub(crate) const SUB_ATTN_MIX: usize = 1;
pub(crate) const SUB_ATTN_COMPUTE: usize = 2;
pub(crate) const SUB_ATTN_APPLY: usize = 3;
pub(crate) const SUB_EMBED: usize = 4;
pub(crate) const SUB_MOE_MIX: usize = 5;
pub(crate) const SUB_MOE_COMPUTE: usize = 6;
pub(crate) const SUB_MOE_APPLY: usize = 7;
/// The half of `attn.compute` spent in recurrent (DeltaNet) blocks, and the
/// half spent in full-attention blocks. A chunked prefill runs both per token,
/// so this is what says whether the delta scan or the attention cache walk
/// owns the layer cost.
pub(crate) const SUB_DELTA: usize = 8;
pub(crate) const SUB_ATTN_FULL: usize = 9;
/// Inside `moe.compute`: the chunk's router logits plus the shared expert, and
/// the routed (per-expert or grouped) half.
pub(crate) const SUB_MOE_ROUTE: usize = 10;
pub(crate) const SUB_MOE_ROUTED: usize = 11;

/// The names, in slot order, as the profile printout labels them.
const SUB_NAMES: [&str; SUB_SLOTS] = [
    "ple",
    "attn.mix",
    "attn.compute",
    "attn.apply",
    "embed",
    "moe.mix",
    "moe.compute",
    "moe.apply",
    "attn.delta",
    "attn.full",
    "moe.route",
    "moe.routed",
];

static SUBTIMES: OnceLock<Mutex<[f64; SUB_SLOTS]>> = OnceLock::new();

fn subtimes() -> &'static Mutex<[f64; SUB_SLOTS]> {
    SUBTIMES.get_or_init(|| Mutex::new([0.0; SUB_SLOTS]))
}

/// How many token forwards the timers above have covered.
static FORWARDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn add_sub(local: &[f64; SUB_SLOTS]) {
    let mut t = subtimes().lock().unwrap();
    for (dst, v) in t.iter_mut().zip(local) {
        *dst += v;
    }
    FORWARDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// `Some(Instant)` when `SPILE_PROFILE` is on, cached so the check is one
/// atomic load. `moe` has no `ModelState` to read the switch from, so the
/// chunk-level sub-phase timers it fills read the same variable here.
pub(crate) fn prof_now() -> Option<Instant> {
    static ON: OnceLock<bool> = OnceLock::new();
    ON.get_or_init(|| std::env::var_os("SPILE_PROFILE").is_some())
        .then(Instant::now)
}

/// Accumulate `secs` into sub-phase `slot` (the caller already gated on
/// [`prof_now`], so this only runs under `SPILE_PROFILE`).
pub(crate) fn prof_add(slot: usize, secs: f64) {
    subtimes().lock().unwrap()[slot] += secs;
}

/// Read and reset the phase timers: `[attn, moe, head]` seconds.
///
/// Under `SPILE_PROFILE` this also prints the sub-phase table of the attention
/// half (ms per token over the forwards since the last reset), which is what
/// tells host-side glue apart from the device steps it waits on.
pub fn take_times() -> [f64; 3] {
    let mut t = times().lock().unwrap();
    let out = *t;
    *t = [0.0; 3];
    drop(t);
    let sub = *subtimes().lock().unwrap();
    *subtimes().lock().unwrap() = [0.0; SUB_SLOTS];
    let n = FORWARDS.swap(0, std::sync::atomic::Ordering::Relaxed);
    if n > 0 && out.iter().sum::<f64>() > 0.0 {
        let per_ms = |v: f64| v * 1e3 / n as f64;
        let accounted = sub[SUB_PLE..=SUB_ATTN_APPLY].iter().sum::<f64>();
        eprintln!("  attn sub-phases over {n} forwards (ms/token):");
        for (slot, name) in SUB_NAMES.iter().enumerate() {
            eprintln!("    {name:<14} {:7.2}", per_ms(sub[slot]));
        }
        eprintln!(
            "    {:<14} {:7.2}",
            "attn.other",
            per_ms(out[0] - accounted).max(0.0)
        );
    }
    let advised = PREFETCHED.swap(0, std::sync::atomic::Ordering::Relaxed);
    if advised > 0 {
        let issues = PREFETCH_ISSUES.swap(0, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "  readahead: {:.1} MiB advised over {issues} layer windows",
            advised as f64 / (1u64 << 20) as f64
        );
    }
    out
}

/// Bytes of tensor windows the readahead thread has advised, and how many
/// windows that was, for the `SPILE_PROFILE` readout.
static PREFETCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PREFETCH_ISSUES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether next-layer readahead is on: `SPILE_PREFETCH=0` (or `off`) disables.
fn prefetch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SPILE_PREFETCH").ok().as_deref(),
            Some("0") | Some("off")
        )
    })
}

/// Smallest chunk (in tokens) the readahead may advise for, default 64
/// (`SPILE_PREFETCH_MIN`).
///
/// The advice is `MADV_WILLNEED` over a layer's whole expert tensor window
/// (~313 MiB), which is only a good trade when the chunk is large enough that
/// the layer's routed rows are a real fraction of it. A short prompt (5
/// tokens, the usual CLI decode probe) still runs one chunk through 39 layers,
/// and advising 12.2 GiB of experts to stream has nothing to overlap with: it
/// just walks the page cache and evicts the weights and KV the decode right
/// after the prompt needs, which measured 4.75 tok/s base / 7.58 qact with the
/// advice on against 9.44 / 7.13 with `SPILE_PREFETCH=0`. At chunk >= 256 a
/// cold prefill still gains ~19%, so the gate sits well below that.
fn prefetch_min() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("SPILE_PREFETCH_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64)
    })
}

/// Next-layer expert-weight readahead for chunked prefill.
///
/// A prefill streams every layer's expert tensors front to back once per chunk.
/// On the serving box the checkpoint (26 GiB) is larger than RAM (15.7 GB, no
/// swap), so the next layer's rows are partly still on the device when its turn
/// comes and arrive as major faults in the middle of the routed matvecs -- the
/// same binary swings 43.4 to 91.6 ms per chunk-layer with page-cache state.
/// Issuing `MADV_WILLNEED` for layer `i + 1` while layer `i` computes turns that
/// into a read the kernel runs concurrently with the math.
///
/// One worker thread fed plain byte ranges: the prefill loop sends three ranges
/// per layer and never waits, and the advice changes page-cache policy only,
/// never the bytes a kernel reads, so a prefetched prefill stays bit-identical.
struct ReadAhead {
    tx: Option<std::sync::mpsc::Sender<Vec<crate::tensor::MappedRange>>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl ReadAhead {
    /// Start the worker, or a `ReadAhead` that does nothing when `on` is false.
    fn new(on: bool) -> Self {
        if !on {
            return Self {
                tx: None,
                worker: None,
            };
        }
        let (tx, rx) = std::sync::mpsc::channel::<Vec<crate::tensor::MappedRange>>();
        let spawned = std::thread::Builder::new()
            .name("spile-readahead".into())
            .spawn(move || {
                use std::sync::atomic::Ordering::Relaxed;
                // Ends when the prefill drops the sender.
                for ranges in rx {
                    let mut bytes = 0usize;
                    for r in &ranges {
                        bytes += r.willneed();
                    }
                    PREFETCHED.fetch_add(bytes as u64, Relaxed);
                    PREFETCH_ISSUES.fetch_add(1, Relaxed);
                }
            });
        match spawned {
            Ok(worker) => Self {
                tx: Some(tx),
                worker: Some(worker),
            },
            // A thread we cannot start is not a prefill failure: the layers
            // fault their pages in exactly as they would without the hint.
            Err(_) => Self {
                tx: None,
                worker: None,
            },
        }
    }

    /// Start the read for `layer`'s routed experts. Never blocks the caller.
    fn issue(&self, layer: &Qwen4Layer) {
        let Some(tx) = self.tx.as_ref() else {
            return;
        };
        let ranges: Vec<_> = [
            &layer.moe.gate_exps,
            &layer.moe.up_exps,
            &layer.moe.down_exps,
        ]
        .into_iter()
        .filter_map(|q| q.mapped_range())
        .collect();
        if ranges.is_empty() {
            return;
        }
        let _ = tx.send(ranges);
    }
}

impl Drop for ReadAhead {
    fn drop(&mut self) {
        // Close the channel first: the worker drains what it has and exits, so
        // the join cannot hang on a queue that is still open.
        self.tx = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Per-layer carry-over of one sequence: a growing KV cache for every
/// full-attention block, a DeltaNet state for every recurrent block, the
/// recent token history PLE hashes, and the expert cache the MoE reads through.
pub struct ModelState {
    // Speculative first-layer state is private until both verifier and caller agree.
    prefix: Option<(u32, deltanet::DeltaState, Vec<f32>)>,
    reused: usize,
    draft: Option<super::mtp::Draft>,
    draft_internal: bool,
    failed: bool,
    capacity: usize,
    layers: Vec<LayerState>,
    /// The last `ple_ngram` tokens, oldest first: what PLE hashes for the
    /// current position (the reference keeps the same window in its cache).
    tokens: Vec<u32>,
    /// Hot experts kept in RAM; a miss pages them in from the model mapping.
    expert_cache: ExpertCache,
    /// Routed experts resident on CUDA, when `SPILE_CUDA_EXPERT_MB` enabled
    /// them. `None` is the plain CPU path.
    #[cfg(feature = "cuda")]
    cuda_experts: Option<moe::CudaExpertMoE>,
    /// Hyper-connection projections resident on CUDA (`SPILE_CUDA_HC_MB`,
    /// default off): two heads per block, indexed `layer * 2 + (attn|ffn)`.
    /// `None` until the first step attempts placement; an empty vector means
    /// placement was attempted and nothing was placed.
    #[cfg(feature = "cuda")]
    hc_gpu: Option<Vec<Option<HcGpu>>>,
    /// The PLE short-convolution history.
    ple_conv: ple::PleConvState,
    /// The startup environment this state was built under: the chunk size, the
    /// profiling switch and the placement budgets all come from here, so no
    /// path below reads `std::env` (see [`crate::config`]).
    config: Config,
}

/// One layer's restorable state inside a [`StateSnapshot`].
enum LayerSnap {
    Recurrent(deltanet::DeltaState),
    Attention(attention::Snapshot),
    /// A DeltaNet block resident on the CUDA device: its conv window and
    /// delta-rule state, copied off the device when the snapshot was taken
    /// (see [`crate::cuda_delta::CudaDelta::export_state`]).
    #[cfg(feature = "cuda")]
    CudaRecurrent(crate::cuda_delta::CudaDeltaState),
}

/// A restorable copy of a sequence's mutable state; see
/// [`ModelState::snapshot_state`].
pub struct StateSnapshot {
    layers: Vec<LayerSnap>,
    tokens: Vec<u32>,
    ple_conv: ple::PleConvState,
}

/// One block's carry-over: exactly one of the two, matching the layer kind.
enum LayerState {
    #[cfg(feature = "gpu")]
    Vulkan(Box<crate::gpu::Delta>),
    #[cfg(feature = "cuda")]
    Cuda(Box<crate::cuda_delta::CudaDelta>),
    /// A full-attention block resident on the device, K/V cache included.
    #[cfg(feature = "cuda")]
    CudaAttn(Box<crate::cuda_attention::CudaAttn>),
    Recurrent(deltanet::DeltaState),
    Attention(attention::AttnCache),
}

/// One hyper-connection's two resident projections: the `down_inject` down
/// window (`lowrank` rows, split into its own tensor at placement) and `up`.
#[cfg(feature = "cuda")]
pub(crate) struct HcGpu {
    down: crate::cuda::CudaHead,
    up: crate::cuda::CudaHead,
}

/// Split the `down_inject` down rows into their own tensor and upload it, then
/// upload `up`. Budget is the running device allowance, decremented in place.
#[cfg(feature = "cuda")]
fn place_hc(dev: &crate::cuda::CudaDevice, hc: &Hc, budget: &mut usize) -> Result<HcGpu, String> {
    let lowrank = hc.up.cols();
    let dim = hc.down_inject.cols();
    let rows = hc.down_inject.rows();
    if lowrank == 0 || hc.up.rows() != dim || rows < lowrank {
        return Err("hyper-connection shape has no resident projection".into());
    }
    let row_bytes = hc.down_inject.data().len() / rows;
    let need = row_bytes
        .checked_mul(lowrank)
        .ok_or("hyper-connection down window overflows")?;
    let window = crate::tensor::Qt::from_parts(
        hc.down_inject.ty(),
        lowrank,
        dim,
        hc.down_inject.data()[..need].to_vec(),
    )
    .ok_or("hyper-connection down window is not a whole number of rows")?;
    let down = dev.head(&window, *budget)?;
    *budget = (*budget).saturating_sub(down.device_bytes());
    let up = dev.head(&hc.up, *budget)?;
    *budget = (*budget).saturating_sub(up.device_bytes());
    Ok(HcGpu { down, up })
}

impl ModelState {
    pub fn reused_prefixes(&self) -> usize {
        self.reused
    }
    /// The environment this state was built under.
    pub fn config(&self) -> &Config {
        &self.config
    }
    /// Attach the startup [`Config`]: the prefill chunk, the profiling switch
    /// and the hyper-connection budget are read from it instead of the
    /// environment.
    pub fn with_config(mut self, config: Config) -> Self {
        self.config = config;
        self
    }
    pub fn enable_mtp(&mut self, model: &Qwen4Model, half: bool) -> Result<(), &'static str> {
        if !self.tokens.is_empty() {
            return Err("MTP must start at position zero");
        }
        self.draft = Some(super::mtp::Draft::new(model, self.capacity, half)?);
        Ok(())
    }
    pub fn draft_stats(&self) -> Option<&crate::spec::AcceptStats> {
        self.draft.as_ref().map(|d| &d.stats)
    }

    /// Capture the draft KV history so a rejected suffix can be rewound.
    ///
    /// The batched-verification loop takes this *before* proposing a chain and
    /// hands it back to [`draft_restore`] once it knows how many draft tokens
    /// the target kept. `None` when MTP is off, so the caller needs no separate
    /// enabled check.
    pub fn draft_snapshot(&self) -> Option<super::mtp::KvSnapshot> {
        self.draft.as_ref().map(super::mtp::Draft::snapshot_kv)
    }

    /// Draft `depth` tokens ahead of `token`, one NextN step per token.
    ///
    /// Each step commits the draft block's own output stream, so step `i + 1`
    /// sees the token step `i` produced. Returns fewer than `depth` tokens when
    /// the draft head runs out of stream or hits the cache bound.
    pub fn draft_chain(&mut self, model: &Qwen4Model, token: u32, depth: usize) -> Vec<u32> {
        self.draft
            .as_mut()
            .map_or_else(Vec::new, |d| d.propose_chain(model, token, depth))
    }

    /// Advance the draft history by one committed token, without proposing.
    /// See [`super::mtp::Draft::advance`].
    pub fn draft_advance(&mut self, model: &Qwen4Model, token: u32) {
        if let Some(d) = self.draft.as_mut() {
            d.advance(model, token);
        }
    }

    /// Rewind the draft KV history to `snap`.
    pub fn draft_restore(&mut self, snap: &super::mtp::KvSnapshot) {
        if let Some(d) = self.draft.as_mut() {
            d.restore_kv(snap);
        }
    }

    /// Rewind only the draft KV history, keeping the latest committed stream
    /// (the form the decode-loop verification needs; see
    /// [`super::mtp::Draft::restore_kv_history`]).
    pub fn draft_restore_history(&mut self, snap: &super::mtp::KvSnapshot) {
        if let Some(d) = self.draft.as_mut() {
            d.restore_kv_history(snap);
        }
    }

    /// Whether a projecting step proposes one token itself. Depth-K mode in
    /// the CLI turns this off and drives the draft from the decode loop;
    /// prefill steps (no projection) always advance the draft history.
    pub fn set_draft_internal(&mut self, on: bool) {
        self.draft_internal = on;
    }
    pub fn check(&self) -> Result<(), &'static str> {
        if self.failed {
            Err("DeltaNet device state lost; restart sequence on CPU")
        } else {
            Ok(())
        }
    }

    /// Place whole recurrent blocks before the first token. Weights and history share one device.
    #[cfg(feature = "gpu")]
    pub fn offload_delta(
        &mut self,
        model: &Qwen4Model,
        mut budget: usize,
    ) -> Result<usize, String> {
        if !self.tokens.is_empty() {
            return Err("cannot migrate a live sequence".into());
        }
        let (dev, queue) = crate::gpu::open()?;
        let mut plans = vec![];
        for (i, layer) in model.layers.iter().take(self.layers.len()).enumerate() {
            let Some(w) = &layer.linear else { continue };
            let Some(bytes) = crate::gpu::Delta::bytes(&model.cfg, w) else {
                continue;
            };
            if bytes > budget {
                continue;
            }
            match crate::gpu::Delta::new(&model.cfg, w, &dev, &queue) {
                Ok(plan) => {
                    plans.push((i, plan));
                    budget -= bytes;
                }
                // Keep the blocks placed so far; a low-VRAM box gets partial
                // residency instead of none.
                Err(e) => {
                    eprintln!("DeltaNet placement stopped at layer {i}: {e}");
                    break;
                }
            }
        }
        let n = plans.len();
        if n == 0 {
            return Err("no recurrent block fits".into());
        }
        for (i, plan) in plans {
            self.layers[i] = LayerState::Vulkan(Box::new(plan));
        }
        Ok(n)
    }

    /// Place whole recurrent blocks on CUDA before the first token. Weights
    /// and history share one device; placement is partial on failure, like
    /// the Vulkan path.
    #[cfg(feature = "cuda")]
    pub fn offload_cuda_delta(
        &mut self,
        model: &Qwen4Model,
        mut budget: usize,
    ) -> Result<usize, String> {
        if !self.tokens.is_empty() {
            return Err("cannot migrate a live sequence".into());
        }
        let mut plans = vec![];
        for (i, layer) in model.layers.iter().take(self.layers.len()).enumerate() {
            let Some(w) = &layer.linear else { continue };
            let Some(bytes) = crate::cuda_delta::CudaDelta::bytes(&model.cfg, w) else {
                continue;
            };
            if bytes > budget {
                continue;
            }
            match crate::cuda_delta::CudaDelta::new(&model.cfg, w, budget) {
                Ok(plan) => {
                    plans.push((i, plan));
                    budget -= bytes;
                }
                Err(e) => {
                    eprintln!("CUDA DeltaNet placement stopped at layer {i}: {e}");
                    break;
                }
            }
        }
        let n = plans.len();
        if n == 0 {
            return Err("no recurrent block fits on CUDA".into());
        }
        for (i, plan) in plans {
            self.layers[i] = LayerState::Cuda(Box::new(plan));
        }
        Ok(n)
    }

    /// Place whole full-attention blocks on CUDA before the first token: the
    /// packed q/k/v/o weights and the whole `ctx`-row K/V cache stay resident,
    /// so one token step moves only the block input and the block output
    /// across the bus. Placement is partial, like the DeltaNet paths.
    ///
    /// A layer whose shape [`crate::cuda_attention::CudaAttn::bytes`] refuses
    /// stays on the CPU: that covers a sparse-indexer config (where
    /// `attention::forward` drops keys the device would attend to, so the two
    /// paths would silently disagree), a non-power-of-two context, and shapes
    /// outside the kernel's bounds. `Err` only when nothing was placed.
    #[cfg(feature = "cuda")]
    pub fn offload_cuda_attention(
        &mut self,
        model: &Qwen4Model,
        mut budget: usize,
    ) -> Result<usize, String> {
        if !self.tokens.is_empty() {
            return Err("cannot migrate a live sequence".into());
        }
        // CudaAttn kernels want a power-of-two context; round the capacity
        // up (its KV buffers are sized for the rounded value, positions
        // only ever reach the true capacity).
        let ctx = self.capacity.next_power_of_two().max(2);
        let budget0 = budget;
        let mut plans = vec![];
        for (i, layer) in model.layers.iter().take(self.layers.len()).enumerate() {
            if !matches!(self.layers[i], LayerState::Attention(_)) {
                continue;
            }
            let Some(w) = &layer.full else { continue };
            let Some(bytes) = crate::cuda_attention::CudaAttn::bytes(&model.cfg, w, ctx) else {
                continue;
            };
            if bytes > budget {
                continue;
            }
            match crate::cuda_attention::CudaAttn::new(&model.cfg, w, ctx, budget) {
                Ok(plan) => {
                    plans.push((i, plan));
                    budget -= bytes;
                }
                // Keep the blocks placed so far; a low-VRAM box gets partial
                // residency instead of none.
                Err(e) => {
                    eprintln!("CUDA attention placement stopped at layer {i}: {e}");
                    break;
                }
            }
        }
        let n = plans.len();
        if n == 0 {
            return Err("no attention block fits on CUDA".into());
        }
        // Placement evidence: how much of the budget these blocks took, that
        // the resident rotary tables are part of it, and which queue the steps
        // will run on. `SPILE_DEVICE_TOKEN_MB` is read once, process-wide.
        eprintln!(
            "CUDA attention placement: {n} layers resident, {:.1} MB of {:.1} MB (rotary tables resident), {}",
            (budget0 - budget) as f64 / (1 << 20) as f64,
            budget0 as f64 / (1 << 20) as f64,
            if crate::cuda::token_stream_shared() {
                "shared per-token stream"
            } else {
                "per-layer stream"
            }
        );
        for (i, plan) in plans {
            self.layers[i] = LayerState::CudaAttn(Box::new(plan));
        }
        Ok(n)
    }
    /// Place the hyper-connection projections on CUDA (`SPILE_CUDA_HC_MB`).
    ///
    /// Each site needs two resident matrices: the `down` rows of
    /// `down_inject` — a *window* of a stacked tensor, copied into its own
    /// `Qt` here because the kernel can only address row 0 of what it is
    /// given — and the `up` matrix. Partial placement is allowed: a site that
    /// does not fit keeps the CPU projection.
    #[cfg(feature = "cuda")]
    pub fn offload_cuda_hc(&mut self, model: &Qwen4Model, budget: usize) -> Result<usize, String> {
        let dev = crate::cuda::CudaDevice::open()?;
        let mut left = budget;
        let mut slots = Vec::with_capacity(self.layers.len() * 2);
        let mut placed = 0;
        let mut bytes = 0usize;
        for layer in model.layers.iter().take(self.layers.len()) {
            for hc in [&layer.hc_attn, &layer.hc_ffn] {
                match place_hc(&dev, hc, &mut left) {
                    Ok(slot) => {
                        bytes += slot.down.device_bytes() + slot.up.device_bytes();
                        slots.push(Some(slot));
                        placed += 1;
                    }
                    Err(e) => {
                        if slots.iter().all(Option::is_none) {
                            eprintln!("CUDA hc placement stopped at the first site: {e}");
                        }
                        slots.push(None);
                    }
                }
            }
        }
        eprintln!(
            "CUDA hc: {placed} of {} sites resident, {:.1} MB device ({:.1} MB left of {} MB)",
            slots.len(),
            bytes as f64 / (1 << 20) as f64,
            left as f64 / (1 << 20) as f64,
            budget / (1 << 20)
        );
        self.hc_gpu = Some(slots);
        Ok(placed)
    }

    /// One hyper-connection mix: the resident site's CUDA pair when placement
    /// succeeded, otherwise [`hc::mix_with_norm`]. Any device failure latches
    /// that site back to the CPU for the rest of the run.
    ///
    /// Returns the mixed hidden vector and the grouped RMS norm of `stream`,
    /// which [`hc::apply_with_norm`] then reuses: the decode step always
    /// follows this call with an apply over the same, still unmodified stream,
    /// and the apply would otherwise recompute the identical norm. Both paths
    /// hand back exactly what their own `norm_streams_into` wrote, so the
    /// arithmetic downstream is unchanged.
    fn hc_mix(
        &mut self,
        cfg: &Qwen4Config,
        hc: &Hc,
        stream: &[f32],
        site: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        #[cfg(feature = "cuda")]
        if let Some(slots) = self.hc_gpu.as_mut() {
            if let Some(plan) = slots.get_mut(site).and_then(Option::as_mut) {
                if let Some((x, xn)) = hc::mix_cuda(cfg, hc, stream, &mut plan.down, &mut plan.up) {
                    return (x, xn);
                }
            }
            if slots.get(site).is_some_and(Option::is_some) {
                eprintln!(
                    "CUDA hc mix failed at site {site}; CPU fallback for the rest of the run"
                );
                slots[site] = None;
            }
        }
        let _ = site;
        hc::mix_with_norm(cfg, hc, stream)
    }

    /// Attempt the hyper-connection placement once, from the startup
    /// [`Config`]'s `SPILE_CUDA_HC_MB`. Absent or unparsable leaves every site
    /// on the CPU (the default).
    #[cfg(feature = "cuda")]
    fn ensure_hc_gpu(&mut self, model: &Qwen4Model) {
        if self.hc_gpu.is_some() {
            return;
        }
        match self.config.cuda_hc_mb.bytes() {
            Some(bytes) => {
                if let Err(e) = self.offload_cuda_hc(model, bytes) {
                    eprintln!("CUDA hc placement unavailable: {e}");
                    self.hc_gpu = Some(Vec::new());
                }
            }
            None => self.hc_gpu = Some(Vec::new()),
        }
    }

    /// A fresh state for one sequence: `ctx` positions of KV cache per
    /// full-attention block, zeroed DeltaNet states, empty token history and
    /// the default expert cache.
    pub fn new(model: &Qwen4Model, ctx: usize) -> Self {
        Self::with_expert_cache(model, ctx, 1024 * 1024 * 1024)
    }

    /// As [`ModelState::new`], with a given expert-cache budget in bytes
    /// (0 keeps no experts, every read goes to the model mapping).
    pub fn with_expert_cache(model: &Qwen4Model, ctx: usize, expert_cache_bytes: usize) -> Self {
        Self::with_kv(model, ctx, expert_cache_bytes, false)
    }

    /// Persistent attention payload only, excluding scratch, recurrent state and weights.
    pub fn kv_bytes(cfg: &super::Qwen4Config, ctx: usize, half: bool) -> Option<usize> {
        Self::kv_bytes_with_mtp(cfg, ctx, half, false)
    }
    pub fn kv_bytes_with_mtp(
        cfg: &super::Qwen4Config,
        ctx: usize,
        half: bool,
        mtp: bool,
    ) -> Option<usize> {
        let row = cfg
            .n_kv_heads
            .checked_mul(cfg.head_dim)?
            .checked_mul(if half { 4 } else { 8 })?;
        let mut bytes = 0usize;
        for i in 0..cfg
            .n_layers
            .checked_sub(if mtp { 0 } else { cfg.n_nextn })?
        {
            if cfg.layer_kind(i) == LayerKind::Attention {
                let ratio = cfg.compress_ratios.get(i).copied().unwrap_or(0) as usize;
                let pools = ctx.checked_div(ratio).unwrap_or(0).checked_add(1)?;
                bytes = bytes
                    .checked_add(ctx.checked_mul(row)?)?
                    .checked_add(pools.checked_mul(cfg.indexer_key_dim)?.checked_mul(4)?)?;
            }
        }
        Some(bytes)
    }

    pub fn with_kv(model: &Qwen4Model, ctx: usize, expert_cache_bytes: usize, half: bool) -> Self {
        let cfg = &model.cfg;
        assert!(ctx > 0, "the attention cache needs at least one position");
        let layers = (0..cfg.n_layers.saturating_sub(cfg.n_nextn))
            .map(|i| match cfg.layer_kind(i) {
                LayerKind::Recurrent => LayerState::Recurrent(deltanet::DeltaState::new(cfg, i)),
                LayerKind::Attention => {
                    LayerState::Attention(attention::AttnCache::for_layer(cfg, ctx, i, half))
                }
            })
            .collect();
        let mut expert_cache = ExpertCache::new(expert_cache_bytes);
        expert_cache.adaptive(cfg.n_layers, cfg.n_experts);
        Self {
            capacity: ctx,
            failed: false,
            draft: None,
            draft_internal: true,
            prefix: None,
            reused: 0,
            layers,
            tokens: Vec::with_capacity(cfg.ple_ngram.max(1)),
            expert_cache,
            #[cfg(feature = "cuda")]
            cuda_experts: None,
            #[cfg(feature = "cuda")]
            hc_gpu: None,
            ple_conv: ple::PleConvState::new(cfg),
            config: Config::default(),
        }
    }

    /// Hit/miss counters of the expert cache so far.
    pub fn expert_cache_stats(&self) -> crate::cache::CacheStats {
        self.expert_cache.stats()
    }

    /// Keep routed experts resident on CUDA, over `bytes` of device weights
    /// (`SPILE_CUDA_EXPERT_MB`). Fails only when a CUDA context cannot be
    /// created; the registry itself falls back per block, so a later device
    /// error never fails generation.
    #[cfg(feature = "cuda")]
    pub fn enable_cuda_experts(&mut self, bytes: usize) -> Result<(), String> {
        self.cuda_experts = Some(moe::CudaExpertMoE::new(bytes)?);
        Ok(())
    }

    /// CUDA expert registry counters, when the device path is enabled.
    #[cfg(feature = "cuda")]
    pub fn cuda_expert_stats(&self) -> Option<crate::cuda_expert::RegistryStats> {
        self.cuda_experts.as_ref().map(moe::CudaExpertMoE::stats)
    }

    /// Shrink (or slowly regrow) the expert-cache budget for the caller's
    /// available-memory figure, keeping `reserve` bytes for the OS.
    pub fn expert_cache_pressure(&mut self, available: usize, reserve: usize) {
        self.expert_cache.pressure(available, reserve);
    }

    /// Capture the sequence state at the current position (recurrent states,
    /// attention caches, token window, PLE history) so a later request with
    /// a common token prefix can resume instead of re-prefilling. The expert
    /// weight cache is excluded (pure cache; restoring it is never required
    /// for correctness).
    ///
    /// GPU-placed DeltaNet blocks are included: their conv window and delta
    /// state are copied to the host here ([`LayerSnap::CudaRecurrent`]), which
    /// is a constant-size copy per layer and does not grow with the sequence.
    /// The capture is therefore only restorable into a state whose layers sit
    /// in the same placement; see [`restore_state_checked`](Self::restore_state_checked).
    /// `None` for any other device-resident layer (`CudaAttn`, Vulkan), whose
    /// state this API still cannot see, and on a device copy failure.
    pub fn snapshot_state(&self) -> Option<StateSnapshot> {
        self.snapshot_layers(true)
    }

    /// The speculative-verification capture: the recoverable part of the state
    /// only, with every attention KV rewind represented as a *length*, not a
    /// copy (see [`attention::AttnCache::snapshot`]).
    ///
    /// A batched verify forward consumes `K + 1` positions before it knows how
    /// many of them the target keeps. Attention is position-indexed, so a
    /// rewind is a truncation; the recurrent blocks (CPU `DeltaState` clone,
    /// CUDA `CudaDeltaState` export) cannot be truncated and are copied here.
    /// Per layer that copy is constant-size, which is why this is the form the
    /// decode loop can afford once per verified batch while
    /// [`snapshot_state`](Self::snapshot_state) - whose K/V rows grow with the
    /// sequence - is not.
    ///
    /// `None` when any block is device-resident in a form with no rollback
    /// ([`LayerState::CudaAttn`]): a verify forward that cannot be rewound
    /// must not run.
    pub fn snapshot_light(&self) -> Option<StateSnapshot> {
        self.snapshot_layers(false)
    }

    fn snapshot_layers(&self, full_kv: bool) -> Option<StateSnapshot> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            match l {
                LayerState::Recurrent(s) => layers.push(LayerSnap::Recurrent(s.clone())),
                LayerState::Attention(c) => layers.push(LayerSnap::Attention(if full_kv {
                    c.snapshot_full()
                } else {
                    c.snapshot()
                })),
                #[cfg(feature = "cuda")]
                LayerState::Cuda(d) => {
                    layers.push(LayerSnap::CudaRecurrent(d.export_state().ok()?))
                }
                #[cfg(any(feature = "gpu", feature = "cuda"))]
                _ => return None,
            }
        }
        Some(StateSnapshot {
            layers,
            tokens: self.tokens.clone(),
            ple_conv: self.ple_conv.clone(),
        })
    }

    /// Restore a [`snapshot_state`] capture into this state (which must be
    /// the same model with the same capacity).
    ///
    /// A capture is only applicable to the placement it came from: a
    /// device-resident DeltaNet block takes a [`LayerSnap::CudaRecurrent`] and
    /// a CPU block takes a [`LayerSnap::Recurrent`], and the reverse in each
    /// case is a mismatch. Panics on a mismatch (the form the serve prefix
    /// cache relies on to switch itself off rather than resume a sequence with
    /// half of its state stale); [`restore_state_checked`](Self::restore_state_checked)
    /// is the non-panicking form.
    pub fn restore_state(&mut self, snap: &StateSnapshot) {
        assert!(
            self.restore_state_checked(snap),
            "snapshot does not fit this state: layer placement or shape differs"
        );
    }

    /// [`restore_state`](Self::restore_state) with the placement check
    /// surfaced instead of panicking: `false` when any layer of `snap` was
    /// captured in a different placement (or shape) than this state runs it
    /// in. The token window and PLE history are only committed when every
    /// layer took its state, so a rejected snapshot never leaves the sequence
    /// half-resumed.
    pub fn restore_state_checked(&mut self, snap: &StateSnapshot) -> bool {
        if self.layers.len() != snap.layers.len() {
            return false;
        }
        let mut all = true;
        for (l, s) in self.layers.iter_mut().zip(&snap.layers) {
            match (l, s) {
                (LayerState::Recurrent(cur), LayerSnap::Recurrent(saved)) => {
                    *cur = saved.clone();
                }
                (LayerState::Attention(cur), LayerSnap::Attention(saved)) => {
                    cur.restore(saved);
                }
                #[cfg(feature = "cuda")]
                (LayerState::Cuda(d), LayerSnap::CudaRecurrent(saved)) => {
                    all &= d.import_state(saved).unwrap_or(false);
                }
                _ => all = false,
            }
        }
        if all {
            self.tokens.clone_from(&snap.tokens);
            self.ple_conv.clone_from(&snap.ple_conv);
        }
        all
    }
}

/// One stage of a forward: what the stream holds at a point in the block flow.
///
/// The names mirror the reference graph's tensor names (`hc_init`,
/// `ple_gated_value`, `hc_mixed`, `hc_combine`, `l_last`, ...) so a dump can be
/// lined up against another implementation's per-node dump.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// The embedding, repeated per stream, before any block.
    HcInit,
    /// The PLE delta added to the streams (`ple_gated_value + ple_conv_out`).
    PleDelta,
    /// The attention half's mix into the sublayer (`hc_mixed`).
    AttnMix,
    /// The attention or DeltaNet output (`attn_output` / `linear_attn_out`).
    AttnOut,
    /// The streams after the attention half's scatter (`hc_combine`).
    AttnCombine,
    /// The MoE half's mix into the sublayer.
    FfnMix,
    /// The MoE output (`ffn_out`).
    FfnOut,
    /// The streams after the MoE half's scatter (`l_last`).
    FfnCombine,
    /// The output hyper-connection mix, before the lm head.
    ResultNorm,
    /// The vocabulary logits (`result_output`).
    ResultOutput,
}

impl Stage {
    /// The dump name, as `SPILE_DUMP_STAGES` prints it.
    pub fn name(self) -> &'static str {
        match self {
            Stage::HcInit => "hc_init",
            Stage::PleDelta => "ple_delta",
            Stage::AttnMix => "attn_mix",
            Stage::AttnOut => "attn_out",
            Stage::AttnCombine => "attn_combine",
            Stage::FfnMix => "ffn_mix",
            Stage::FfnOut => "ffn_out",
            Stage::FfnCombine => "ffn_combine",
            Stage::ResultNorm => "result_norm",
            Stage::ResultOutput => "result_output",
        }
    }
}

/// Where a forward hands its stages to, when it wants them.
///
/// The callback gets the stage, the index it belongs to (the block index for
/// per-block stages, the sequence position for the global ones) and the values.
pub type StageSink<'a> = Option<&'a mut dyn FnMut(Stage, usize, &[f32])>;

/// One token through the whole model: its vocabulary logits.
///
/// `token` is the current token id and `pos` its position in the sequence; the
/// caches in `st` must hold exactly the previous `pos` positions (`st` is what
/// [`ModelState::new`] returned after `pos` forwards).
pub fn forward(model: &Qwen4Model, token: u32, pos: usize, st: &mut ModelState) -> Vec<f32> {
    forward_with_stages(model, token, pos, st, None)
}

/// As [`forward`], handing every stage of the flow to `sink` (when given).
///
/// The stages are the same points the reference graph names: per block the
/// attention mix, the attention output and the combined streams, then the MoE
/// mix, output and combined streams; the final mix and the logits once at the end.
#[allow(clippy::too_many_lines)]
pub fn forward_with_stages(
    model: &Qwen4Model,
    token: u32,
    pos: usize,
    st: &mut ModelState,
    sink: StageSink<'_>,
) -> Vec<f32> {
    step(model, token, pos, st, sink, true)
}

/// Advance all state without computing unused prompt logits.
pub fn prefill_token(model: &Qwen4Model, token: u32, pos: usize, st: &mut ModelState) {
    step(model, token, pos, st, None, false);
}

/// The chunk length [`prefill_tokens`] uses unless `SPILE_PREFILL_CHUNK` says
/// otherwise.
pub const PREFILL_CHUNK: usize = 64;

/// The chunk length [`prefill_tokens`] uses when `SPILE_PREFILL_CHUNK` is
/// unset on the int8-activation arm.
///
/// Grouping the routed experts only pays once an expert's group is wide enough
/// to clear the `matmul_rows` int8-activation floor (`MIN_QUANT_ACT_ROWS`), so
/// the quant-act arm wants a wider chunk: measured on the 3050 at 512-token
/// prefill (RAYON 6, ids `18cddd26e7` at every setting) grouped chunk 64 is
/// 17.13 tok/s, 128 is 17.78, 256 is 18.32 versus 16.27 for the per-token
/// default. The f32 arm keeps [`PREFILL_CHUNK`].
pub const PREFILL_CHUNK_QACT: usize = 256;

/// The chunk length a prefill takes when `SPILE_PREFILL_CHUNK` is unset.
fn default_chunk(qact: bool) -> usize {
    if qact {
        PREFILL_CHUNK_QACT
    } else {
        PREFILL_CHUNK
    }
}

/// The default prefill chunk for `model`: the int8-activation arm uses the
/// wider [`PREFILL_CHUNK_QACT`], the f32 arm [`PREFILL_CHUNK`].
pub fn default_prefill_chunk(model: &Qwen4Model) -> usize {
    let qact = model
        .layers
        .iter()
        .any(|l| l.moe.gate_exps.wants_quant_act());
    default_chunk(qact)
}

/// Advance the state over a whole prompt, chunk by chunk, and return the
/// logits of the last token of `tokens` (empty when `tokens` is empty).
///
/// This is the batched form of calling [`prefill_token`] per token: the
/// sequence-independent projections (the hyper-connection mix/apply down and up
/// projections, the MoE router and the shared expert, and the delta/attention
/// projections that only see the block input) run as a matmul over the chunk's
/// rows, so each weight row is read from the page cache once per chunk instead
/// of once per token. The routed experts are grouped by expert across the
/// chunk ([`moe::Routed::Grouped`]), so an expert's weights are read once per
/// chunk rather than once per token that picked it. Everything that carries
/// state across tokens stays sequential and in order: the PLE window and short
/// conv, the DeltaNet conv history and delta-rule state, the KV append and
/// rope.
///
/// The structure is layer-outer / token-inner, which is what makes the batching
/// legal: at layer `i` the input of every chunk token is already final, because
/// layer `i` runs for all of them before layer `i + 1` starts, and each token
/// keeps its own stream buffer through the chunk.
///
/// Every batch projection is the same `dot_row` the per-token path calls, with
/// the same per-token operand order, so the resulting state and logits are
/// bit-identical to the sequential path (see `chunked_prefill_matches_sequential`
/// in this module's tests).
///
/// MTP drafting is per token and position-sensitive, so a state with a draft
/// head falls back to the sequential path (the draft is off in `spile serve`).
pub fn prefill_tokens(
    model: &Qwen4Model,
    tokens: &[u32],
    start_pos: usize,
    st: &mut ModelState,
) -> Vec<f32> {
    prefill_tokens_with(model, tokens, start_pos, st, None)
}

/// [`prefill_tokens`] with the routed-expert strategy pinned instead of read
/// from `SPILE_PREFILL_GROUPED`: `Some(true)` groups the chunk's picks by
/// expert, `Some(false)` keeps the per-token loop, `None` follows the
/// environment. Only the benchmark and the equivalence tests need to override.
pub fn prefill_tokens_with(
    model: &Qwen4Model,
    tokens: &[u32],
    start_pos: usize,
    st: &mut ModelState,
    grouped: Option<bool>,
) -> Vec<f32> {
    prefill_core(model, tokens, start_pos, st, grouped, None)
}

/// The batched verify forward of speculative decoding: one pass over the whole
/// chunk `[last, d1 .. dK]`, returning the target's greedy token *after every
/// row* instead of only the last one.
///
/// Row `j`'s argmax is what the target would have emitted had it stopped after
/// `tokens[j]`, so the longest run of `tokens[j + 1] == argmax(row j)` is
/// exactly the set of draft tokens a sequential decode would have produced.
/// The tokens come from the same [`prefill_core`] the chunked prefill uses -
/// same layer loop, same per-token state order, same `dot_row` summation - so
/// each row is the bit-identical value a single-token forward would return
/// (see `chunked_prefill_matches_sequential`).
///
/// The chunk must fit in one prefill chunk so every row runs at `start_pos`
/// relative to a single base, and the caller must have taken a
/// [`ModelState::snapshot_light`] if it intends to rewind: this advances the
/// state by `tokens.len()` positions unconditionally.
pub fn verify_tokens(
    model: &Qwen4Model,
    tokens: &[u32],
    start_pos: usize,
    st: &mut ModelState,
) -> Vec<u32> {
    if tokens.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(tokens.len());
    let chunk = st.config.prefill_chunk.unwrap_or(PREFILL_CHUNK);
    assert!(
        tokens.len() <= chunk,
        "a verify batch must fit one prefill chunk ({} > {})",
        tokens.len(),
        chunk
    );
    let logits = prefill_core(model, tokens, start_pos, st, None, Some(&mut out));
    debug_assert_eq!(out.len(), tokens.len(), "every row is projected");
    let _ = logits;
    out
}

fn prefill_core(
    model: &Qwen4Model,
    tokens: &[u32],
    start_pos: usize,
    st: &mut ModelState,
    grouped: Option<bool>,
    mut collect: Option<&mut Vec<u32>>,
) -> Vec<f32> {
    if tokens.is_empty() {
        return Vec::new();
    }
    let qact = model
        .layers
        .iter()
        .any(|l| l.moe.gate_exps.wants_quant_act());
    let mode = match grouped {
        Some(true) => moe::Routed::Grouped,
        Some(false) => moe::Routed::PerToken,
        // Default: follow the arm, exactly like `moe::forward_chunk`. Grouped
        // only pays under the int8 activation kernels (an expert group at
        // chunk 64 holds ~2 tokens, so on the f32 path grouping turns the
        // 0.96 MB expert window's rows into a per-chunk decode for two dots:
        // measured 6.3 grouped vs 12.0 per-token at chunk 64 on the 3050,
        // while `SPILE_QUANT_ACT=1` flips it to 17.13 grouped vs 16.27
        // per-token and 18.32 at chunk 256). `SPILE_PREFILL_GROUPED=0/1`
        // still overrides either way.
        None => match std::env::var("SPILE_PREFILL_GROUPED").as_deref() {
            Ok("0") => moe::Routed::PerToken,
            Ok(_) => moe::Routed::Grouped,
            Err(_) if qact => moe::Routed::Grouped,
            Err(_) => moe::Routed::PerToken,
        },
    };
    let cfg = &model.cfg;
    if st.failed {
        return Vec::new();
    }
    if st.draft.is_some() && collect.is_none() {
        let (head, tail) = tokens.split_at(tokens.len() - 1);
        for (i, &token) in head.iter().enumerate() {
            prefill_token(model, token, start_pos + i, st);
            if st.failed {
                return Vec::new();
            }
        }
        return forward(model, tail[0], start_pos + tokens.len() - 1, st);
    }
    assert_eq!(
        st.layers.len(),
        model.layers.len().saturating_sub(cfg.n_nextn),
        "the state belongs to another model"
    );
    let chunk = st
        .config
        .prefill_chunk
        .unwrap_or_else(|| default_chunk(qact));
    let hidden = cfg.hidden;
    let hc_dim = cfg.hc_count * hidden;
    let n_decoder = cfg.n_layers.saturating_sub(cfg.n_nextn);
    let window = cfg.ple_ngram.max(1);
    let prof = st.config.profile;
    // A speculative first-block prefix belongs to a projecting step; prefill
    // never projects, so it is dropped (it is only a saved recomputation).
    st.prefix = None;

    let mut logits = Vec::new();
    let mut history = st.tokens.clone();
    // One readahead thread for this prefill; dropped (and joined) on return.
    // A copied model has no mapping to advise, so it skips the thread, and so
    // does a prefill whose chunks all sit under the size gate (a short prompt
    // is one such chunk; advising its layers would only thrash the cache).
    let readahead = ReadAhead::new(
        prefetch_on()
            && tokens.len().min(chunk) >= prefetch_min()
            && model
                .layers
                .first()
                .is_some_and(|l| l.moe.gate_exps.mapped_range().is_some()),
    );
    // Sub-phase accumulation for `SPILE_PROFILE`. The sequential `step` fills
    // these per token; the chunked path had no readout at all, which is why its
    // slowdown was never attributed to a phase.
    let mut sub = [0.0f64; SUB_SLOTS];
    let chunks = tokens.len().div_ceil(chunk);

    for (ci, part) in tokens.chunks(chunk).enumerate() {
        let base = start_pos + ci * chunk;
        let n = part.len();
        assert!(base + n <= st.capacity, "position past the context");
        // The PLE window of every token of the chunk, oldest first (the window
        // `step` would have left in `st.tokens` after pushing each token).
        let mut windows: Vec<Vec<u32>> = Vec::with_capacity(n);
        for &token in part {
            assert!((token as usize) < cfg.vocab, "token id past the vocabulary");
            if history.len() == window {
                history.remove(0);
            }
            history.push(token);
            windows.push(history.clone());
        }

        // The embedding row of every chunk token, repeated per stream.
        let t_emb = prof.then(Instant::now);
        let mut streams = vec![0.0f32; n * hc_dim];
        let mut emb = vec![0.0f32; hidden];
        for (j, &token) in part.iter().enumerate() {
            model.token_embd.row(token as usize, &mut emb);
            for s in streams[j * hc_dim..(j + 1) * hc_dim].chunks_exact_mut(hidden) {
                s.copy_from_slice(&emb);
            }
        }
        if let Some(t0) = t_emb {
            sub[SUB_EMBED] += t0.elapsed().as_secs_f64();
        }

        // Every block, in order: the chunk rows of a layer are all final before
        // the next layer reads them.
        for (i, layer) in model.layers.iter().enumerate().take(n_decoder) {
            // Start the next layer's expert read while this one computes. The
            // last layer of a chunk wraps to layer 0, so the next chunk's first
            // layer is already in flight instead of stalling at the top.
            let next = if i + 1 < n_decoder {
                Some(i + 1)
            } else if ci + 1 < chunks {
                Some(0)
            } else {
                None
            };
            if let Some(next) = next {
                // A short chunk (the prompt-tail chunk of a large prefill, or
                // a whole small prompt) touches too few rows of a layer to pay
                // for streaming its ~313 MiB window: skip the advice and let
                // those rows fault in normally.
                if n >= prefetch_min() {
                    readahead.issue(&model.layers[next]);
                }
            }
            let t_attn = prof.then(Instant::now);
            if cfg.ple_layers.contains(&(i as u32)) {
                for j in 0..n {
                    let delta = ple::forward(
                        cfg,
                        &model.ple,
                        &windows[j],
                        &streams[j * hc_dim..(j + 1) * hc_dim],
                        base + j,
                        &mut st.ple_conv,
                    );
                    for (s, d) in streams[j * hc_dim..(j + 1) * hc_dim].iter_mut().zip(&delta) {
                        *s += d;
                    }
                }
            }
            if let Some(t0) = t_attn {
                sub[SUB_PLE] += t0.elapsed().as_secs_f64();
            }

            let t_mix = prof.then(Instant::now);
            // The norm of `streams` is what `apply_batch` below would compute
            // again over the same (unchanged) streams, so hand it forward.
            let (x, xn) = hc::mix_batch_with_norm(cfg, &layer.hc_attn, &streams, n);
            if let Some(t0) = t_mix {
                sub[SUB_ATTN_MIX] += t0.elapsed().as_secs_f64();
            }
            let t_cmp = prof.then(Instant::now);
            let kind = cfg.layer_kind(i);
            let mut y = vec![0.0f32; n * hidden];
            // Chunked prefill for a device-resident DeltaNet block: the input and
            // output projections do not read the recurrent state, so they run
            // over the whole chunk and only the conv / delta rule / gate stay
            // sequential (inside the kernel, in token order). The rows are
            // bit-identical to the per-token loop below, which stays in charge
            // for every other device, and for a plan without the chunked
            // kernels.
            #[cfg(feature = "cuda")]
            let chunked = if n > 1 && kind == LayerKind::Recurrent {
                match (&mut st.layers[i], layer.linear.as_ref()) {
                    (LayerState::Cuda(plan), Some(w)) => match plan.run_chunk(w, &x, n) {
                        Some(rows) => {
                            y = rows;
                            true
                        }
                        None => {
                            st.failed = true;
                            return Vec::new();
                        }
                    },
                    _ => false,
                }
            } else {
                false
            };
            #[cfg(not(feature = "cuda"))]
            let chunked = false;
            // A chunk of CPU full-attention rows projects q/k/v/o once for the
            // whole chunk instead of once per token: the per-token call
            // re-reads the layer's weights (~20 MB) for every row, which is
            // what held prefill at ~10 tok/s. `forward_chunk` is bit-identical
            // to the loop below (it batches only the projections; norms,
            // rotary, the cache append, the indexer and the core stay
            // per token). Device-resident layers keep their own plan.
            if n > 1
                && kind == LayerKind::Attention
                && matches!(&st.layers[i], LayerState::Attention(_))
            {
                let LayerState::Attention(cache) = &mut st.layers[i] else {
                    unreachable!("the layer state was just matched")
                };
                let w = layer
                    .full
                    .as_ref()
                    .expect("an attention block has full-attention weights");
                y = attention::forward_chunk(cfg, w, &x, n, base, cache);
            } else if !chunked {
                for j in 0..n {
                    let xj = &x[j * hidden..(j + 1) * hidden];
                    let pos = base + j;
                    let out = match (&mut st.layers[i], kind) {
                        #[cfg(feature = "gpu")]
                        (LayerState::Vulkan(plan), LayerKind::Recurrent) => {
                            plan.run(layer.linear.as_ref().unwrap(), xj)
                        }
                        #[cfg(feature = "cuda")]
                        (LayerState::Cuda(plan), LayerKind::Recurrent) => {
                            plan.run(layer.linear.as_ref().unwrap(), xj)
                        }
                        #[cfg(feature = "cuda")]
                        (LayerState::CudaAttn(plan), LayerKind::Attention) => plan.step(xj, pos),
                        (LayerState::Attention(cache), LayerKind::Attention) => {
                            let w = layer
                                .full
                                .as_ref()
                                .expect("an attention block has full-attention weights");
                            Some(attention::forward(cfg, w, xj, pos, cache))
                        }
                        (LayerState::Recurrent(state), LayerKind::Recurrent) => {
                            let w = layer
                                .linear
                                .as_ref()
                                .expect("a recurrent block has DeltaNet weights");
                            Some(deltanet::forward(cfg, w, xj, state))
                        }
                        _ => unreachable!("the layer state and the layer kind disagree"),
                    };
                    let Some(out) = out else {
                        st.failed = true;
                        return Vec::new();
                    };
                    y[j * hidden..(j + 1) * hidden].copy_from_slice(&out);
                }
            }
            if let Some(t0) = t_cmp {
                let secs = t0.elapsed().as_secs_f64();
                sub[SUB_ATTN_COMPUTE] += secs;
                match kind {
                    LayerKind::Recurrent => sub[SUB_DELTA] += secs,
                    LayerKind::Attention => sub[SUB_ATTN_FULL] += secs,
                }
            }
            let t_apply = prof.then(Instant::now);
            streams = hc::apply_batch_with_norm(cfg, &layer.hc_attn, &streams, &y, n, &xn);
            if let Some(t0) = t_apply {
                sub[SUB_ATTN_APPLY] += t0.elapsed().as_secs_f64();
            }

            let t_ffn = prof.then(Instant::now);
            let (x, xn) = hc::mix_batch_with_norm(cfg, &layer.hc_ffn, &streams, n);
            if let Some(t0) = t_ffn {
                sub[SUB_MOE_MIX] += t0.elapsed().as_secs_f64();
            }
            let t_moe = prof.then(Instant::now);
            let y = moe::forward_chunk_mode(
                cfg,
                &layer.moe,
                &x,
                n,
                &mut st.expert_cache,
                i as u16,
                mode,
            );
            if let Some(t0) = t_moe {
                sub[SUB_MOE_COMPUTE] += t0.elapsed().as_secs_f64();
            }
            let t_apply = prof.then(Instant::now);
            streams = hc::apply_batch_with_norm(cfg, &layer.hc_ffn, &streams, &y, n, &xn);
            if let Some(t0) = t_apply {
                sub[SUB_MOE_APPLY] += t0.elapsed().as_secs_f64();
            }
            if let (Some(t0), Some(t1)) = (t_attn, t_ffn) {
                let now = Instant::now();
                let mut t = times().lock().unwrap();
                t[0] += (t1 - t0).as_secs_f64();
                t[1] += (now - t1).as_secs_f64();
            }
        }

        // A verify pass projects every row of its (single) chunk; a prefill
        // only needs the last, which is what the caller samples from.
        if let Some(out) = collect.as_deref_mut() {
            let t_head = prof.then(Instant::now);
            let mut mixed = vec![0.0f32; n * hidden];
            for j in 0..n {
                let x = hc::mix(
                    cfg,
                    &model.output_hc,
                    &streams[j * hc_dim..(j + 1) * hc_dim],
                );
                mixed[j * hidden..(j + 1) * hidden].copy_from_slice(&x);
            }
            let mut rows = vec![0.0f32; n * cfg.vocab];
            model.output.matmul_rows(0, cfg.vocab, &mixed, n, &mut rows);
            for row in rows.chunks_exact(cfg.vocab) {
                out.push(crate::model::argmax(row) as u32);
            }
            let last = (n - 1) * cfg.vocab;
            logits = rows[last..].to_vec();
            if let Some(t0) = t_head {
                times().lock().unwrap()[2] += t0.elapsed().as_secs_f64();
            }
        } else if ci + 1 == chunks {
            let t_head = prof.then(Instant::now);
            let last = &streams[(n - 1) * hc_dim..n * hc_dim];
            let x = hc::mix(cfg, &model.output_hc, last);
            logits = vec![0.0f32; cfg.vocab];
            model.output.matvec(&x, &mut logits);
            if let Some(t0) = t_head {
                times().lock().unwrap()[2] += t0.elapsed().as_secs_f64();
            }
        }
    }
    if prof {
        add_sub(&sub);
        // `add_sub` counts one forward per call, but a chunked call covers
        // `tokens.len()` token-forwards; keep the per-token denominator honest.
        FORWARDS.fetch_add(
            tokens.len() as u64 - 1,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    st.tokens = history;
    logits
}

fn step(
    model: &Qwen4Model,
    token: u32,
    pos: usize,
    st: &mut ModelState,
    mut sink: StageSink<'_>,
    project: bool,
) -> Vec<f32> {
    let cfg = &model.cfg;
    if st.failed {
        return Vec::new();
    }
    assert!((token as usize) < cfg.vocab, "token id past the vocabulary");
    assert!(pos < st.capacity, "position past the context");
    assert_eq!(
        st.layers.len(),
        model.layers.len().saturating_sub(cfg.n_nextn),
        "the state belongs to another model"
    );

    // Depth-K mode drives drafting from the decode loop and suppresses this
    // one-step proposal on projecting steps; prefill steps still advance the
    // draft history through it.
    let draft_internal = st.draft_internal;
    let proposal = st.draft.as_mut().and_then(|d| {
        (!project || draft_internal)
            .then(|| d.propose(model, token, project))
            .flatten()
    });
    // The PLE token window: the last `ple_ngram` tokens, oldest first. Pushed
    // before the blocks run, so the window ends at the current token.
    let window = cfg.ple_ngram.max(1);
    if st.tokens.len() == window {
        st.tokens.remove(0);
    }
    st.tokens.push(token);

    // 1. The token embedding row, one full copy per hyper-connection stream
    //    (the reference's `hidden_states.repeat(1, 1, hc_count)`).
    let prof = st.config.profile;
    // Sub-phase timers: local accumulators folded into the statics once per
    // forward, so the shared mutex is taken once and not once per block.
    let mut sub = [0.0f64; SUB_SLOTS];
    let t = prof.then(Instant::now);
    let mut stream = vec![0.0f32; cfg.hc_count * cfg.hidden];
    let mut emb = vec![0.0f32; cfg.hidden];
    model.token_embd.row(token as usize, &mut emb);
    for s in stream.chunks_exact_mut(cfg.hidden) {
        s.copy_from_slice(&emb);
    }
    if let Some(t) = t {
        sub[SUB_EMBED] += t.elapsed().as_secs_f64();
    }
    let mut skip = 0;
    if let Some((id, recurrent, residual)) = st.prefix.take() {
        if id == token && sink.is_none() {
            st.layers[0] = LayerState::Recurrent(recurrent);
            stream = residual;
            skip = 1;
            st.reused += 1;
        }
    }

    // 2. Every block, in order.
    // The MTP head is a separate block at the end: the lm-head forward runs
    // only the decoder layers (the reference ignores `mtp.*` in ForCausalLM).
    let n_decoder = cfg.n_layers.saturating_sub(cfg.n_nextn);
    // Hyper-connection placement is per sequence, attempted once on the first
    // step (`SPILE_CUDA_HC_MB`, default off).
    #[cfg(feature = "cuda")]
    st.ensure_hc_gpu(model);
    if let Some(sink) = sink.as_mut() {
        sink(Stage::HcInit, 0, &stream);
    }
    for (i, layer) in model.layers.iter().enumerate().take(n_decoder).skip(skip) {
        let t_attn = prof.then(Instant::now);
        // The PLE delta lands on the streams before the hyper-connections.
        if cfg.ple_layers.contains(&(i as u32)) {
            let t = prof.then(Instant::now);
            let delta = ple::forward(cfg, &model.ple, &st.tokens, &stream, pos, &mut st.ple_conv);
            for (s, d) in stream.iter_mut().zip(&delta) {
                *s += d;
            }
            if let Some(t) = t {
                sub[SUB_PLE] += t.elapsed().as_secs_f64();
            }
            if let Some(sink) = sink.as_mut() {
                sink(Stage::PleDelta, i, &stream);
            }
        }

        // The attention half: mix the streams down, run the attention or the
        // DeltaNet, scatter the output back into every stream.
        let t = prof.then(Instant::now);
        let (x, xn) = st.hc_mix(cfg, &layer.hc_attn, &stream, i * 2);
        if let Some(t) = t {
            sub[SUB_ATTN_MIX] += t.elapsed().as_secs_f64();
        }
        if let Some(sink) = sink.as_mut() {
            sink(Stage::AttnMix, i, &x);
        }
        let t = prof.then(Instant::now);
        // The kind is read up front so the same `attn.compute` measurement can
        // be split into the recurrent half and the full-attention half, exactly
        // as the chunked path does (the decode readout used to leave both at the
        // single bogus value they kept from earlier steps).
        let kind = cfg.layer_kind(i);
        let y = match (&mut st.layers[i], kind) {
            #[cfg(feature = "gpu")]
            (LayerState::Vulkan(plan), LayerKind::Recurrent) => {
                let Some(y) = plan.run(layer.linear.as_ref().unwrap(), &x) else {
                    st.failed = true;
                    return Vec::new();
                };
                y
            }
            #[cfg(feature = "cuda")]
            (LayerState::Cuda(plan), LayerKind::Recurrent) => {
                let Some(y) = plan.run(layer.linear.as_ref().unwrap(), &x) else {
                    st.failed = true;
                    return Vec::new();
                };
                y
            }
            (LayerState::Attention(cache), LayerKind::Attention) => {
                let w = layer
                    .full
                    .as_ref()
                    .expect("an attention block has full-attention weights");
                attention::forward(cfg, w, &x, pos, cache)
            }
            #[cfg(feature = "cuda")]
            (LayerState::CudaAttn(plan), LayerKind::Attention) => {
                // The device state owns its own `pos` and cache length; a
                // `None` means it can never serve this sequence again, so the
                // run fails instead of migrating back mid-stream (the DeltaNet
                // device arms do the same).
                let Some(y) = plan.step(&x, pos) else {
                    st.failed = true;
                    return Vec::new();
                };
                y
            }
            (LayerState::Recurrent(state), LayerKind::Recurrent) => {
                let w = layer
                    .linear
                    .as_ref()
                    .expect("a recurrent block has DeltaNet weights");
                deltanet::forward(cfg, w, &x, state)
            }
            _ => unreachable!("the layer state and the layer kind disagree"),
        };
        if let Some(t) = t {
            let secs = t.elapsed().as_secs_f64();
            sub[SUB_ATTN_COMPUTE] += secs;
            match kind {
                LayerKind::Recurrent => sub[SUB_DELTA] += secs,
                LayerKind::Attention => sub[SUB_ATTN_FULL] += secs,
            }
        }
        if let Some(sink) = sink.as_mut() {
            sink(Stage::AttnOut, i, &y);
        }
        let t = prof.then(Instant::now);
        stream = hc::apply_with_norm(cfg, &layer.hc_attn, &stream, &y, xn);
        if let Some(t) = t {
            sub[SUB_ATTN_APPLY] += t.elapsed().as_secs_f64();
        }
        if let Some(sink) = sink.as_mut() {
            sink(Stage::AttnCombine, i, &stream);
        }

        // The MoE half: the same mix / run / apply.
        let t_ffn = prof.then(Instant::now);
        let t = prof.then(Instant::now);
        let (x, xn) = st.hc_mix(cfg, &layer.hc_ffn, &stream, i * 2 + 1);
        if let Some(t) = t {
            sub[SUB_MOE_MIX] += t.elapsed().as_secs_f64();
        }
        if let Some(sink) = sink.as_mut() {
            sink(Stage::FfnMix, i, &x);
        }
        let t = prof.then(Instant::now);
        let y = {
            #[cfg(feature = "cuda")]
            {
                moe::forward_cached_ex(
                    cfg,
                    &layer.moe,
                    &x,
                    &mut st.expert_cache,
                    i as u16,
                    st.cuda_experts.as_mut(),
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                moe::forward_cached(cfg, &layer.moe, &x, &mut st.expert_cache, i as u16)
            }
        };
        if let Some(t) = t {
            sub[SUB_MOE_COMPUTE] += t.elapsed().as_secs_f64();
        }
        if let Some(sink) = sink.as_mut() {
            sink(Stage::FfnOut, i, &y);
        }
        let t = prof.then(Instant::now);
        stream = hc::apply_with_norm(cfg, &layer.hc_ffn, &stream, &y, xn);
        if let Some(t) = t {
            sub[SUB_MOE_APPLY] += t.elapsed().as_secs_f64();
        }
        if let Some(sink) = sink.as_mut() {
            sink(Stage::FfnCombine, i, &stream);
        }
        if let (Some(t0), Some(t1)) = (t_attn, t_ffn) {
            let now = Instant::now();
            let mut t = times().lock().unwrap();
            t[0] += (t1 - t0).as_secs_f64();
            t[1] += (now - t1).as_secs_f64();
        }
    }
    if prof {
        add_sub(&sub);
    }

    if !project {
        if let Some(d) = &mut st.draft {
            d.commit(stream);
        }
        return Vec::new();
    }
    // 3. The output hyper-connection mixes the streams once more
    //    (`hyper_connection_mixer`, built without the inject half), then the
    //    lm head projects to the vocabulary.
    let t_head = prof.then(Instant::now);
    let x = hc::mix(cfg, &model.output_hc, &stream);
    if let Some(d) = &mut st.draft {
        d.commit(stream);
    }
    if let Some(sink) = sink.as_mut() {
        sink(Stage::ResultNorm, pos, &x);
    }
    let mut logits = vec![0.0f32; cfg.vocab];
    // Overlap a predicted token's first block with verification. A cloned
    // recurrence makes rejection a drop, not a replay of the full context.
    let speculative = if let (Some(id), Some(LayerState::Recurrent(state))) =
        (proposal, st.layers.first())
    {
        if pos + 1 < st.capacity && sink.is_none() && !cfg.ple_layers.contains(&0) {
            let (_, prefix) = rayon::join(
                || model.output.matvec(&x, &mut logits),
                || {
                    let mut trial = state.clone();
                    let layer = &model.layers[0];
                    let mut e = vec![0.; cfg.hidden];
                    model.token_embd.row(id as usize, &mut e);
                    let mut r = e.repeat(cfg.hc_count);
                    let input = hc::mix(cfg, &layer.hc_attn, &r);
                    let y =
                        deltanet::forward(cfg, layer.linear.as_ref().unwrap(), &input, &mut trial);
                    r = hc::apply(cfg, &layer.hc_attn, &r, &y);
                    let input = hc::mix(cfg, &layer.hc_ffn, &r);
                    let y = moe::forward(cfg, &layer.moe, &input);
                    (id, trial, hc::apply(cfg, &layer.hc_ffn, &r, &y))
                },
            );
            Some(prefix)
        } else {
            None
        }
    } else {
        None
    };
    if speculative.is_none() {
        model.output.matvec(&x, &mut logits);
    }
    if let (Some(d), Some(candidate)) = (&mut st.draft, proposal) {
        let target = crate::model::argmax(&logits) as u32;
        if target == candidate {
            st.prefix = speculative;
        }
        d.stats
            .record(crate::spec::verify_greedy(&[candidate], &[target]), 1);
    }
    if let Some(t0) = t_head {
        times().lock().unwrap()[2] += t0.elapsed().as_secs_f64();
    }
    if let Some(sink) = sink.as_mut() {
        sink(Stage::ResultOutput, pos, &logits);
    }
    logits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use crate::qwen4::{FullAttn, Hc, LinearAttn, Moe, Ple, Qwen4Config, Qwen4Layer};
    use crate::tensor::Qt;

    #[test]
    fn prefill_preserves_next_logits() {
        let m = model();
        let mut a = ModelState::new(&m, 3);
        let mut b = ModelState::new(&m, 3);
        for p in 0..2 {
            forward(&m, 1, p, &mut a);
            prefill_token(&m, 1, p, &mut b);
        }
        assert_eq!(forward(&m, 2, 2, &mut a), forward(&m, 2, 2, &mut b));
    }

    /// The correctness gate for chunked prefill: a prompt longer than one chunk
    /// run through [`prefill_tokens_with`] must leave exactly the state and the
    /// next-token logits that the per-token `prefill_token` loop leaves, for
    /// both routed-expert strategies.
    fn check_chunked_prefill_matches_sequential(grouped: Option<bool>) {
        let m = model();
        // 70 tokens is more than one default chunk, so the chunk boundary (and
        // the position bookkeeping across it) is exercised.
        let prompt: Vec<u32> = (0..70).map(|i| (i * 3 % 4) as u32).collect();
        let ctx = 96;
        let last = prompt.len() - 1;

        let mut seq = ModelState::new(&m, ctx);
        for (pos, &token) in prompt[..last].iter().enumerate() {
            prefill_token(&m, token, pos, &mut seq);
        }
        let want = forward(&m, prompt[last], last, &mut seq);

        let mut chunked = ModelState::new(&m, ctx);
        let got = prefill_tokens_with(&m, &prompt, 0, &mut chunked, grouped);

        assert_eq!(
            want, got,
            "the chunked prefill logits differ from the sequential ones (grouped {grouped:?})"
        );
        // The carry-over state the next decode step reads must agree too.
        assert_eq!(
            recurring(&seq, 0),
            recurring(&chunked, 0),
            "the DeltaNet state after a chunked prefill differs"
        );
        assert_eq!(
            recurring(&seq, 2),
            recurring(&chunked, 2),
            "the second DeltaNet block's state differs"
        );
        assert_eq!(attn_len(&seq, 1), prompt.len());
        assert_eq!(attn_len(&chunked, 1), prompt.len());

        // ... and so must the step after it, which is the real gate.
        let a = forward(&m, 3, prompt.len(), &mut seq);
        let b = forward(&m, 3, prompt.len(), &mut chunked);
        assert_eq!(a, b, "the decode step after a chunked prefill differs");
    }

    #[test]
    fn chunked_prefill_matches_sequential() {
        // The default strategy (grouped) and the per-token ablation both have
        // to land on the sequential logits exactly.
        check_chunked_prefill_matches_sequential(Some(true));
        check_chunked_prefill_matches_sequential(Some(false));
        check_chunked_prefill_matches_sequential(None);
    }

    /// Grouped expert batching must be bit-identical to the per-token chunked
    /// path on prompts where tokens share experts and where they do not: a
    /// 2-expert top-1 router with 4 distinct token ids gives both cases inside
    /// one chunk, and the 70-token prompt crosses a chunk boundary.
    #[test]
    fn grouped_prefill_is_bit_identical_to_per_token() {
        let m = model();
        for prompt in [
            // Every token the same: one expert serves the whole chunk.
            vec![2u32; 20],
            // Alternating ids: the picks split across both experts.
            (0..20).map(|i| (i % 2) as u32).collect::<Vec<_>>(),
            // Longer than a chunk, with repeats across the boundary.
            (0..70).map(|i| (i * 5 % 4) as u32).collect::<Vec<_>>(),
        ] {
            let ctx = prompt.len() + 8;
            let mut per_token = ModelState::new(&m, ctx);
            let a = prefill_tokens_with(&m, &prompt, 0, &mut per_token, Some(false));
            let mut g = ModelState::new(&m, ctx);
            let b = prefill_tokens_with(&m, &prompt, 0, &mut g, Some(true));
            assert_eq!(
                a,
                b,
                "grouped logits differ for a {} token prompt",
                prompt.len()
            );
            assert_eq!(recurring(&per_token, 0), recurring(&g, 0));
            assert_eq!(per_token.tokens, g.tokens, "the PLE window diverged");
        }
    }

    /// A prefill interrupted mid-prompt must be resumable: chunking a prompt at
    /// an arbitrary split point is the same as prefilling the two halves.
    #[test]
    fn chunked_prefill_resumes_at_an_offset() {
        let m = model();
        let prompt: Vec<u32> = (0..41).map(|i| (i * 5 % 4) as u32).collect();
        let mut whole = ModelState::new(&m, 64);
        let want = prefill_tokens(&m, &prompt, 0, &mut whole);

        let mut split = ModelState::new(&m, 64);
        prefill_tokens(&m, &prompt[..17], 0, &mut split);
        let got = prefill_tokens(&m, &prompt[17..], 17, &mut split);
        assert_eq!(want, got, "a resumed chunked prefill differs");
        assert_eq!(
            recurring(&whole, 0),
            recurring(&split, 0),
            "the resumed DeltaNet state differs"
        );
    }

    /// A tiny but complete shape: hidden 4, 2 hyper-connection streams of
    /// lowrank 2, DeltaNet heads of width 2, one attention head of width 2,
    /// 2 experts of 2 rows, PLE at block 1 with one n-gram head.
    fn cfg() -> Qwen4Config {
        Qwen4Config {
            n_layers: 3,
            hidden: 4,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 2,
            value_dim: 2,
            rope_dim: 2,
            rope_sections: vec![1, 1, 0, 0],
            theta: 10_000.0,
            eps: 1e-6,
            n_experts: 2,
            n_experts_used: 1,
            ffn_expert: 2,
            ffn_shared: 2,
            n_nextn: 0,
            ssm_conv: 2,
            ssm_state: 2,
            ssm_groups: 1,
            ssm_dt_rank: 1,
            ssm_inner: 2,
            // Block 1 is the only full-attention block, 0 and 2 are recurrent.
            recurrent: vec![true, false, true],
            full_attn_interval: 2,
            hc_count: 2,
            hc_lowrank: 2,
            indexer_heads: 1,
            indexer_key_dim: 2,
            indexer_top_k: 8,
            compress_ratios: vec![1, 1, 1],
            ple_layers: vec![1],
            ple_ngram: 2,
            ple_heads_per_ngram: 1,
            ple_conv: 2,
            ple_eos: 0,
            ple_embd: 2,
            ctx: 8,
            vocab: 4,
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            ple_layer_multipliers: Vec::new(),
        }
    }

    /// An F32 tensor built value by value.
    fn qt(rows: usize, cols: usize, f: impl Fn(usize, usize) -> f32) -> Qt {
        let mut data = Vec::with_capacity(rows * cols * 4);
        for r in 0..rows {
            for c in 0..cols {
                data.extend_from_slice(&f(r, c).to_le_bytes());
            }
        }
        Qt::from_parts(GgmlType::F32, rows, cols, data).expect("f32 tensor of the right shape")
    }

    /// A small diagonal-ish tensor: `diag` on the wrapped diagonal, `off` elsewhere.
    fn band(rows: usize, cols: usize, diag: f32, off: f32) -> Qt {
        qt(rows, cols, |r, c| if r % cols == c { diag } else { off })
    }

    fn full_attn(hidden: usize) -> FullAttn {
        // One query head and one KV head of width 2, one indexer head of width 2.
        FullAttn {
            // q_proj emits [query, gate] per head: 2 * head_dim rows.
            q: band(4, hidden, 0.5, 0.05),
            k: band(2, hidden, 0.4, 0.03),
            v: band(2, hidden, 0.3, 0.02),
            o: band(hidden, 2, 0.5, 0.01),
            q_norm: vec![0.1; 2],
            k_norm: vec![0.1; 2],
            idx_q: band(2, hidden, 0.4, 0.01),
            idx_k: band(2, hidden, 0.4, 0.01),
            idx_q_norm: vec![0.1; 2],
            idx_k_norm: vec![0.1; 2],
        }
    }

    fn linear_attn() -> LinearAttn {
        // key_dim = ssm_groups * ssm_state = 2, value_dim = ssm_inner = 2,
        // conv_dim = 2 * key_dim + ssm_inner = 6.
        LinearAttn {
            qkv_gate: band(8, 4, 0.3, 0.02),
            conv1d: qt(6, 2, |_, c| if c == 1 { 0.5 } else { 0.1 }),
            a: vec![-0.5],
            beta_alpha: band(2, 4, 0.2, 0.01),
            dt_bias: vec![0.1],
            norm: vec![0.5, 0.5],
            out: band(4, 2, 0.4, 0.02),
        }
    }

    fn moe() -> Moe {
        Moe {
            gate_inp: band(2, 4, 0.3, 0.05),
            gate_inp_shexp: vec![0.1; 4],
            gate_exps: band(4, 4, 0.25, 0.02),
            up_exps: band(4, 4, 0.2, 0.03),
            down_exps: band(8, 2, 0.3, 0.01),
            gate_sh: band(2, 4, 0.2, 0.02),
            up_sh: band(2, 4, 0.2, 0.02),
            down_sh: band(4, 2, 0.3, 0.01),
        }
    }

    /// A hyper-connection over `cfg`'s streams with a given lowrank.
    fn hc(cfg: &Qwen4Config, lowrank: usize) -> Hc {
        let dim = cfg.hc_count * cfg.hidden;
        Hc {
            norm: vec![0.5; dim],
            up: band(dim, lowrank, 0.2, 0.01),
            down_inject: qt(lowrank + cfg.hc_count, dim, |r, c| {
                0.05 * ((r * 3 + c) % 5) as f32 - 0.1
            }),
        }
    }

    fn ple(cfg: &Qwen4Config) -> Ple {
        // One n-gram head of width 2, whose table is 5 rows (the first prime
        // after vocab 4).
        let hc_dim = cfg.hc_count * cfg.hidden;
        Ple {
            token_embd: qt(5, 2, |r, c| 0.1 * (r + c) as f32 - 0.3),
            key: band(hc_dim, 2, 0.2, 0.02),
            value: band(cfg.hidden, 2, 0.2, 0.02),
            conv1d: qt(hc_dim, cfg.ple_conv, |_, c| {
                if c + 1 == cfg.ple_conv {
                    0.3
                } else {
                    0.05
                }
            }),
            norm_conv: vec![0.5; hc_dim],
            norm_key: vec![0.5; hc_dim],
            norm_query: vec![0.5; hc_dim],
        }
    }

    /// A complete model over [`cfg`] with small non-zero F32 weights.
    fn model() -> Qwen4Model {
        model_with(cfg())
    }

    /// As [`model`], over a supplied config (so a test can vary the layer kinds
    /// or the per-layer compress ratios and get weights that match).
    fn model_with(cfg: Qwen4Config) -> Qwen4Model {
        let layers = (0..cfg.n_layers)
            .map(|i| {
                let (full, linear) = match cfg.layer_kind(i) {
                    LayerKind::Attention => (Some(full_attn(cfg.hidden)), None),
                    LayerKind::Recurrent => (None, Some(linear_attn())),
                };
                Qwen4Layer {
                    full,
                    linear,
                    moe: moe(),
                    hc_attn: hc(&cfg, cfg.hc_lowrank),
                    hc_ffn: hc(&cfg, cfg.hc_lowrank),
                }
            })
            .collect();
        Qwen4Model {
            token_embd: band(4, 4, 0.5, 0.1),
            output: band(4, 4, 0.4, 0.05),
            output_hc: hc(&cfg, cfg.hc_lowrank),
            ple: ple(&cfg),
            nextn: None,
            layers,
            unbound: vec![],
            cfg,
        }
    }

    /// The attention cache length of layer `i`, or a panic if it is not a
    /// full-attention block.
    fn attn_len(st: &ModelState, i: usize) -> usize {
        match &st.layers[i] {
            LayerState::Attention(c) => c.len(),
            _ => panic!("layer {i} is not a full-attention block"),
        }
    }

    /// A printable snapshot of the recurrent state of layer `i`.
    fn recurring(st: &ModelState, i: usize) -> String {
        match &st.layers[i] {
            LayerState::Recurrent(s) => format!("{s:?}"),
            _ => panic!("layer {i} is not a CPU recurrent block"),
        }
    }

    #[test]
    fn forward_gives_one_finite_logit_per_vocabulary_entry() {
        let model = model();
        let mut st = ModelState::new(&model, model.cfg.ctx);
        let logits = forward(&model, 1, 0, &mut st);
        assert_eq!(logits.len(), model.cfg.vocab);
        assert!(logits.iter().all(|v| v.is_finite()), "{logits:?}");
    }

    #[test]
    fn two_identical_runs_are_bit_identical() {
        let model = model();
        let mut a = ModelState::new(&model, model.cfg.ctx);
        let mut b = ModelState::new(&model, model.cfg.ctx);
        for (pos, token) in [2u32, 3, 0, 1].iter().enumerate() {
            let la = forward(&model, *token, pos, &mut a);
            let lb = forward(&model, *token, pos, &mut b);
            assert_eq!(la, lb, "the runs diverge at position {pos}");
        }
    }

    #[test]
    fn a_recurrent_state_changes_and_an_attention_cache_grows_by_one() {
        let model = model();
        let mut st = ModelState::new(&model, model.cfg.ctx);
        assert_eq!(attn_len(&st, 1), 0);
        let before = recurring(&st, 0);
        forward(&model, 2, 0, &mut st);
        // DeltaNet has no position input: any change to its state comes from
        // the token having been run.
        assert_ne!(
            recurring(&st, 0),
            before,
            "the DeltaNet state must carry the token"
        );
        assert_eq!(attn_len(&st, 1), 1);
        forward(&model, 3, 1, &mut st);
        assert_eq!(attn_len(&st, 1), 2);
    }

    #[test]
    fn a_continuation_does_not_change_an_earlier_logit() {
        let model = model();
        let prefix = [1u32, 2, 0];
        let mut alone = ModelState::new(&model, model.cfg.ctx);
        let mut at_end = Vec::new();
        for (pos, token) in prefix.iter().enumerate() {
            at_end = forward(&model, *token, pos, &mut alone);
        }
        for tail in [[3u32, 1], [0, 3]] {
            let mut st = ModelState::new(&model, model.cfg.ctx);
            let mut seen = Vec::new();
            for (pos, token) in prefix.iter().chain(tail.iter()).enumerate() {
                let logits = forward(&model, *token, pos, &mut st);
                if pos + 1 == prefix.len() {
                    seen = logits;
                }
            }
            assert_eq!(
                seen, at_end,
                "a different continuation changed the prefix logits"
            );
        }
    }

    #[test]
    fn the_stage_sink_sees_every_block_stage_in_order() {
        let model = model();
        let mut st = ModelState::new(&model, model.cfg.ctx);
        let mut seen: Vec<(Stage, usize, usize)> = Vec::new();
        let mut sink = |stage: Stage, pos: usize, values: &[f32]| {
            seen.push((stage, pos, values.len()));
        };
        forward_with_stages(&model, 1, 0, &mut st, Some(&mut sink));

        let mut want = vec![(Stage::HcInit, 0)];
        for i in 0..model.cfg.n_layers {
            // Block 1 owns the only PLE layer.
            if i == 1 {
                want.push((Stage::PleDelta, i));
            }
            want.extend([
                (Stage::AttnMix, i),
                (Stage::AttnOut, i),
                (Stage::AttnCombine, i),
                (Stage::FfnMix, i),
                (Stage::FfnOut, i),
                (Stage::FfnCombine, i),
            ]);
        }
        want.push((Stage::ResultNorm, 0));
        want.push((Stage::ResultOutput, 0));

        let got: Vec<(Stage, usize)> = seen.iter().map(|&(s, p, _)| (s, p)).collect();
        assert_eq!(
            got, want,
            "the stage sequence does not follow the block flow"
        );

        // The stream stages carry hc_count copies of the hidden width; the
        // sublayer stages (mix and output) carry one hidden vector.
        let hc_dim = model.cfg.hc_count * model.cfg.hidden;
        for &(stage, _, len) in &seen {
            let want_len = match stage {
                Stage::AttnMix
                | Stage::AttnOut
                | Stage::FfnMix
                | Stage::FfnOut
                | Stage::ResultNorm => model.cfg.hidden,
                Stage::ResultOutput => model.cfg.vocab,
                _ => hc_dim,
            };
            assert_eq!(len, want_len, "{stage:?} has the wrong width");
        }
    }

    #[test]
    fn the_stage_dump_does_not_change_the_logits() {
        let model = model();
        let mut plain = ModelState::new(&model, model.cfg.ctx);
        let mut dumped = ModelState::new(&model, model.cfg.ctx);
        let mut sink = |_: Stage, _: usize, _: &[f32]| {};
        for (pos, token) in [2u32, 3, 0, 1].iter().enumerate() {
            let a = forward(&model, *token, pos, &mut plain);
            let b = forward_with_stages(&model, *token, pos, &mut dumped, Some(&mut sink));
            assert_eq!(a, b, "the sink changed the forward at position {pos}");
        }
    }

    /// The resident CUDA attention block must land on the same logits as the
    /// CPU attention cache. Only layer 1's attention moves, so any divergence
    /// comes from that block alone.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA hardware and NVRTC"]
    fn cuda_attention_placement_matches_cpu_logits() {
        let model = model();
        let mut cpu = ModelState::new(&model, model.cfg.ctx);
        let mut gpu = ModelState::new(&model, model.cfg.ctx);
        let placed = gpu
            .offload_cuda_attention(&model, 256 << 20)
            .expect("CUDA attention placement");
        assert_eq!(placed, 1, "the fixture has one full-attention block");
        assert!(
            matches!(gpu.layers[1], LayerState::CudaAttn(_)),
            "layer 1 did not move to the device"
        );

        let mut worst = 0.0f32;
        for (pos, token) in [2u32, 3, 0, 1, 2].iter().enumerate() {
            let a = forward(&model, *token, pos, &mut cpu);
            let b = forward(&model, *token, pos, &mut gpu);
            gpu.check()
                .expect("the device attention state stayed healthy");
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(&b) {
                worst = worst.max((x - y).abs());
            }
        }
        println!("logits max abs divergence {worst:.3e}");
        assert!(worst < 5e-3, "logits diverged by {worst:.3e}");
    }

    /// A sparse-indexer config is only placeable when every attention layer agrees
    /// on its compress ratio: `CudaAttn` now reproduces `select_tokens` on the
    /// device, so uniform sparse shapes are accepted and mixed ones are refused
    /// (the device state holds one ratio for the whole model).
    ///
    /// This is the pure shape check `CudaAttn::bytes` makes, so it needs no
    /// device; the device-free `offload_cuda_attention` refusal for a mixed
    /// config follows from the same `None`.
    #[cfg(feature = "cuda")]
    #[test]
    fn mixed_compress_ratios_are_refused_by_the_cuda_attention_plan() {
        // Two attention blocks (0 and 1) and one recurrent block (2).
        let mixed = Qwen4Config {
            recurrent: vec![false, false, true],
            compress_ratios: vec![8, 4, 1],
            ..cfg()
        };
        let model = model_with(mixed);
        let layer = model.layers[1]
            .full
            .as_ref()
            .expect("layer 1 is an attention block");
        assert!(
            crate::cuda_attention::CudaAttn::bytes(&model.cfg, layer, model.cfg.ctx).is_none(),
            "a mixed-ratio config must not be planned for the device"
        );

        // The same shape with one ratio everywhere is representable: the
        // device attends exactly the keys `select_tokens` selects.
        let uniform = model_with(Qwen4Config {
            recurrent: vec![false, false, true],
            compress_ratios: vec![8, 8, 1],
            ..cfg()
        });
        let layer = uniform.layers[1]
            .full
            .as_ref()
            .expect("layer 1 is an attention block");
        assert!(
            crate::cuda_attention::CudaAttn::bytes(&uniform.cfg, layer, uniform.cfg.ctx).is_some(),
            "a uniform-ratio sparse config is placeable"
        );

        // And a device-free state still keeps its CPU caches when the plan
        // refuses: no migration happens without CUDA being asked.
        let st = ModelState::new(&model, model.cfg.ctx);
        assert!(
            matches!(st.layers[1], LayerState::Attention(_)),
            "layer 1 starts as a CPU attention cache"
        );
    }

    /// Prompt-processing wall time: sequential `prefill_token` per token versus
    /// [`prefill_tokens`], on a real checkpoint.
    ///
    /// Ignored by default because it needs a GGUF. Run it with the checkpoint
    /// named in the environment:
    ///
    /// ```text
    /// SPILE_CHUNK_BENCH_MODEL=/path/to/Qwen4-35B-A3B-IQ3_XXS.gguf \
    /// SPILE_CHUNK_BENCH_TOKENS=4096 \
    ///   cargo test --release --lib chunked_prefill_bench -- --ignored --nocapture
    /// ```
    ///
    /// It prints both wall times, the ratio, and the max abs logit difference
    /// between the two paths (which is 0 when they agree bit for bit).
    #[test]
    #[ignore = "needs a checkpoint in SPILE_CHUNK_BENCH_MODEL"]
    fn chunked_prefill_bench() {
        use crate::gguf::GgufFile;
        let Ok(path) = std::env::var("SPILE_CHUNK_BENCH_MODEL") else {
            eprintln!("chunked_prefill_bench: SPILE_CHUNK_BENCH_MODEL unset, skipping");
            return;
        };
        let n: usize = std::env::var("SPILE_CHUNK_BENCH_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096);
        let rounds: usize = std::env::var("SPILE_CHUNK_BENCH_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        let file = GgufFile::open(std::path::Path::new(&path)).expect("open the checkpoint");
        let g = file.parse().expect("parse the checkpoint");
        let model = Qwen4Model::load(&g, Some(file.mapping())).expect("bind the checkpoint");
        let ctx = n + 8;
        let prompt: Vec<u32> = (0..n)
            .map(|i| (i * 7919 % (model.cfg.vocab - 1)) as u32)
            .collect();

        // Three arms over the same prompt and the same fresh state each time:
        //   seq       - one forward per token (the sequential prefill)
        //   per-token - [`prefill_tokens_with`] with the routed experts still
        //               looping per token (`Routed::PerToken`)
        //   grouped   - [`prefill_tokens_with`] with the chunk's expert picks
        //               grouped by expert (`Routed::Grouped`)
        // The arms run interleaved (round-robin) so a page-cache or load drift
        // hits them all alike; the report gives every round and the best.
        let mut times = [[0.0f64; 3]; 8];
        let mut logits: Vec<Vec<f32>> = Vec::new();
        for row in times[..rounds.min(8)].iter_mut() {
            for (arm, slot) in row.iter_mut().enumerate() {
                let started = Instant::now();
                let (got, state) = match arm {
                    0 => {
                        let mut st = ModelState::new(&model, ctx);
                        for (pos, &token) in prompt[..n - 1].iter().enumerate() {
                            prefill_token(&model, token, pos, &mut st);
                        }
                        (forward(&model, prompt[n - 1], n - 1, &mut st), st)
                    }
                    1 => {
                        let mut st = ModelState::new(&model, ctx);
                        let got = prefill_tokens_with(&model, &prompt, 0, &mut st, Some(false));
                        (got, st)
                    }
                    _ => {
                        let mut st = ModelState::new(&model, ctx);
                        let got = prefill_tokens_with(&model, &prompt, 0, &mut st, Some(true));
                        (got, st)
                    }
                };
                *slot = started.elapsed().as_secs_f64();
                // Dump and reset the sub-phase table so each arm's breakdown
                // stands alone (the chunked arms had no readout before).
                if std::env::var_os("SPILE_PROFILE").is_some() {
                    eprintln!("  --- arm {arm} done ---");
                    let _ = take_times();
                }
                let stats = state.expert_cache_stats();
                assert!(stats.hits + stats.misses > 0);
                logits.push(got);
            }
        }
        let worst = logits[1..]
            .iter()
            .flat_map(|l| l.iter().zip(&logits[0]).map(|(a, b)| (a - b).abs()))
            .fold(0.0f32, f32::max);
        let best = |arm: usize| {
            times[..rounds.min(8)]
                .iter()
                .map(|row| row[arm])
                .fold(f64::INFINITY, f64::min)
        };
        let names = ["sequential", "chunked-per-token", "chunked-grouped"];
        for (arm, name) in names.iter().enumerate() {
            let per_round: Vec<String> = times[..rounds.min(8)]
                .iter()
                .map(|row| format!("{:.2}", row[arm]))
                .collect();
            println!(
                "prefill {n} tokens {name:>18}: best {:.3}s ({:.2} ms/token), rounds [{}]",
                best(arm),
                best(arm) * 1e3 / n as f64,
                per_round.join(", ")
            );
        }
        println!(
            "speedup vs sequential: per-token {:.2}x, grouped {:.2}x; grouped vs per-token {:.2}x; {}",
            best(0) / best(1),
            best(0) / best(2),
            best(1) / best(2),
            if worst == 0.0 {
                "logits bit-identical across all arms".to_string()
            } else {
                format!("max |dlogit| {worst:.3e}")
            }
        );
    }
}
