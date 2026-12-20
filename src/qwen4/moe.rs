//! The routed-expert MoE and its always-on shared expert.

use crate::cache::ExpertCache;
#[cfg(feature = "cuda")]
use crate::cuda_expert::{CudaExpertRegistry, RegistryStats};
use crate::ops::{silu, softmax};
use crate::quant::{dot_row, dot_row_q8_act, multi_q8_act_supported, GgmlType, Q8Act};
use crate::qwen4::{Moe, Qwen4Config};
use crate::tensor::{ActGroup, Qt};
use rayon::prelude::*;
#[cfg(feature = "cuda")]
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::profile;

// ---------------------------------------------------------------------------
// Grouped routed-path sub-stage profile (`SPILE_MOE_PROFILE=1`).
//
// `SPILE_PROFILE`'s `moe.routed` slot is one number for the whole grouped pass:
// `Groups::build`, the cache bookkeeping, the chunk activation quantize, the
// three projection calls, the activation quantize and the weighted scatter. The
// kernels themselves were timed out of context by `mimic_chunk256_bench`, so
// the bench-vs-serve gap needs the served layers split the same way. One
// relaxed `Instant::now()` pair per stage, behind a cached env probe; the
// totals print from an `atexit` hook, so `serve` and `qwen4` both get a line
// without touching `main.rs`.
//
// Read `sum` against `wall` *and* against the arm counts: the flat arm stamps
// every stage, the per-window arm (`grouped_windows`) stamps none, so a bank
// that mixes them looks half unstamped and hides the arm that is actually slow.
// A 255-row tail chunk doing exactly that is what [`FLAT_MIN_TOKENS`] now
// covers: 18.4 ms per chunk-layer, 40 layers of a 512-token prefill.
// ---------------------------------------------------------------------------

mod sprof {
    use super::{atexit, AtomicU64, OnceLock};
    use std::sync::atomic::Ordering::Relaxed;
    use std::time::Instant;

    /// `Groups::build` over the chunk's picks.
    pub const GROUPS: usize = 0;
    /// `ExpertCache::record` / `fits` / `streamed` bookkeeping.
    pub const CACHE: usize = 1;
    /// The chunk's `Q8Act::quantize` pass (`grouped_routed`).
    pub const XS_Q: usize = 2;
    /// Flat pass layout: live list, block bases, windows, `gate`/`up` allocs.
    pub const LAYOUT: usize = 3;
    /// `gate_exps` flat kernel.
    pub const GATE: usize = 4;
    /// `up_exps` flat kernel.
    pub const UP: usize = 5;
    /// `silu(gate) * up` + per-member `Q8Act` quantize (`down_acts`).
    pub const ACT_Q: usize = 6;
    /// `down_exps` flat kernel.
    pub const DOWN: usize = 7;
    /// The per-token weighted read + route-order accumulate onto `out`.
    pub const SCATTER: usize = 8;
    /// Wall clock of the whole `grouped_flat` call (bank 0 only). `routed`'s
    /// `wall` minus this and the four caller stages says how much of a
    /// chunk-layer ran outside the flat pass at all.
    pub const FLAT: usize = 9;
    /// `members` / `dwindows` construction between the `act_q` and `down` stamps.
    pub const DPREP: usize = 10;
    /// `flat_buffers_put` (moving the three projection buffers back into the
    /// thread-local).
    pub const PUT: usize = 11;
    /// `flat_enabled` probe + the kernel-support checks in `grouped_routed`.
    pub const PREP: usize = 12;
    pub const N: usize = 13;

    pub static NAMES: [&str; N] = [
        "groups", "cache", "xs_q", "layout", "gate", "up", "act_q", "down", "scatter", "flat",
        "dprep", "put", "prep",
    ];
    /// Two banks of the same stages, because the routed pass has two shapes and
    /// averaging them together is what made the wave-45 readout ambiguous: `0`
    /// is the chunked grouped pass (`grouped_routed`, prefill), `1` is the
    /// per-token pass (`forward_rows` / `routed_cached`, decode and short
    /// chunks). Each bank keeps its own call count and its own wall-clock total
    /// around the whole routed call, so "sum of stages" can always be checked
    /// against the real time the caller spent, per shape.
    pub static NS: [[AtomicU64; N]; 2] = [
        [const { AtomicU64::new(0) }; N],
        [const { AtomicU64::new(0) }; N],
    ];
    /// Calls that reached a bank's routed pass (chunk-layers for bank 0,
    /// token-layers for bank 1).
    pub static CALLS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    /// Wall-clock nanoseconds around the whole routed call, per bank.
    pub static WALL: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    /// Fastest and slowest single routed call, per bank: an average that hides
    /// a one-off cost (first-touch of a buffer, a page-fault storm) reads as
    /// steady overhead without these.
    pub static WALL_MIN: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(u64::MAX)];
    pub static WALL_MAX: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    static ON: OnceLock<bool> = OnceLock::new();

    pub fn on() -> bool {
        *ON.get_or_init(|| {
            let on = std::env::var("SPILE_MOE_PROFILE")
                .map(|v| v == "1" || v == "2")
                .unwrap_or(false);
            if on {
                unsafe {
                    atexit(dump);
                }
            }
            on
        })
    }

    /// Fresh `Instant` when the profile is on; `None` (a branch, no clock read)
    /// when it is off, so every call site stays free in a normal build.
    pub fn stamp() -> Option<Instant> {
        if on() {
            Some(Instant::now())
        } else {
            None
        }
    }

    /// How many of bank 0's calls ran the flat pass (`0`) and the per-window
    /// loop (`1`). The two are not the same shape: the flat arm stamps every
    /// stage, the window arm stamps none, so "sum against wall" is only
    /// readable next to this split -- a 255-row tail chunk used to fall back to
    /// the window arm and made the whole bank look half unstamped.
    pub static ARMS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

    pub fn arm(flat: bool) {
        if on() {
            ARMS[usize::from(!flat)].fetch_add(1, Relaxed);
        }
    }

    pub fn lap(t0: Option<Instant>, slot: usize) {
        lap_b(0, t0, slot);
    }

    /// `lap` against a bank and stage of the two-shape table.
    pub fn lap_b(bank: usize, t0: Option<Instant>, slot: usize) {
        if let Some(t0) = t0 {
            NS[bank][slot].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        }
    }

    /// Charge one finished routed call to a bank: its wall-clock time and the
    /// call count. `sum` is the stages that were stamped inside it, so the
    /// printout can show what the stamps do not cover.
    pub fn wall(bank: usize, t0: Option<Instant>) {
        if let Some(t0) = t0 {
            let ns = t0.elapsed().as_nanos() as u64;
            WALL[bank].fetch_add(ns, Relaxed);
            CALLS[bank].fetch_add(1, Relaxed);
            WALL_MIN[bank].fetch_min(ns, Relaxed);
            WALL_MAX[bank].fetch_max(ns, Relaxed);
        }
    }

    extern "C" fn dump() {
        for (bank, label) in ["grouped", "per-token"].iter().enumerate() {
            let calls = CALLS[bank].load(Relaxed);
            if calls == 0 {
                continue;
            }
            let mut line = String::new();
            let mut total = 0f64;
            for (i, name) in NAMES.iter().enumerate() {
                let ms = NS[bank][i].load(Relaxed) as f64 / 1e6 / calls as f64;
                // `flat` brackets `layout`/`gate`/`up`/`act_q`/`dprep`/`down`/
                // `scatter`/`put`, so counting it too would double the sum.
                if i != FLAT {
                    total += ms;
                }
                line.push_str(&format!("{name} {ms:.2} | "));
            }
            let wall = WALL[bank].load(Relaxed) as f64 / 1e6 / calls as f64;
            let arms = if bank == 0 {
                format!(
                    " ({} flat / {} windows calls)",
                    ARMS[0].load(Relaxed),
                    ARMS[1].load(Relaxed)
                )
            } else {
                String::new()
            };
            eprintln!(
                "moe sub-stage profile [{label}]: {calls} calls{arms}, ms per call: {line}sum {total:.2} | wall {wall:.2} (min {:.2} max {:.2}) | unstamped {:.2}",
                WALL_MIN[bank].load(Relaxed) as f64 / 1e6,
                WALL_MAX[bank].load(Relaxed) as f64 / 1e6,
                (wall - total).max(0.0)
            );
        }
    }

    /// Record one call to a bank without a wall time; kept for callers that
    /// only want the count (the stamps themselves are the profile's cost).
    #[allow(dead_code)]
    pub fn count_call() {
        if on() {
            CALLS[0].fetch_add(1, Relaxed);
        }
    }
}

use sprof::{lap, lap_b, stamp, wall};

// ---------------------------------------------------------------------------
// Expert popularity instrumentation (`SPILE_MOE_POPULARITY=1`).
//
// Counts, per (layer, expert), how many routed selections the router made.
// It answers one question: over a long decode, what share of the top-8 picks
// lands on a small per-layer expert set? (The 1 GiB GPU slab holds ~16 of 256
// experts per layer, so coverage has to be read per layer, not globally.)
//
// Off (the default) nothing is allocated: each hook is one relaxed load of the
// `OnceLock` plus a branch, and the model arithmetic is untouched. The table is
// printed to stderr from an `atexit` hook, so it survives `serve` and `qwen4`
// alike without touching `main.rs`.
// ---------------------------------------------------------------------------

struct Popularity {
    layers: usize,
    experts: usize,
    calls: AtomicU64,
    hits: Vec<AtomicU64>,
}

static POPULARITY: OnceLock<Option<Popularity>> = OnceLock::new();

extern "C" {
    fn atexit(cb: extern "C" fn()) -> std::os::raw::c_int;
}

/// The counter table, or `None` when the env knob is off. Initialised once.
#[inline]
fn popularity(cfg: &Qwen4Config) -> Option<&'static Popularity> {
    POPULARITY
        .get_or_init(|| {
            let on = std::env::var("SPILE_MOE_POPULARITY")
                .map(|v| v == "1" || v == "2")
                .unwrap_or(false);
            if !on {
                return None;
            }
            let layers = cfg.n_layers.max(1);
            let experts = cfg.n_experts.max(1);
            let p = Popularity {
                layers,
                experts,
                calls: AtomicU64::new(0),
                hits: (0..layers * experts).map(|_| AtomicU64::new(0)).collect(),
            };
            // SAFETY: `popularity_dump` only reads this module's statics.
            unsafe {
                atexit(popularity_dump);
            }
            Some(p)
        })
        .as_ref()
}

/// Charge one routed selection set to `(block, expert)`.
#[inline]
fn record_popularity(cfg: &Qwen4Config, block: u16, picked: &[(usize, f32)]) {
    let Some(p) = popularity(cfg) else {
        return;
    };
    p.calls.fetch_add(1, Relaxed);
    let base = block as usize * p.experts;
    for &(e, _) in picked {
        if let Some(c) = p.hits.get(base + e) {
            c.fetch_add(1, Relaxed);
        }
    }
}

/// Coverage of the K most-selected experts of one layer, as a fraction.
fn coverage(sorted_desc: &[u64], total: u64, k: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    sorted_desc.iter().take(k).sum::<u64>() as f64 / total as f64
}

extern "C" fn popularity_dump() {
    let Some(p) = POPULARITY.get().and_then(|o| o.as_ref()) else {
        return;
    };
    let experts = p.experts;
    let layers = p.layers;
    let mut per_layer: Vec<Vec<u64>> = Vec::with_capacity(layers);
    let mut global: Vec<u64> = Vec::with_capacity(layers * experts);
    for chunk in p.hits.chunks_exact(experts) {
        let counts: Vec<u64> = chunk.iter().map(|c| c.load(Relaxed)).collect();
        global.extend_from_slice(&counts);
        let mut sorted = counts;
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        per_layer.push(sorted);
    }
    let total: u64 = per_layer.iter().flat_map(|r| r.iter()).sum();
    let calls = p.calls.load(Relaxed);
    if total == 0 {
        eprintln!("[moe-popularity] no routed selections recorded");
        return;
    }
    let per_call = total as f64 / calls.max(1) as f64;
    eprintln!(
        "[moe-popularity] {layers} layers x {experts} experts | {calls} forward calls | \
         {total} routed selections ({per_call:.1}/call)"
    );

    // Global curve: informative only, the slab is per-layer.
    let mut g = global.clone();
    g.sort_unstable_by(|a, b| b.cmp(a));
    let used = g.iter().filter(|&&c| c > 0).count();
    let top660: u64 = g.iter().take(660).sum();
    eprintln!(
        "[moe-popularity] global: distinct (layer,expert) used {used}/{} | top-660 pairs = {:.1}% of selections",
        layers * experts,
        100.0 * top660 as f64 / total as f64
    );

    eprintln!(
        "[moe-popularity] per-layer top-K coverage (weighted mean | worst layer | layers>=70%):"
    );
    for k in [8usize, 16, 24, 32, 48, 64, 96, 128] {
        let kk = k.min(experts);
        let mut weighted = 0u64;
        let mut worst = 1.0f64;
        let mut passing = 0usize;
        let mut covs = Vec::with_capacity(layers);
        for row in &per_layer {
            let t: u64 = row.iter().sum();
            let c = coverage(row, t, kk);
            covs.push(c);
            weighted += row.iter().take(kk).sum::<u64>();
            worst = worst.min(c);
            if c >= 0.70 {
                passing += 1;
            }
        }
        covs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p = |q: f64| covs[((covs.len() - 1) as f64 * q).round() as usize] * 100.0;
        eprintln!(
            "[moe-popularity]   K={kk:<3} {:>5.1}% | {:>5.1}% | {:>2}/{layers} | p10/p50/p90 {:.1}/{:.1}/{:.1}%",
            100.0 * weighted as f64 / total as f64,
            100.0 * worst,
            passing,
            p(0.10),
            p(0.50),
            p(0.90)
        );
    }

    // Entropy per layer: H bits and its effective-expert count 2^H.
    let mut hs = Vec::with_capacity(layers);
    for row in &per_layer {
        let t: u64 = row.iter().sum();
        if t == 0 {
            continue;
        }
        let h: f64 = row
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let q = c as f64 / t as f64;
                -q * q.log2()
            })
            .sum();
        hs.push(h);
    }
    let mean_h: f64 = hs.iter().sum::<f64>() / hs.len().max(1) as f64;
    let min_h = hs.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_h = hs.iter().cloned().fold(0.0f64, f64::max);
    let gt: u64 = g.iter().sum();
    let gh: f64 = g
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let q = c as f64 / gt as f64;
            -q * q.log2()
        })
        .sum();
    eprintln!(
        "[moe-popularity] entropy: per-layer H mean {mean_h:.2} bits (eff {:.0}/{experts}), \
         min {min_h:.2} ({:.0}), max {max_h:.2} ({:.0}); global H {gh:.2} bits (uniform {:.2})",
        mean_h.exp2(),
        min_h.exp2(),
        max_h.exp2(),
        (layers * experts) as f64
    );
    if std::env::var("SPILE_MOE_POPULARITY")
        .map(|v| v == "2")
        .unwrap_or(false)
    {
        for (l, row) in per_layer.iter().enumerate() {
            let t: u64 = row.iter().sum();
            eprintln!(
                "[moe-popularity] layer {l:02}: n={t} top16={:.1}% top32={:.1}% top64={:.1}% distinct={}",
                100.0 * coverage(row, t, 16.min(experts)),
                100.0 * coverage(row, t, 32.min(experts)),
                100.0 * coverage(row, t, 64.min(experts)),
                row.iter().filter(|&&c| c > 0).count()
            );
        }
    }
}

/// `1 / (1 + e^-x)`.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Phase timings of the warm MoE path under `SPILE_PROFILE`, in seconds, plus
/// traffic counters: expert bytes touched, experts served, cache hits/misses
/// and expert entries copied in. `route` isolates the router projection,
/// `gate_up`/`down` the routed dots, `shared` the always-on branch, and
/// `cache_get`/`expert_copy` the cache bookkeeping and row copies.
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeTimes {
    pub route: f64,
    pub gate_up: f64,
    pub gate: f64,
    pub up: f64,
    pub down: f64,
    pub shared: f64,
    pub cache_get: f64,
    pub expert_copy: f64,
    pub bytes: u64,
    pub experts: u64,
    pub hits: u64,
    pub misses: u64,
    pub copies: u64,
}

/// Traffic counters that ride alongside the phase timers: expert bytes touched,
/// experts served, cache hits/misses and expert entries copied in.
static BYTES: AtomicU64 = AtomicU64::new(0);
static EXPERTS: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static COPIES: AtomicU64 = AtomicU64::new(0);

/// Whether the timers are live. One cached probe, shared with every other
/// host-side timer through [`crate::profile`].
fn profiling() -> bool {
    crate::profile::on()
}

/// Read and reset the MoE breakdown: phase seconds plus traffic counters.
///
/// The phase timers are [`crate::profile`] slots (`MOE_ROUTE`..`MOE_EXPERT_COPY`),
/// read-and-reset here so `main.rs` keeps the shape it prints.
pub fn take_moe_times() -> MoeTimes {
    MoeTimes {
        route: profile::take_secs(profile::MOE_ROUTE),
        gate_up: profile::take_secs(profile::MOE_GATE_UP),
        gate: profile::take_secs(profile::MOE_GATE),
        up: profile::take_secs(profile::MOE_UP),
        down: profile::take_secs(profile::MOE_DOWN),
        shared: profile::take_secs(profile::MOE_SHARED),
        cache_get: profile::take_secs(profile::MOE_CACHE_GET),
        expert_copy: profile::take_secs(profile::MOE_EXPERT_COPY),
        bytes: BYTES.swap(0, Relaxed),
        experts: EXPERTS.swap(0, Relaxed),
        hits: HITS.swap(0, Relaxed),
        misses: MISSES.swap(0, Relaxed),
        copies: COPIES.swap(0, Relaxed),
    }
}

/// Fold one accumulated phase/traffic delta into the registry slots.
///
/// The local `MoeTimes` is only a per-call accumulator: a token touches the
/// shared atomics once per phase instead of once per expert.
fn acc_moe_times(f: impl FnOnce(&mut MoeTimes)) {
    if !profiling() {
        return;
    }
    let mut d = MoeTimes::default();
    f(&mut d);
    let add = |slot: usize, secs: f64| profile::slot_add(slot, Duration::from_secs_f64(secs));
    add(profile::MOE_ROUTE, d.route);
    add(profile::MOE_GATE_UP, d.gate_up);
    add(profile::MOE_GATE, d.gate);
    add(profile::MOE_UP, d.up);
    add(profile::MOE_DOWN, d.down);
    add(profile::MOE_SHARED, d.shared);
    add(profile::MOE_CACHE_GET, d.cache_get);
    add(profile::MOE_EXPERT_COPY, d.expert_copy);
    BYTES.fetch_add(d.bytes, Relaxed);
    EXPERTS.fetch_add(d.experts, Relaxed);
    HITS.fetch_add(d.hits, Relaxed);
    MISSES.fetch_add(d.misses, Relaxed);
    COPIES.fetch_add(d.copies, Relaxed);
}

/// Pick the top-k experts for one token with their renormalised weights,
/// heaviest first (ties broken by expert index, like llama.cpp).
fn route(cfg: &Qwen4Config, w: &Moe, x: &[f32]) -> Vec<(usize, f32)> {
    let mut probs = vec![0.0f32; cfg.n_experts];
    w.gate_inp.matvec(x, &mut probs);
    softmax(&mut probs);
    let mut order: Vec<usize> = (0..cfg.n_experts).collect();
    order.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    let picked = &order[..cfg.n_experts_used.min(cfg.n_experts)];
    // The reference sets norm_topk_prob, so the kept weights are renormalised.
    let total: f32 = picked.iter().map(|&e| probs[e]).sum();
    picked.iter().map(|&e| (e, probs[e] / total)).collect()
}

/// Rows per parallel item in the grouped routed path.
///
/// Each item holds `n` (expert row, gate+up) dots, so `2 * n` independent
/// reduction chains are in flight in one thread. `SPILE_MOE_GROUPED=1` turns
/// the path on, `SPILE_MOE_ROWS` picks the count (2..=8, default 2); unset
/// leaves the one-row-per-item path.
fn moe_rows_per_item() -> usize {
    static R: OnceLock<usize> = OnceLock::new();
    *R.get_or_init(|| {
        if std::env::var("SPILE_MOE_GROUPED").as_deref() != Ok("1") {
            return 1;
        }
        std::env::var("SPILE_MOE_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|n| (2..=8).contains(n))
            .unwrap_or(2)
    })
}

/// One token through the MoE: the routed experts plus the gated shared expert.
pub fn forward(cfg: &Qwen4Config, w: &Moe, x: &[f32]) -> Vec<f32> {
    forward_rows(cfg, w, x, moe_rows_per_item(), None)
}

/// [`forward`] with `rows_per_item` expert rows handled per parallel item.
///
/// Grouping only changes which items a thread owns: every element is still one
/// `dot_row` over the same row window against the same input, so the result is
/// bit-identical to the one-row path.
fn forward_rows(
    cfg: &Qwen4Config,
    w: &Moe,
    x: &[f32],
    rows_per_item: usize,
    block: Option<u16>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; cfg.hidden];
    let mut down = vec![0.0f32; cfg.hidden];
    let prof = profiling();
    let t_pt = stamp();
    let mut times = MoeTimes::default();

    // Each picked expert runs its own SwiGLU over a row window of the stacked
    // tensors: expert e owns rows e * ffn_expert of gate/up, e * hidden of down.
    // The router is charged to its own slot, so it is read straight through the
    // registry instead of through the per-call accumulator below.
    let picked = profile::scope(profile::MOE_ROUTE, || route(cfg, w, x));
    if let Some(block) = block {
        record_popularity(cfg, block, &picked);
    }
    // Two parallel regions across all experts; preserve route order for reduction.
    let f = cfg.ffn_expert;
    let hidden = cfg.hidden;
    // A grouping that would straddle an expert's row window is not usable: the
    // down dot reads the group's own activated row, so fall back to one row.
    let r = if rows_per_item > 1
        && f.is_multiple_of(rows_per_item)
        && hidden.is_multiple_of(rows_per_item)
    {
        rows_per_item
    } else {
        1
    };
    let picks: Vec<usize> = picked.iter().map(|&(e, _)| e).collect();
    // SPILE_QUANT_ACT=1: int8 activation kernels (same gate as tensor.rs).
    static QACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let qact = *QACT.get_or_init(|| std::env::var("SPILE_QUANT_ACT").as_deref() == Ok("1"));
    let qact_ty = |t: &Qt| {
        matches!(
            t.ty(),
            GgmlType::IQ3_XXS | GgmlType::IQ4_XS | GgmlType::Q8_0 | GgmlType::Q5_K | GgmlType::Q6_K
        )
    };
    let t_q = stamp();
    let ax = (qact && qact_ty(&w.gate_exps)).then(|| Q8Act::quantize(x));
    lap_b(1, t_q, sprof::XS_Q);
    let dot_q = |t: &Qt, r: usize, input: &[f32], act: Option<&Q8Act>| -> f32 {
        let stride = t.ty().n_bytes_for(t.cols()).unwrap();
        let row = &t.data()[r * stride..(r + 1) * stride];
        match act {
            Some(a) => {
                dot_row_q8_act(t.ty(), row, a).unwrap_or_else(|| dot_row(t.ty(), row, input))
            }
            None => dot_row(t.ty(), row, input),
        }
    };
    let t = prof.then(Instant::now);
    let t_g = stamp();
    let mut activated = vec![0.; picked.len() * f];
    // gate and up of one row are independent dots, so an item with `r` rows
    // keeps `2 * r` chains in flight and the out-of-order engine can overlap
    // the per-group horizontal sums a single chain has to serialise.
    let gate_up_at = |i: usize| -> f32 {
        let row = picks[i / f] * f + i % f;
        silu(dot_q(&w.gate_exps, row, x, ax.as_ref())) * dot_q(&w.up_exps, row, x, ax.as_ref())
    };
    if r == 1 {
        activated
            .par_iter_mut()
            .with_min_len(32)
            .enumerate()
            .for_each(|(i, y)| *y = gate_up_at(i));
    } else {
        activated
            .par_chunks_mut(r)
            .enumerate()
            .for_each(|(j, slot)| {
                let base = j * r;
                for (k, y) in slot.iter_mut().enumerate() {
                    *y = gate_up_at(base + k);
                }
            });
    }
    if let Some(t) = t {
        times.gate_up = t.elapsed().as_secs_f64();
    }
    lap_b(1, t_g, sprof::GATE);
    let t = prof.then(Instant::now);
    let t_a = stamp();
    let aacts: Vec<Option<Q8Act>> = if qact && qact_ty(&w.down_exps) {
        (0..picked.len())
            .map(|s| Some(Q8Act::quantize(&activated[s * f..(s + 1) * f])))
            .collect()
    } else {
        Vec::new()
    };
    lap_b(1, t_a, sprof::ACT_Q);
    let mut outputs = vec![0.; picked.len() * hidden];
    let t_d = stamp();
    let down_at = |i: usize| -> f32 {
        let slot = i / hidden;
        dot_q(
            &w.down_exps,
            picks[slot] * hidden + i % hidden,
            &activated[slot * f..(slot + 1) * f],
            aacts.get(slot).and_then(|a| a.as_ref()),
        )
    };
    if r == 1 {
        outputs
            .par_iter_mut()
            .with_min_len(64)
            .enumerate()
            .for_each(|(i, y)| *y = down_at(i));
    } else {
        outputs.par_chunks_mut(r).enumerate().for_each(|(j, slot)| {
            let base = j * r;
            for (k, y) in slot.iter_mut().enumerate() {
                *y = down_at(base + k);
            }
        });
    }
    if let Some(t) = t {
        times.down = t.elapsed().as_secs_f64();
    }
    lap_b(1, t_d, sprof::DOWN);
    let t_s = stamp();
    for ((_, weight), values) in picked.into_iter().zip(outputs.chunks_exact(hidden)) {
        for (o, d) in out.iter_mut().zip(values) {
            *o += weight * d;
        }
    }
    lap_b(1, t_s, sprof::SCATTER);
    wall(1, t_pt);

    // The shared expert is always on; its own router is a projection to one
    // value, squashed by a sigmoid and used to scale the branch.
    let t = prof.then(Instant::now);
    let mut gate = vec![0.0f32; cfg.ffn_shared];
    let mut up = vec![0.0f32; cfg.ffn_shared];
    w.gate_sh.matvec(x, &mut gate);
    w.up_sh.matvec(x, &mut up);
    for (g, u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
    w.down_sh.matvec(&gate, &mut down);
    if let Some(t) = t {
        times.shared = t.elapsed().as_secs_f64();
    }
    let gate_val: f32 = w
        .gate_inp_shexp
        .iter()
        .zip(x.iter())
        .map(|(a, b)| a * b)
        .sum();
    let scale = sigmoid(gate_val);
    for (o, d) in out.iter_mut().zip(down.iter()) {
        *o += scale * d;
    }
    if prof {
        let size = expert_bytes(cfg, &ExpertLayout::of(w)) as u64;
        let n = cfg.n_experts_used.min(cfg.n_experts) as u64;
        acc_moe_times(|p| {
            p.route += times.route;
            p.gate_up += times.gate_up;
            p.down += times.down;
            p.shared += times.shared;
            p.bytes += size * n;
            p.experts += n;
            p.misses += n;
        });
    }
    out
}

/// Bytes of one expert's three row windows (gate + up + down).
fn expert_bytes(cfg: &Qwen4Config, layout: &ExpertLayout) -> usize {
    cfg.ffn_expert * (layout.gate_row_bytes + layout.up_row_bytes)
        + cfg.hidden * layout.down_row_bytes
}

/// The quantized row windows of one expert, as laid out inside a cached entry:
/// gate rows, then up rows, then down rows, each whole tensor rows of its own
/// source type. A real checkpoint mixes types tensor by tensor - even gate and
/// up of the same block can differ (IQ3_XXS vs IQ4_XS) - so every projection
/// carries its own type and row size.
struct ExpertLayout {
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    gate_row_bytes: usize,
    up_row_bytes: usize,
    down_row_bytes: usize,
}

impl ExpertLayout {
    fn of(w: &Moe) -> Self {
        // Each row is a whole number of quant blocks, so a row is exactly
        // `n_bytes_for(cols)` bytes.
        let row_bytes = |t: &Qt| {
            t.ty()
                .n_bytes_for(t.cols())
                .expect("a tensor row is whole blocks")
        };
        Self {
            gate_ty: w.gate_exps.ty(),
            up_ty: w.up_exps.ty(),
            down_ty: w.down_exps.ty(),
            gate_row_bytes: row_bytes(&w.gate_exps),
            up_row_bytes: row_bytes(&w.up_exps),
            down_row_bytes: row_bytes(&w.down_exps),
        }
    }
}

/// Copy one expert's raw quantized rows out of the stacked tensors into `buf`:
/// gate `e * ffn_expert ..`, up the same window, down `e * hidden ..` - each
/// with its own row size.
fn copy_expert_rows(
    cfg: &Qwen4Config,
    w: &Moe,
    e: usize,
    layout: &ExpertLayout,
    buf: &mut Vec<u8>,
) {
    buf.clear();
    for (t, row_bytes) in [
        (&w.gate_exps, layout.gate_row_bytes),
        (&w.up_exps, layout.up_row_bytes),
    ] {
        let start = e * cfg.ffn_expert * row_bytes;
        buf.extend_from_slice(&t.data()[start..start + cfg.ffn_expert * row_bytes]);
    }
    let start = e * cfg.hidden * layout.down_row_bytes;
    buf.extend_from_slice(&w.down_exps.data()[start..start + cfg.hidden * layout.down_row_bytes]);
}

/// `out[r] = dot(row r of `rows`, x)`, over cached bytes: the same fused
/// per-block kernel and row parallelism as `Qt::matvec_rows`.
fn matvec_bytes(ty: GgmlType, rows: &[u8], x: &[f32], out: &mut [f32]) {
    /// Below this row count the thread hand-off costs more than it saves.
    const PAR_MIN_ROWS: usize = 256;
    let (block_elems, block_bytes) = ty.block();
    let row_bytes = (x.len() / block_elems) * block_bytes;
    let dot = |r: usize| dot_row(ty, &rows[r * row_bytes..(r + 1) * row_bytes], x);
    if out.len() >= PAR_MIN_ROWS {
        out.par_iter_mut()
            .enumerate()
            .for_each(|(r, o)| *o = dot(r));
    } else {
        for (r, o) in out.iter_mut().enumerate() {
            *o = dot(r);
        }
    }
}

/// The SwiGLU of one expert from its cached entry: gate and up over `x`, then
/// down over the activated product. Returns the `[gate, up, down]` phase
/// timings when `SPILE_PROFILE` is set (zeros otherwise).
fn cached_swiglu(
    cfg: &Qwen4Config,
    layout: &ExpertLayout,
    bytes: &[u8],
    x: &[f32],
    gate: &mut [f32],
    up: &mut [f32],
    down: &mut [f32],
) -> [f64; 3] {
    let prof = profiling();
    let gate_len = cfg.ffn_expert * layout.gate_row_bytes;
    let up_len = cfg.ffn_expert * layout.up_row_bytes;
    let (gate_up, down_bytes) = bytes.split_at(gate_len + up_len);
    let (gate_bytes, up_bytes) = gate_up.split_at(gate_len);
    let t = prof.then(Instant::now);
    matvec_bytes(layout.gate_ty, gate_bytes, x, gate);
    let gate_s = t.map_or(0.0, |t| t.elapsed().as_secs_f64());
    let t = prof.then(Instant::now);
    matvec_bytes(layout.up_ty, up_bytes, x, up);
    let up_s = t.map_or(0.0, |t| t.elapsed().as_secs_f64());
    for (g, u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
    let t = prof.then(Instant::now);
    matvec_bytes(layout.down_ty, down_bytes, gate, down);
    let down_s = t.map_or(0.0, |t| t.elapsed().as_secs_f64());
    [gate_s, up_s, down_s]
}

/// One block's view of the routed experts: their layout, the expert cache and
/// the layer tag its keys use.
struct ExpertSource<'a> {
    cfg: &'a Qwen4Config,
    w: &'a Moe,
    layout: ExpertLayout,
    cache: &'a mut ExpertCache,
    /// The layer tag of this block's cache keys.
    block: u16,
}

impl ExpertSource<'_> {
    /// Fill `gate`, `up` and `down` for expert `e`: from the cache when it
    /// holds the expert, otherwise after copying its rows in, and straight
    /// from the mapping when the entry cannot fit the budget.
    fn ffn(&mut self, e: usize, x: &[f32], gate: &mut [f32], up: &mut [f32], down: &mut [f32]) {
        let ExpertSource {
            cfg,
            w,
            layout,
            cache,
            block,
        } = self;
        let key = e as u16;
        let prof = profiling();
        let t = prof.then(Instant::now);
        let hit = cache.get(*block, key);
        let get_s = t.map_or(0.0, |t| t.elapsed().as_secs_f64());
        if let Some(bytes) = hit {
            let dts = cached_swiglu(cfg, layout, bytes, x, gate, up, down);
            note_expert(1, 0, 0, get_s, 0.0, dts);
            return;
        }
        let size = expert_bytes(cfg, layout);
        if cache.fits(size) && cache.admit(*block, e) {
            let t = prof.then(Instant::now);
            let mut entry = Vec::with_capacity(size);
            copy_expert_rows(cfg, w, e, layout, &mut entry);
            let copy_s = t.map_or(0.0, |t| t.elapsed().as_secs_f64());
            let dts = cached_swiglu(cfg, layout, &entry, x, gate, up, down);
            cache.insert(*block, key, entry);
            note_expert(0, 1, size as u64, get_s, copy_s, dts);
            return;
        }
        // No temporary expert copy when streaming directly from mmap.
        let t = prof.then(Instant::now);
        w.gate_exps.matvec_rows(e * cfg.ffn_expert, x, gate);
        let gate_s = t.map_or(0.0, |t| t.elapsed().as_secs_f64());
        let t = prof.then(Instant::now);
        w.up_exps.matvec_rows(e * cfg.ffn_expert, x, up);
        let up_s = t.map_or(0.0, |t| t.elapsed().as_secs_f64());
        for (g, u) in gate.iter_mut().zip(up.iter()) {
            *g = silu(*g) * u;
        }
        let t = prof.then(Instant::now);
        w.down_exps.matvec_rows(e * cfg.hidden, gate, down);
        let down_s = t.map_or(0.0, |t| t.elapsed().as_secs_f64());
        note_expert(0, 0, size as u64, get_s, 0.0, [gate_s, up_s, down_s]);
    }
}

/// Fold one expert's phase timings and traffic into the MoE profile.
fn note_expert(hit: u64, copied: u64, bytes: u64, get_s: f64, copy_s: f64, dts: [f64; 3]) {
    if !profiling() {
        return;
    }
    acc_moe_times(|p| {
        p.hits += hit;
        p.misses += 1 - hit;
        p.copies += copied;
        p.bytes += bytes;
        p.experts += 1;
        p.cache_get += get_s;
        p.expert_copy += copy_s;
        p.gate += dts[0];
        p.up += dts[1];
        p.down += dts[2];
    });
}

/// One token through the MoE with the routed experts served from `cache`.
///
/// `block` tags the cache keys with the layer, since the MoE does not know
/// where it sits. `forward` is the uncached entry point; this is the same
/// arithmetic, but each picked expert's raw rows are cached and dequantized
/// from the entry instead of dotted straight from the mapping. An expert whose
/// entry is bigger than the cache budget falls back to the uncached path.
pub fn forward_cached(
    cfg: &Qwen4Config,
    w: &Moe,
    x: &[f32],
    cache: &mut ExpertCache,
    block: u16,
) -> Vec<f32> {
    if !cache.fits(1) {
        cache.streamed(cfg.n_experts_used.min(cfg.n_experts));
        return forward_rows(cfg, w, x, moe_rows_per_item(), Some(block));
    }
    let mut out = vec![0.0f32; cfg.hidden];
    let mut down = vec![0.0f32; cfg.hidden];

    let mut src = ExpertSource {
        cfg,
        w,
        layout: ExpertLayout::of(w),
        cache,
        block,
    };
    let mut gate = vec![0.0f32; cfg.ffn_expert];
    let mut up = vec![0.0f32; cfg.ffn_expert];
    let picked = route(cfg, w, x);
    record_popularity(cfg, block, &picked);
    src.cache.record(block, &picked);
    for (e, weight) in picked {
        src.ffn(e, x, &mut gate, &mut up, &mut down);
        for (o, d) in out.iter_mut().zip(down.iter()) {
            *o += weight * d;
        }
    }

    // The shared expert stays uncached: it is always on, so it never pages out.
    let t_shared = profiling().then(Instant::now);
    let mut gate = vec![0.0f32; cfg.ffn_shared];
    let mut up = vec![0.0f32; cfg.ffn_shared];
    w.gate_sh.matvec(x, &mut gate);
    w.up_sh.matvec(x, &mut up);
    for (g, u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
    w.down_sh.matvec(&gate, &mut down);
    let gate_val: f32 = w
        .gate_inp_shexp
        .iter()
        .zip(x.iter())
        .map(|(a, b)| a * b)
        .sum();
    let scale = sigmoid(gate_val);
    for (o, d) in out.iter_mut().zip(down.iter()) {
        *o += scale * d;
    }
    if let Some(t) = t_shared {
        let s = t.elapsed().as_secs_f64();
        acc_moe_times(|p| p.shared += s);
    }
    out
}

/// The always-on shared expert, added onto an already accumulated routed sum.
#[cfg(feature = "cuda")]
fn add_shared(cfg: &Qwen4Config, w: &Moe, x: &[f32], out: &mut [f32]) {
    let mut gate = vec![0.0f32; cfg.ffn_shared];
    let mut up = vec![0.0f32; cfg.ffn_shared];
    w.gate_sh.matvec(x, &mut gate);
    w.up_sh.matvec(x, &mut up);
    for (g, u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
    let mut down = vec![0.0f32; cfg.hidden];
    w.down_sh.matvec(&gate, &mut down);
    let gate_val: f32 = w
        .gate_inp_shexp
        .iter()
        .zip(x.iter())
        .map(|(a, b)| a * b)
        .sum();
    let scale = sigmoid(gate_val);
    for (o, d) in out.iter_mut().zip(down.iter()) {
        *o += scale * d;
    }
}

/// One expert's three projections as standalone tensors, the shape the CUDA
/// registry resolves a pick through.
#[cfg(feature = "cuda")]
struct ExpertWindow {
    gate: Qt,
    up: Qt,
    down: Qt,
}

/// Copy one expert's row windows out of the stacked tensors.
///
/// Only called when the device admits a pick it does not already hold a window
/// for; a resident expert reuses the window it was admitted with, so a decode
/// token never memcpys a resident expert's weights.
#[cfg(feature = "cuda")]
fn expert_window(
    cfg: &Qwen4Config,
    w: &Moe,
    e: usize,
    layout: &ExpertLayout,
) -> Option<ExpertWindow> {
    let window = |t: &Qt, rows: usize, start_row: usize, row_bytes: usize| -> Option<Qt> {
        let off = start_row.checked_mul(row_bytes)?;
        let len = rows.checked_mul(row_bytes)?;
        let bytes = t.data().get(off..off.checked_add(len)?)?.to_vec();
        Qt::from_parts(t.ty(), rows, t.cols(), bytes)
    };
    Some(ExpertWindow {
        gate: window(
            &w.gate_exps,
            cfg.ffn_expert,
            e * cfg.ffn_expert,
            layout.gate_row_bytes,
        )?,
        up: window(
            &w.up_exps,
            cfg.ffn_expert,
            e * cfg.ffn_expert,
            layout.up_row_bytes,
        )?,
        down: window(
            &w.down_exps,
            cfg.hidden,
            e * cfg.hidden,
            layout.down_row_bytes,
        )?,
    })
}

/// The routed MoE on the CUDA expert registry, behind `SPILE_CUDA_EXPERT_MB`.
///
/// Holds the byte-budgeted registry plus one host window per expert the device
/// has been given, so a hit costs no copy (the registry only reads the window
/// on admission). Windows are dropped for experts that are no longer resident
/// whenever the map grows past the residency count.
#[cfg(feature = "cuda")]
pub struct CudaExpertMoE {
    reg: CudaExpertRegistry,
    windows: HashMap<(u16, usize), ExpertWindow>,
}

#[cfg(feature = "cuda")]
impl CudaExpertMoE {
    /// A device registry over `bytes` of expert weights. An empty or invalid
    /// budget leaves the caller on the CPU path.
    pub fn new(bytes: usize) -> Result<Self, String> {
        Ok(Self {
            reg: CudaExpertRegistry::new(bytes)?,
            windows: HashMap::new(),
        })
    }

    pub fn stats(&self) -> RegistryStats {
        self.reg.stats()
    }

    /// `sum_e weight_e * expert_e(x)` on the device, or `None` if any pick
    /// cannot be served (shape, budget, or a device error), which leaves the
    /// whole block to the caller's CPU path.
    fn run(
        &mut self,
        cfg: &Qwen4Config,
        w: &Moe,
        block: u16,
        picks: &[(usize, f32)],
        x: &[f32],
    ) -> Option<Vec<f32>> {
        let layout = ExpertLayout::of(w);
        let mut fresh = false;
        for &(e, _) in picks {
            if self.windows.contains_key(&(block, e)) {
                continue;
            }
            if self.reg.is_refused(block, e) {
                return None;
            }
            let win = expert_window(cfg, w, e, &layout)?;
            self.windows.insert((block, e), win);
            fresh = true;
        }
        if fresh && self.windows.len() > self.reg.len() + 16 {
            let reg = &self.reg;
            self.windows.retain(|(b, e), _| reg.is_resident(*b, *e));
        }
        let windows = &self.windows;
        self.reg.run_topk(
            block,
            picks,
            &|b, e| windows.get(&(b, e)).map(|w| (&w.gate, &w.up, &w.down)),
            x,
        )
    }
}

/// [`forward_cached`] with an optional CUDA expert registry.
///
/// With `cuda == None` this is exactly [`forward_cached`] (the CPU path is
/// untouched). With a registry it tries the whole routed batch on the device
/// first -- even when the RAM expert cache is disabled (`--expert-cache-mb 0`),
/// which is what the cache-off decode configuration needs -- and falls back to
/// the unchanged CPU path for the block on any CUDA refusal or error.
#[cfg(feature = "cuda")]
pub fn forward_cached_ex(
    cfg: &Qwen4Config,
    w: &Moe,
    x: &[f32],
    cache: &mut ExpertCache,
    block: u16,
    cuda: Option<&mut CudaExpertMoE>,
) -> Vec<f32> {
    let Some(cuda) = cuda else {
        return forward_cached(cfg, w, x, cache, block);
    };
    let picked = route(cfg, w, x);
    if let Some(mut out) = cuda.run(cfg, w, block, &picked, x) {
        record_popularity(cfg, block, &picked);
        add_shared(cfg, w, x, &mut out);
        return out;
    }
    forward_cached(cfg, w, x, cache, block)
}

/// Router logits for a chunk: `logits[t * n_experts + e]`.
///
/// One matmul over the chunk reads `gate_inp` once instead of once per token.
/// For the F32 router of the real checkpoint [`route_f32_tiled`] replaces that
/// matmul with a register-tiled pass over the same dots (see there).
pub fn route_logits(cfg: &Qwen4Config, w: &Moe, xs: &[f32], tokens: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * cfg.n_experts];
    if !route_f32_tiled(&w.gate_inp, xs, tokens, &mut out) {
        w.gate_inp.matmul(xs, tokens, &mut out);
    }
    out
}

/// Tokens packed into one router cache block. The block is `tokens x cols`
/// floats (32 x 2048 = 256 KiB), so it stays in L2 while every expert row is
/// dotted against it -- the row loop then re-reads activations from L2 instead
/// of streaming the whole chunk once per row.
const ROUTE_BLOCK_TOKENS: usize = 32;

/// One `2 rows x 4 tokens` router tile: `o{0,1}[t] += dot(w{0,1}, x_t)`.
///
/// Both rows are dotted against the same four activation vectors, so an
/// activation word is loaded once for two rows. The arithmetic per output is
/// unchanged: `acc[k] += w[8j + k] * x[8j + k]` for `j` ascending, then the
/// eight accumulators are summed in lane order -- exactly the chain
/// `dot_row_scalar` runs for F32. Rust does not contract mul+add, so the
/// separate `_mm256_mul_ps` / `_mm256_add_ps` pair keeps the bits the scalar
/// loop produces; this is a layout change only, and `route_tiled_is_bit_exact`
/// pins it.
///
/// # Safety
/// `w0`, `w1`, `x` and the two outputs must be valid for `cols` floats (and
/// `4 * stride` for `x`); `target_feature avx2` must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn route_tile_2x4(
    w0: *const f32,
    w1: *const f32,
    x: *const f32,
    stride: usize,
    cols: usize,
    o0: *mut f32,
    o1: *mut f32,
    ostride: usize,
) {
    use std::arch::x86_64::*;
    let (mut a00, mut a01, mut a02, mut a03) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let (mut a10, mut a11, mut a12, mut a13) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    for j in 0..cols / 8 {
        let off = j * 8;
        let v0 = _mm256_loadu_ps(w0.add(off));
        let v1 = _mm256_loadu_ps(w1.add(off));
        let x0 = _mm256_loadu_ps(x.add(off));
        let x1 = _mm256_loadu_ps(x.add(stride + off));
        let x2 = _mm256_loadu_ps(x.add(2 * stride + off));
        let x3 = _mm256_loadu_ps(x.add(3 * stride + off));
        a00 = _mm256_add_ps(a00, _mm256_mul_ps(v0, x0));
        a10 = _mm256_add_ps(a10, _mm256_mul_ps(v1, x0));
        a01 = _mm256_add_ps(a01, _mm256_mul_ps(v0, x1));
        a11 = _mm256_add_ps(a11, _mm256_mul_ps(v1, x1));
        a02 = _mm256_add_ps(a02, _mm256_mul_ps(v0, x2));
        a12 = _mm256_add_ps(a12, _mm256_mul_ps(v1, x2));
        a03 = _mm256_add_ps(a03, _mm256_mul_ps(v0, x3));
        a13 = _mm256_add_ps(a13, _mm256_mul_ps(v1, x3));
    }
    let mut b0 = [0f32; 8];
    let mut b1 = [0f32; 8];
    for (t, (v0, v1)) in [a00, a01, a02, a03]
        .iter()
        .zip([a10, a11, a12, a13].iter())
        .enumerate()
    {
        _mm256_storeu_ps(b0.as_mut_ptr(), *v0);
        _mm256_storeu_ps(b1.as_mut_ptr(), *v1);
        *o0.add(t * ostride) = b0.iter().sum();
        *o1.add(t * ostride) = b1.iter().sum();
    }
}

/// The router weight base, shared read-only across the blocked row workers.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct RouteWeights(*const f32);

#[cfg(target_arch = "x86_64")]
unsafe impl Send for RouteWeights {}
#[cfg(target_arch = "x86_64")]
unsafe impl Sync for RouteWeights {}

#[cfg(target_arch = "x86_64")]
impl RouteWeights {
    /// Row `r` of the router weights. Taking a method keeps the closure from
    /// capturing the bare pointer, which is not `Sync`.
    fn row(&self, r: usize, cols: usize) -> *const f32 {
        // SAFETY: the caller only asks for rows inside `rows`.
        unsafe { self.0.add(r * cols) }
    }
}

/// Whether the tiled router is armed. `SPILE_ROUTE_TILED=0` restores the
/// plain `matmul` for an A/B on one binary; the default is on.
#[cfg(target_arch = "x86_64")]
fn route_tiled_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SPILE_ROUTE_TILED").as_deref() != Ok("0"))
}

/// Whether the tiled router kernel can run here: F32 rows, AVX2, and strides
/// that the 8-lane chain and the `2 x 4` tile can both use.
#[cfg(target_arch = "x86_64")]
fn route_tiled_ok(w: &Qt, tokens: usize) -> bool {
    w.ty() == GgmlType::F32
        && w.rows().is_multiple_of(2)
        && w.cols().is_multiple_of(8)
        && tokens >= 8
        && (w.data().as_ptr() as usize).is_multiple_of(4)
        && std::is_x86_feature_detected!("avx2")
}

/// [`route_logits`] through [`route_tile_2x4`], writing `out[t * rows + r]`.
///
/// Workers split the token axis, not the row axis. A worker owns a whole
/// `ROUTE_BLOCK_TOKENS`-token window of `out` and computes every router row
/// for it, so the logits are written in place: the earlier row-parallel
/// version had to land in a row-major scratch and then transpose
/// `rows x tokens` floats, which at the served geometry (256 x 2048, chunk
/// 256) cost as much as the dots themselves. The token window also keeps the
/// activations a worker re-reads across all 256 rows down to
/// `32 x 8 KiB = 256 KiB`, i.e. L2-resident, and the router rows it streams
/// (2 MiB per layer) are shared through L3 by the other workers.
///
/// Returns `false` when the fast path does not apply (not F32, no AVX2, odd
/// geometry), leaving `out` for the caller's matmul.
fn route_f32_tiled(w: &Qt, xs: &[f32], tokens: usize, out: &mut [f32]) -> bool {
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (w, xs, tokens, out);
        false
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !route_tiled_ok(w, tokens) || !route_tiled_on() {
            return false;
        }
        let rows = w.rows();
        let cols = w.cols();
        let wbase = RouteWeights(w.data().as_ptr() as *const f32);
        let span = ROUTE_BLOCK_TOKENS * rows;
        out.par_chunks_mut(span).enumerate().for_each(|(bi, dst)| {
            let nt = dst.len() / rows;
            let base = bi * ROUTE_BLOCK_TOKENS;
            let xb = unsafe { xs.as_ptr().add(base * cols) };
            let o = dst.as_mut_ptr();
            let mut r = 0;
            while r + 2 <= rows {
                // SAFETY: `dst` is this worker's own `nt x rows` window of
                // `out` and `xb` its own `nt x cols` window of `xs`; the tile
                // writes only rows `r`, `r + 1` of each of its tokens.
                unsafe {
                    let w0 = wbase.row(r, cols);
                    let w1 = wbase.row(r + 1, cols);
                    let mut t = 0;
                    while t + 4 <= nt {
                        route_tile_2x4(
                            w0,
                            w1,
                            xb.add(t * cols),
                            cols,
                            cols,
                            o.add(t * rows + r),
                            o.add(t * rows + r + 1),
                            rows,
                        );
                        t += 4;
                    }
                    for t in t..nt {
                        let x = std::slice::from_raw_parts(xb.add(t * cols), cols);
                        let stride = cols * 4;
                        let b0 = std::slice::from_raw_parts(w0 as *const u8, stride);
                        let b1 = std::slice::from_raw_parts(w1 as *const u8, stride);
                        *o.add(t * rows + r) = dot_row(GgmlType::F32, b0, x);
                        *o.add(t * rows + r + 1) = dot_row(GgmlType::F32, b1, x);
                    }
                }
                r += 2;
            }
        });
        !out.is_empty()
    }
}

/// The top-k pick for one router-logit row, renormalised like [`route`].
pub fn picked(cfg: &Qwen4Config, logits: &[f32]) -> Vec<(usize, f32)> {
    assert_eq!(
        logits.len(),
        cfg.n_experts,
        "router row has the wrong length"
    );
    let mut probs = logits.to_vec();
    softmax(&mut probs);
    let mut order: Vec<usize> = (0..cfg.n_experts).collect();
    order.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    let picked = &order[..cfg.n_experts_used.min(cfg.n_experts)];
    let total: f32 = picked.iter().map(|&e| probs[e]).sum();
    picked.iter().map(|&e| (e, probs[e] / total)).collect()
}

/// The routed experts of one token from the stacked tensors, added into `out`.
fn routed_uncached(
    cfg: &Qwen4Config,
    w: &Moe,
    x: &[f32],
    picked: &[(usize, f32)],
    out: &mut [f32],
) {
    let f = cfg.ffn_expert;
    let hidden = cfg.hidden;
    // SPILE_QUANT_ACT=1: quantize each input once and use the int8 kernels
    // (same gate as tensor.rs; quantized weight types only).
    static QACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let qact = *QACT.get_or_init(|| std::env::var("SPILE_QUANT_ACT").as_deref() == Ok("1"));
    let qact_ty = |t: &Qt| {
        matches!(
            t.ty(),
            GgmlType::IQ3_XXS | GgmlType::IQ4_XS | GgmlType::Q8_0 | GgmlType::Q5_K | GgmlType::Q6_K
        )
    };
    let ax = (qact && qact_ty(&w.gate_exps)).then(|| Q8Act::quantize(x));
    let dot_q = |t: &Qt, r: usize, input: &[f32], act: Option<&Q8Act>| -> f32 {
        let stride = t.ty().n_bytes_for(t.cols()).unwrap();
        let row = &t.data()[r * stride..(r + 1) * stride];
        match act {
            Some(a) => {
                dot_row_q8_act(t.ty(), row, a).unwrap_or_else(|| dot_row(t.ty(), row, input))
            }
            None => dot_row(t.ty(), row, input),
        }
    };
    let mut activated = vec![0.; picked.len() * f];
    activated
        .par_iter_mut()
        .with_min_len(32)
        .enumerate()
        .for_each(|(i, y)| {
            let row = picked[i / f].0 * f + i % f;
            *y = silu(dot_q(&w.gate_exps, row, x, ax.as_ref()))
                * dot_q(&w.up_exps, row, x, ax.as_ref());
        });
    let aacts: Vec<Option<Q8Act>> = if qact && qact_ty(&w.down_exps) {
        (0..picked.len())
            .map(|s| Some(Q8Act::quantize(&activated[s * f..(s + 1) * f])))
            .collect()
    } else {
        Vec::new()
    };
    let mut outputs = vec![0.; picked.len() * hidden];
    outputs
        .par_iter_mut()
        .with_min_len(64)
        .enumerate()
        .for_each(|(i, y)| {
            let slot = i / hidden;
            let input = &activated[slot * f..(slot + 1) * f];
            *y = dot_q(
                &w.down_exps,
                picked[slot].0 * hidden + i % hidden,
                input,
                aacts.get(slot).and_then(|a| a.as_ref()),
            );
        });
    for ((_, weight), values) in picked.iter().zip(outputs.chunks_exact(hidden)) {
        for (o, d) in out.iter_mut().zip(values) {
            *o += weight * d;
        }
    }
}

/// The routed experts of one token, served from `cache` (the shared expert is
/// not included; see [`shared_batch`]).
pub fn routed_cached(
    cfg: &Qwen4Config,
    w: &Moe,
    x: &[f32],
    picked: &[(usize, f32)],
    cache: &mut ExpertCache,
    block: u16,
) -> Vec<f32> {
    let mut out = vec![0.0f32; cfg.hidden];
    if !cache.fits(1) {
        cache.streamed(cfg.n_experts_used.min(cfg.n_experts));
        routed_uncached(cfg, w, x, picked, &mut out);
        return out;
    }
    let mut src = ExpertSource {
        cfg,
        w,
        layout: ExpertLayout::of(w),
        cache,
        block,
    };
    src.cache.record(block, picked);
    let mut gate = vec![0.0f32; cfg.ffn_expert];
    let mut up = vec![0.0f32; cfg.ffn_expert];
    let mut down = vec![0.0f32; cfg.hidden];
    for &(e, weight) in picked {
        src.ffn(e, x, &mut gate, &mut up, &mut down);
        for (o, d) in out.iter_mut().zip(down.iter()) {
            *o += weight * d;
        }
    }
    out
}

/// The always-on shared expert over a chunk: `tokens` hidden rows, already
/// scaled by their sigmoid gates.
pub fn shared_batch(cfg: &Qwen4Config, w: &Moe, xs: &[f32], tokens: usize) -> Vec<f32> {
    let f = cfg.ffn_shared;
    let hidden = cfg.hidden;
    assert_eq!(
        xs.len(),
        tokens * hidden,
        "shared chunk has the wrong length"
    );
    let mut gate = vec![0.0f32; tokens * f];
    let mut up = vec![0.0f32; tokens * f];
    w.gate_sh.matmul(xs, tokens, &mut gate);
    w.up_sh.matmul(xs, tokens, &mut up);
    for (g, u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
    let mut down = vec![0.0f32; tokens * hidden];
    w.down_sh.matmul(&gate, tokens, &mut down);
    for (t, row) in down.chunks_exact_mut(hidden).enumerate() {
        let x = &xs[t * hidden..(t + 1) * hidden];
        let gate_val: f32 = w
            .gate_inp_shexp
            .iter()
            .zip(x.iter())
            .map(|(a, b)| a * b)
            .sum();
        let scale = sigmoid(gate_val);
        for v in row.iter_mut() {
            *v *= scale;
        }
    }
    down
}

/// Which way a chunk's routed experts are run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Routed {
    /// Expert by expert, token by token: every picked expert's rows are read
    /// once per token that picked it.
    PerToken,
    /// After routing the whole chunk, group the `(token, expert)` picks by
    /// expert and run each expert's gate/up/down once over all of its tokens'
    /// rows, so the expert's weights are read once per chunk instead of once
    /// per token that picked it.
    Grouped,
}

/// [`Routed`] from `SPILE_PREFILL_GROUPED` (unset picks the arm's default).
///
/// Grouped only pays when the int8 activation kernels are on: at prefill chunk
/// 64 an expert group holds ~2 tokens, and the f32 path then decodes each
/// expert window's rows once per chunk for two dots -- measured 6.3 tok/s
/// grouped vs 12.0 per-token base prefill, while `SPILE_QUANT_ACT=1` makes the
/// same regroup 15.0 vs 11.8. So the unset default follows the arm, and an
/// explicit `SPILE_PREFILL_GROUPED` still overrides it either way.
fn routed_mode(w: &Moe) -> Routed {
    match std::env::var("SPILE_PREFILL_GROUPED").as_deref() {
        Ok("0") => Routed::PerToken,
        Ok(_) => Routed::Grouped,
        Err(_) => match w.gate_exps.wants_quant_act() {
            true => Routed::Grouped,
            false => Routed::PerToken,
        },
    }
}

/// One MoE layer over a chunk of tokens: the router and the shared expert run
/// as matmuls over the chunk, and the routed experts run in `mode`.
///
/// Every projection is the same `dot_row` the per-token path runs, and the
/// routed sum is added onto the shared branch in the same order as
/// [`forward_cached`], so the rows are bit-identical to a per-token loop.
pub fn forward_chunk(
    cfg: &Qwen4Config,
    w: &Moe,
    xs: &[f32],
    tokens: usize,
    cache: &mut ExpertCache,
    block: u16,
) -> Vec<f32> {
    forward_chunk_mode(cfg, w, xs, tokens, cache, block, routed_mode(w))
}

/// [`forward_chunk`] with the routed-expert strategy chosen by the caller
/// (the prefill ablation in `block`'s bench uses this).
pub fn forward_chunk_mode(
    cfg: &Qwen4Config,
    w: &Moe,
    xs: &[f32],
    tokens: usize,
    cache: &mut ExpertCache,
    block: u16,
    mode: Routed,
) -> Vec<f32> {
    assert_eq!(
        xs.len(),
        tokens * cfg.hidden,
        "moe chunk has the wrong length"
    );
    let t_route = crate::qwen4::block::prof_now();
    let logits = route_logits(cfg, w, xs, tokens);
    let picks: Vec<Vec<(usize, f32)>> = (0..tokens)
        .map(|t| picked(cfg, &logits[t * cfg.n_experts..(t + 1) * cfg.n_experts]))
        .collect();
    if popularity(cfg).is_some() {
        for p in &picks {
            record_popularity(cfg, block, p);
        }
    }
    let mut out = shared_batch(cfg, w, xs, tokens);
    if let Some(t0) = t_route {
        crate::qwen4::block::prof_add(
            crate::qwen4::block::SUB_MOE_ROUTE,
            t0.elapsed().as_secs_f64(),
        );
    }
    let t_routed = crate::qwen4::block::prof_now();
    match mode {
        Routed::PerToken => {
            for (t, row) in out.chunks_exact_mut(cfg.hidden).enumerate() {
                let x = &xs[t * cfg.hidden..(t + 1) * cfg.hidden];
                let routed = routed_cached(cfg, w, x, &picks[t], cache, block);
                for (o, v) in row.iter_mut().zip(routed) {
                    *o += v;
                }
            }
        }
        Routed::Grouped => grouped_routed(cfg, w, xs, tokens, &picks, cache, block, &mut out),
    }
    if let Some(t0) = t_routed {
        crate::qwen4::block::prof_add(
            crate::qwen4::block::SUB_MOE_ROUTED,
            t0.elapsed().as_secs_f64(),
        );
    }
    out
}

/// The routed experts of a chunk with the chunk's picks grouped by expert.
///
/// Grouping only reorders the loop nest: expert `e`'s gate and up rows are
/// dotted against every row of every token that picked `e` (in one row-outer
/// pass, so the weights are read once), `silu(gate) * up` is formed per
/// `(token, row)`, and `down` runs over the group's activated rows. Each
/// token's weighted expert outputs are then summed in its own route order,
/// starting from zero and added onto the shared branch exactly as
/// [`forward_cached`] adds them, so the chunk's rows stay bit-identical to the
/// per-token path.
///
/// Under `SPILE_QUANT_ACT` the three families run as one flat parallel pass
/// ([`grouped_flat`]): at chunk 64 every expert drew ~2 tokens, so a fork-join
/// per `(expert, matrix)` window was ~750 parallel regions per layer, none of
/// which had enough rows to fill the pool. The f32 arm (no integer activation
/// kernels) keeps the per-window loop ([`grouped_windows`]); the picked token
/// lists are built once for either.
#[allow(clippy::too_many_arguments)]
fn grouped_routed(
    cfg: &Qwen4Config,
    w: &Moe,
    xs: &[f32],
    tokens: usize,
    picks: &[Vec<(usize, f32)>],
    cache: &mut ExpertCache,
    block: u16,
    out: &mut [f32],
) {
    let hidden = cfg.hidden;
    let k = cfg.n_experts_used.min(cfg.n_experts);
    let t_all = stamp();
    let t = stamp();
    let groups = Groups::build(picks, cfg.n_experts, k);
    lap(t, sprof::GROUPS);

    // Cache bookkeeping matches the per-token path: one affinity record per
    // token's picks, and a streamed miss per pick when nothing can be held.
    // The grouped path itself never reads bytes out of the cache: every expert
    // window is dotted straight from the mapping, so an expert's weights are
    // read once per chunk and never copied into a staging buffer.
    let t = stamp();
    for p in picks {
        cache.record(block, p);
    }
    if !cache.fits(1) {
        for _ in 0..tokens {
            cache.streamed(k);
        }
    }
    lap(t, sprof::CACHE);

    // The flat pass needs an integer activation kernel for all three families;
    // anything else keeps the per-window loop (which decides per window).
    let t = stamp();
    let flat = flat_enabled(tokens)
        && w.gate_exps.wants_quant_act()
        && w.up_exps.wants_quant_act()
        && w.down_exps.wants_quant_act()
        && multi_q8_act_supported(w.gate_exps.ty())
        && multi_q8_act_supported(w.up_exps.ty())
        && multi_q8_act_supported(w.down_exps.ty());
    lap(t, sprof::PREP);
    sprof::arm(flat);
    if flat {
        // Under `SPILE_QUANT_ACT` every expert dots the *same* gathered rows
        // for gate and up, so the chunk's activation quantization is done once
        // here instead of once per expert window.
        let t = stamp();
        let xs_acts: Vec<Q8Act> = (0..tokens)
            .into_par_iter()
            .map(|t| Q8Act::quantize(&xs[t * hidden..(t + 1) * hidden]))
            .collect();
        lap(t, sprof::XS_Q);
        grouped_flat(cfg, w, tokens, picks, &groups, &xs_acts, out);
    } else {
        grouped_windows(cfg, w, xs, tokens, picks, &groups, out);
    }
    // The wall clock of the whole routed pass, the same span `moe.routed`
    // wraps in `block`: `sum` (the stamps) against `wall` is what says whether
    // the stamps cover the pass or the number is hiding unattributed work --
    // read next to the arm counts, because the per-window arm stamps nothing.
    wall(0, t_all);
}

/// The chunk's routed picks as flat per-expert token lists.
///
/// Built in one pass over `picks`; members of an expert are contiguous
/// (`start[e] .. start[e + 1]`), in token order, so a group is a slice of
/// `token` / `slot` / `weight` and the same slice position names the member's
/// row in the member-major activation buffers.
struct Groups {
    /// Members of expert `e` are `start[e] .. start[e + 1]`; `n_experts + 1` long.
    start: Vec<usize>,
    /// Chunk row of each member.
    token: Vec<usize>,
    /// Route slot of each member.
    slot: Vec<u32>,
    /// Router weight of each member.
    weight: Vec<f32>,
    /// `member_of[row * k + slot]` = that route slot's member index, or
    /// `u32::MAX` when the pick named an expert the model does not have.
    member_of: Vec<u32>,
}

impl Groups {
    fn build(picks: &[Vec<(usize, f32)>], n_experts: usize, k: usize) -> Self {
        let mut start = vec![0usize; n_experts + 1];
        for p in picks {
            for &(e, _) in p {
                if e < n_experts {
                    start[e + 1] += 1;
                }
            }
        }
        for e in 0..n_experts {
            start[e + 1] += start[e];
        }
        let total = start[n_experts];
        let mut token = vec![0usize; total];
        let mut slot = vec![0u32; total];
        let mut weight = vec![0.0f32; total];
        let mut member_of = vec![u32::MAX; picks.len() * k];
        let mut cursor = start.clone();
        for (t, p) in picks.iter().enumerate() {
            for (s, &(e, w)) in p.iter().enumerate() {
                if e >= n_experts || s >= k {
                    continue;
                }
                let i = cursor[e];
                cursor[e] += 1;
                token[i] = t;
                slot[i] = s as u32;
                weight[i] = w;
                member_of[t * k + s] = i as u32;
            }
        }
        Self {
            start,
            token,
            slot,
            weight,
            member_of,
        }
    }

    fn len(&self) -> usize {
        self.token.len()
    }
}

/// Fewest chunk rows the flat pass runs on.
///
/// The single-pass rewrite was meant to retire the ~750 fork-joins a chunk-64
/// layer spent one per `(expert, matrix)` window, and it does: three regions
/// instead of 768. It measures **no faster**: chunk 256 is a tie (32.5 vs 32.5
/// ms/token routed over three interleaved rounds, best sample 27.1 vs 32.6) and
/// chunk 64 is 50% *slower* (49-67 vs 31-42), because the flat pass materialises
/// every member's gate/up/down rows at once (10 MiB/layer at chunk 64) where the
/// per-window loop keeps one expert's ~2 members (16 KiB, L2-resident). So the
/// fork-joins were never the cost -- the row decode is -- and the serve's
/// chunk 64 keeps the per-window loop.
///
/// `SPILE_MOE_FLAT=1` forces the flat pass at any chunk (`=0` forces it off).
/// It is bit-exact to the per-window loop (the chunk-256 divergence that last
/// kept it off was `grouped_flat` reading
/// [`Qt::matmul_groups_acts_rowmajor`]'s row-major blocks as if they were
/// member-major -- see `flat_pass_is_bit_exact_to_the_windowed_reference`), and
/// at the serve's chunk-256 prefill it is simply faster: 13.77 vs 15.6
/// ms/token routed (75 vs 65 GMAC/s) over interleaved rounds on the 3050, since
/// three fork-joins replace 768 and the whole-chunk glue (`xs_acts` quantize,
/// `silu * up`, the weighted scatter, the route-order accumulate) runs as
/// parallel passes instead of sequentially inside the per-expert loop.
///
/// So chunk >= [`FLAT_MIN_TOKENS`] takes it by default. Chunk 64 keeps the
/// per-window loop: the flat pass materialises every member's gate/up/down rows
/// at once (10 MiB/layer at chunk 64) where the per-window loop keeps one
/// expert's ~2 members (16 KiB, L2-resident), and it measured 50% *slower*
/// there (49-67 vs 31-42 ms/token).
fn flat_enabled(tokens: usize) -> bool {
    match std::env::var("SPILE_MOE_FLAT").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => tokens >= FLAT_MIN_TOKENS,
    }
}

/// Chunk rows from which the flat pass beats the per-window loop.
///
/// Both arms are bit-identical, so this is purely a throughput choice, and it
/// must not jump a cliff just under the default chunk: a 512-token prefill
/// hands `prefill_tokens` 511 rows, so its second chunk is 255 and every layer
/// of that chunk used to fall back to the per-window loop. Measured on the
/// 3050 (qact, `SPILE_MOE_PROFILE` wall per chunk-layer): 93.1 ms flat at 256
/// rows versus 111.5 ms windows at 255, i.e. 18.4 ms per chunk-layer and
/// `moe.routed` 14.5 against 16.0 ms/token for a 512-token prefill (interleaved
/// old/new e2e: 16.49 -> 13.84, 15.23 -> 13.96). The crossover sits between 64
/// rows, where the flat pass is ~50% slower (see [`flat_enabled`]), and 128
/// rows, where it wins (51.7 against 59.3 ms per chunk-layer; 192 is 63.6
/// against 74.5). 128 therefore covers every partial tail chunk of a chunk-256
/// prefill while a short prompt keeps the per-window loop.
const FLAT_MIN_TOKENS: usize = 128;

/// The grouped routed pass as one parallel region per family.
///
/// `gate`, `up` and `down` each run every expert window as a single `par_iter`
/// over `(window, 32 rows)` jobs
/// ([`Qt::matmul_groups_acts_rowmajor`]), so the chunk pays three fork-joins
/// instead of one per `(expert, matrix)`. Every output is still the same
/// `dot_row_q8_act_multi` dot against the same activation, in the same block
/// order, so the chunk's rows are bit-identical to [`grouped_windows`] (and
/// therefore to the per-token path).
///
/// The one layout difference against the per-window loop is the missing
/// transpose, and it is not free: the flat kernel keeps each group's block
/// **row-major** (`[row r][member j]` at `r * n + j`, the buffer it would
/// transpose out of), while the per-window call hands back token-major
/// (`[member][row]`). So a member's `f` activated values sit at a stride of
/// the group's member count inside its block, not contiguously, and both the
/// `down` activation quantization and the routed scatter read them with that
/// stride. The dots are untouched -- same rows, same activations, same order --
/// so the values match the windowed path bit for bit.
fn grouped_flat(
    cfg: &Qwen4Config,
    w: &Moe,
    tokens: usize,
    picks: &[Vec<(usize, f32)>],
    groups: &Groups,
    xs_acts: &[Q8Act],
    out: &mut [f32],
) {
    let hidden = cfg.hidden;
    let f = cfg.ffn_expert;
    let k = cfg.n_experts_used.min(cfg.n_experts);
    let total = groups.len();
    debug_assert!(picks.len() <= tokens);
    if total == 0 {
        return;
    }
    let t_flat = stamp();
    // The experts that drew at least one token, in kernel order, with the
    // member count each block holds. `matmul_groups_acts_rowmajor` skips an
    // empty group without consuming output, so the blocks are laid out in
    // exactly this order.
    let t_lay = stamp();
    let live: Vec<(usize, usize)> = (0..cfg.n_experts)
        .map(|e| (e, groups.start[e + 1] - groups.start[e]))
        .filter(|&(_, n)| n > 0)
        .collect();
    // Block offset of each expert's `f * n` gate/up block and `hidden * n`
    // down block inside the flat output buffers.
    let (mut gbase, mut dbase) = (vec![0usize; cfg.n_experts], vec![0usize; cfg.n_experts]);
    let (mut goff, mut doff) = (0usize, 0usize);
    for &(e, n) in &live {
        gbase[e] = goff;
        goff += f * n;
        dbase[e] = doff;
        doff += hidden * n;
    }
    debug_assert_eq!((goff, doff), (f * total, hidden * total));

    // `gate`/`up` windows: the expert's `f` rows against its token list.
    let windows: Vec<ActGroup<'_>> = live
        .iter()
        .map(|&(e, n)| ActGroup {
            start: e * f,
            rows: f,
            order: &groups.token[groups.start[e]..groups.start[e] + n],
        })
        .collect();

    let (mut gate, mut up, mut down) = flat_buffers_take();
    gate.resize(f * total, 0.0);
    up.resize(f * total, 0.0);
    lap(t_lay, sprof::LAYOUT);
    let t = stamp();
    assert!(
        w.gate_exps
            .matmul_groups_acts_rowmajor(&windows, xs_acts, &mut gate),
        "gate_exps has no multi-activation kernel"
    );
    lap(t, sprof::GATE);
    let t = stamp();
    assert!(
        w.up_exps
            .matmul_groups_acts_rowmajor(&windows, xs_acts, &mut up),
        "up_exps has no multi-activation kernel"
    );
    lap(t, sprof::UP);
    let t = stamp();
    // `silu(gate) * up` is folded into the `down` activation quantize: each
    // member's row is gathered out of its expert's strided block column, the
    // two projections are combined exactly as the per-window loop combines them
    // on its token-major `act`, and the result is quantized in the same pass.
    // The chunk never materialises an `f * total` activated buffer, nor reads
    // one back.
    let member_expert: Vec<usize> = live
        .iter()
        .flat_map(|&(e, n)| std::iter::repeat_n(e, n))
        .collect();
    debug_assert_eq!(member_expert.len(), total);

    // `down` windows: the expert's `hidden` rows against its members' activated
    // rows, each gathered out of its strided block column and quantized once
    // (the per-window loop quantizes the same rows token-major inside each
    // window's own call).
    let down_acts: Vec<Q8Act> = (0..total)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; f],
            |act, i| {
                let e = member_expert[i];
                let n = groups.start[e + 1] - groups.start[e];
                let base = gbase[e] + (i - groups.start[e]);
                for (r, v) in act.iter_mut().enumerate() {
                    let j = base + r * n;
                    *v = silu(gate[j]) * up[j];
                }
                Q8Act::quantize(act)
            },
        )
        .collect();
    lap(t, sprof::ACT_Q);

    let t = stamp();
    let members: Vec<usize> = (0..total).collect();
    let dwindows: Vec<ActGroup<'_>> = live
        .iter()
        .map(|&(e, n)| ActGroup {
            start: e * hidden,
            rows: hidden,
            order: &members[groups.start[e]..groups.start[e] + n],
        })
        .collect();
    lap(t, sprof::DPREP);
    let t = stamp();
    down.resize(hidden * total + hidden, 0.0);
    // The trailing row stands in for a pick that named an expert the model does
    // not have; it is written by nothing, so it is zeroed here (8 KiB).
    down[hidden * total..].fill(0.0);
    assert!(
        w.down_exps
            .matmul_groups_acts_rowmajor(&dwindows, &down_acts, &mut down[..hidden * total]),
        "down_exps has no multi-activation kernel"
    );
    lap(t, sprof::DOWN);

    // Per token: each pick's `down` column is read straight out of its expert's
    // block, scaled by the router weight, summed in route order (slot 0 first)
    // and added onto the shared branch -- the same f32 adds the `prod` buffer
    // used to stage, with the `tokens * k * hidden` staging buffer, its
    // zero-fill, its write and its read-back gone. The trailing zero row in
    // `down` stands in for a pick that named an expert the model does not have,
    // so that slot contributes the same `+0.0` a zeroed `prod` row did.
    let t = stamp();
    out.par_chunks_mut(hidden).enumerate().for_each_init(
        || vec![0.0f32; hidden],
        |acc, (t, row)| {
            if t >= picks.len() {
                return;
            }
            acc.iter_mut().for_each(|a| *a = 0.0);
            for slot in 0..picks[t].len().min(k) {
                let (base, stride, weight) = match groups.member_of.get(t * k + slot) {
                    Some(&i) if i != u32::MAX => {
                        let i = i as usize;
                        let e = member_expert[i];
                        let n = groups.start[e + 1] - groups.start[e];
                        (dbase[e] + (i - groups.start[e]), n, groups.weight[i])
                    }
                    _ => (hidden * total, 0, 0.0),
                };
                for (r, a) in acc.iter_mut().enumerate() {
                    *a += weight * down[base + r * stride];
                }
            }
            for (o, a) in row.iter_mut().zip(acc.iter()) {
                *o += a;
            }
        },
    );
    lap(t, sprof::SCATTER);
    let t = stamp();
    flat_buffers_put(gate, up, down);
    lap(t, sprof::PUT);
    lap(t_flat, sprof::FLAT);
}

/// The flat pass' three projection buffers, reused across layer-chunks.
///
/// `gate`/`up` are `f * total` and `down` is `hidden * total` f32s -- 24 MiB at
/// the serve's chunk 256 (256 tokens x 8 picks = 2048 members) -- and every
/// layer-chunk allocated them afresh: a 24 MiB `mmap`, a page fault per 4 KiB,
/// a kernel-side zero-fill, then `munmap` on drop. The kernels write every
/// element of `gate[..f * total]` (`matmul_groups_acts_rowmajor` asserts its
/// output length is exactly the summed block size) and every element of
/// `down[..hidden * total]`, so the fill was pure overhead and the *values* are
/// unchanged by dropping it: the buffers only need `resize`, which neither
/// faults nor zeroes when the length is already right. Keeping them per thread
/// costs one 24 MiB working set and removes ~50 alloc/fault/zero rounds per
/// 256-token prefill chunk.
///
/// Only the caller thread touches them (`grouped_flat` is called from the layer
/// thread, never from inside a rayon job), so a `thread_local` `RefCell` is
/// enough; they are taken out for the call and put back before it returns, so a
/// re-entrant call would just allocate instead of aliasing.
mod flat_buf {
    use std::cell::RefCell;

    #[derive(Default)]
    pub struct Buffers {
        pub gate: Vec<f32>,
        pub up: Vec<f32>,
        pub down: Vec<f32>,
    }

    thread_local! {
        static BUF: RefCell<Buffers> = RefCell::new(Buffers::default());
    }

    pub fn take() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        BUF.with(|b| {
            let mut b = b.borrow_mut();
            (
                std::mem::take(&mut b.gate),
                std::mem::take(&mut b.up),
                std::mem::take(&mut b.down),
            )
        })
    }

    pub fn put(gate: Vec<f32>, up: Vec<f32>, down: Vec<f32>) {
        BUF.with(|b| {
            let mut b = b.borrow_mut();
            b.gate = gate;
            b.up = up;
            b.down = down;
        });
    }
}

use flat_buf::{put as flat_buffers_put, take as flat_buffers_take};

/// [`grouped_flat`]'s per-window fallback: one `matmul_rows` call per
/// `(expert, matrix)` window, exactly as the grouped path has always run it.
fn grouped_windows(
    cfg: &Qwen4Config,
    w: &Moe,
    xs: &[f32],
    tokens: usize,
    picks: &[Vec<(usize, f32)>],
    groups: &Groups,
    out: &mut [f32],
) {
    let hidden = cfg.hidden;
    let f = cfg.ffn_expert;
    let k = cfg.n_experts_used.min(cfg.n_experts);

    // `prod[(t * k + slot) * hidden]` = weight * the expert's down output for
    // that token, so each token can be summed in route order.
    let mut prod = vec![0.0f32; tokens * k * hidden];
    let mut xs_e: Vec<f32> = Vec::new();
    let mut gate: Vec<f32> = Vec::new();
    let mut up: Vec<f32> = Vec::new();
    let mut act: Vec<f32> = Vec::new();
    let mut down: Vec<f32> = Vec::new();
    // One transpose scratch for the whole chunk: every expert's three
    // projections reuse it instead of allocating `rows * tokens` apiece.
    let mut scratch: Vec<f32> = Vec::new();
    // Under `SPILE_QUANT_ACT` every expert dots the *same* gathered rows for
    // gate and up, so the chunk's activation quantization is done once here
    // instead of once per expert window (only `down`, whose input `act` is
    // per-expert, still quantizes its own rows).
    let hoisted = w.gate_exps.wants_quant_act();
    let xs_acts: Vec<Q8Act> = if hoisted {
        (0..tokens)
            .map(|t| Q8Act::quantize(&xs[t * hidden..(t + 1) * hidden]))
            .collect()
    } else {
        Vec::new()
    };

    for e in 0..cfg.n_experts {
        let (lo, hi) = (groups.start[e], groups.start[e + 1]);
        let n = hi - lo;
        if n == 0 {
            continue;
        }
        let ids = &groups.token[lo..hi];
        // The group's input rows, gathered so the kernel walks them contiguously.
        // This is the only gather the grouped path does: `n` hidden rows of
        // activations (64 tokens is 0.5 MiB), never weight bytes.
        xs_e.clear();
        xs_e.reserve(n * hidden);
        for &t in ids {
            xs_e.extend_from_slice(&xs[t * hidden..(t + 1) * hidden]);
        }
        gate.resize(n * f, 0.0);
        up.resize(n * f, 0.0);
        act.resize(n * f, 0.0);
        down.resize(n * hidden, 0.0);

        // Expert `e` owns rows `e * f ..` of gate/up and `e * hidden ..` of
        // down. Each call is one GEMM of the expert's rows against the group's
        // gathered tokens -- a weight row is decoded once and dotted against
        // every token of the group, straight out of the mapping, which is
        // llama.cpp's `mul_mat_id` shape. No expert bytes are copied anywhere.
        if hoisted {
            w.gate_exps.matmul_rows_scratch_acts_ord(
                e * f,
                f,
                &xs_e,
                ids,
                &mut gate,
                &mut scratch,
                &xs_acts,
            );
            w.up_exps.matmul_rows_scratch_acts_ord(
                e * f,
                f,
                &xs_e,
                ids,
                &mut up,
                &mut scratch,
                &xs_acts,
            );
        } else {
            w.gate_exps
                .matmul_rows_scratch(e * f, f, &xs_e, n, &mut gate, &mut scratch);
            w.up_exps
                .matmul_rows_scratch(e * f, f, &xs_e, n, &mut up, &mut scratch);
        }
        for i in 0..act.len() {
            act[i] = silu(gate[i]) * up[i];
        }
        w.down_exps
            .matmul_rows_scratch(e * hidden, hidden, &act, n, &mut down, &mut scratch);

        for i in 0..n {
            let base = (groups.token[lo + i] * k + groups.slot[lo + i] as usize) * hidden;
            let weight = groups.weight[lo + i];
            let d = &down[i * hidden..(i + 1) * hidden];
            for (p, v) in prod[base..base + hidden].iter_mut().zip(d) {
                *p = weight * v;
            }
        }
    }

    // Per token: the routed sum in route order, then onto the shared branch.
    let mut acc = vec![0.0f32; hidden];
    for (t, row) in out.chunks_exact_mut(hidden).enumerate() {
        acc.iter_mut().for_each(|a| *a = 0.0);
        for slot in 0..picks[t].len().min(k) {
            let base = (t * k + slot) * hidden;
            for (a, p) in acc.iter_mut().zip(&prod[base..base + hidden]) {
                *a += p;
            }
        }
        for (o, a) in row.iter_mut().zip(acc.iter()) {
            *o += a;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use crate::tensor::Qt;

    /// A full config with only the dimensions the MoE reads set to something.
    fn cfg(
        hidden: usize,
        n_experts: usize,
        n_used: usize,
        ffn_expert: usize,
        ffn_shared: usize,
    ) -> Qwen4Config {
        Qwen4Config {
            n_layers: 1,
            hidden,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: hidden,
            value_dim: hidden,
            rope_dim: 0,
            rope_sections: vec![0, 0, 0, 0],
            theta: 10_000.0,
            eps: 1e-6,
            n_experts,
            n_experts_used: n_used,
            ffn_expert,
            ffn_shared,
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
            indexer_heads: 0,
            indexer_key_dim: 0,
            indexer_top_k: 0,
            compress_ratios: vec![1],
            ple_layers: vec![],
            ple_ngram: 0,
            ple_heads_per_ngram: 0,
            ple_conv: 0,
            ple_eos: 0,
            ple_embd: 0,
            ctx: 8,
            vocab: 8,
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            ple_layer_multipliers: Vec::new(),
        }
    }

    /// An F32 tensor from row-major values.
    fn qt(rows: usize, cols: usize, data: &[f32]) -> Qt {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        Qt::from_parts(GgmlType::F32, rows, cols, bytes).unwrap()
    }

    fn zeros(rows: usize, cols: usize) -> Qt {
        qt(rows, cols, &vec![0.0; rows * cols])
    }

    /// Deterministic filler, so hand-built tensors are never all zeros by accident.
    fn ramp(n: usize, step: f32) -> Vec<f32> {
        (0..n).map(|i| ((i % 7) as f32 - 3.0) * step).collect()
    }

    /// The tiled F32 router must reproduce the per-token matvec bit for bit.
    ///
    /// The tile changes which loads are shared, not the arithmetic: each output
    /// keeps the eight-accumulator `acc[k] += w[8j+k] * x[8j+k]` chain and the
    /// lane-order sum, so the logits -- and every top-k pick made from them --
    /// are the ones the per-token loop produces. `cols = 40` keeps the 8-lane
    /// chain aligned, and `tokens = 9` runs the 2x4 tile, both 4-token
    /// sub-tiles and a one-token tail.
    #[test]
    fn tiled_router_is_bit_exact() {
        let (rows, cols, tokens) = (16, 40, 9);
        let w = qt(rows, cols, &ramp(rows * cols, 0.013));
        let xs: Vec<f32> = (0..tokens * cols)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.017)
            .collect();
        let mut want = vec![0f32; tokens * rows];
        for t in 0..tokens {
            w.matvec(
                &xs[t * cols..(t + 1) * cols],
                &mut want[t * rows..(t + 1) * rows],
            );
        }
        let mut got = vec![0f32; tokens * rows];
        assert!(
            route_f32_tiled(&w, &xs, tokens, &mut got),
            "tiled router declined an F32 window it should take"
        );
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "router logit {i} (token {}) differs: {a} vs {b}",
                i / rows
            );
        }
    }

    /// Micro-bench for the tiled router at the served geometry (test-only).
    ///
    /// Splits the per-call time into the kernel itself (rows written to a
    /// row-major scratch, no transpose, no allocation) and the full
    /// `route_f32_tiled` call (allocations + block loop + transpose), so a
    /// "route is slow" reading can be attributed.
    #[test]
    #[ignore]
    fn bench_route_shape() {
        let (rows, cols, tokens) = (256usize, 2048usize, 256usize);
        let w = qt(rows, cols, &ramp(rows * cols, 0.013));
        let xs: Vec<f32> = (0..tokens * cols)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.017)
            .collect();
        let reps = 20;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            let mut out = vec![0f32; tokens * rows];
            assert!(route_f32_tiled(&w, &xs, tokens, &mut out));
            std::hint::black_box(&out);
        }
        let full = t0.elapsed().as_secs_f64() / reps as f64;
        // Kernel only: same tile loop, row-major output, no transpose.
        let wbase = RouteWeights(w.data().as_ptr() as *const f32);
        let mut tmp = vec![0f32; rows * tokens];
        let t1 = std::time::Instant::now();
        for _ in 0..reps {
            tmp.par_chunks_mut(2 * tokens)
                .enumerate()
                .for_each(|(p, chunk)| {
                    let r0 = p * 2;
                    unsafe {
                        let w0 = wbase.row(r0, cols);
                        let w1 = wbase.row(r0 + 1, cols);
                        let (o0, o1) = chunk.split_at_mut(tokens);
                        let (p0, p1) = (o0.as_mut_ptr(), o1.as_mut_ptr());
                        let mut t = 0;
                        while t + 4 <= tokens {
                            route_tile_2x4(
                                w0,
                                w1,
                                xs.as_ptr().add(t * cols),
                                cols,
                                cols,
                                p0.add(t),
                                p1.add(t),
                                1,
                            );
                            t += 4;
                        }
                    }
                });
            std::hint::black_box(&tmp);
        }
        let kern = t1.elapsed().as_secs_f64() / reps as f64;
        let macs = (rows * cols * tokens) as f64;
        eprintln!(
            "route bench rows={rows} cols={cols} tokens={tokens}: full {:.2} ms ({:.1} GMAC/s), kernel {:.2} ms ({:.1} GMAC/s), overhead {:.2} ms",
            full * 1e3,
            macs / full / 1e9,
            kern * 1e3,
            macs / kern / 1e9,
            (full - kern) * 1e3
        );
    }

    fn close(out: &[f32], expect: &[f32]) {
        assert_eq!(out.len(), expect.len());
        for (o, e) in out.iter().zip(expect) {
            assert!((o - e).abs() < 1e-6, "{o} != {e}");
        }
    }

    #[test]
    fn cached_reads_iq_experts_exactly() {
        // hidden = ffn_expert = 256 so the IQ block types fit whole rows.
        let c = cfg(256, 2, 1, 256, 256);
        let block = |d: f32, seed: u8| -> Vec<u8> {
            let mut b = vec![0u8; 98];
            b[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            for (i, q) in b[2..].iter_mut().enumerate() {
                *q = ((i as u8).wrapping_mul(37).wrapping_add(seed)) % 251;
            }
            b
        };
        let iq3 = |rows: usize, seed: u8| -> Qt {
            let data: Vec<u8> = (0..rows).flat_map(|_| block(0.1, seed)).collect();
            Qt::from_parts(GgmlType::IQ3_XXS, rows, 256, data).unwrap()
        };
        let mut xs = vec![0u8; 136];
        xs[0..2].copy_from_slice(&half::f16::from_f32(0.2).to_bits().to_le_bytes());
        for (i, q) in xs[4..].iter_mut().enumerate() {
            *q = (i as u8).wrapping_mul(13) % 199;
        }
        let iq4 = |rows: usize| -> Qt {
            let data: Vec<u8> = (0..rows).flat_map(|_| xs.clone()).collect();
            Qt::from_parts(GgmlType::IQ4_XS, rows, 256, data).unwrap()
        };
        let mut router = vec![0.0f32; 512];
        router[256] = 1.0; // second expert wins
        let w = Moe {
            gate_inp: qt(2, 256, &router),
            gate_inp_shexp: vec![0.0; 256],
            gate_exps: iq3(c.ffn_expert * c.n_experts, 3),
            up_exps: iq3(c.ffn_expert * c.n_experts, 5),
            down_exps: iq4(c.hidden * c.n_experts),
            gate_sh: qt(256, 256, &vec![0.01; 256 * 256]),
            up_sh: qt(256, 256, &vec![0.01; 256 * 256]),
            down_sh: qt(256, 256, &vec![0.01; 256 * 256]),
        };
        let x: Vec<f32> = (0..256).map(|i| (i as f32 * 0.01) - 1.0).collect();
        let uncached = forward(&c, &w, &x);
        let mut cache = crate::cache::ExpertCache::new(16 * 1024 * 1024);
        let cached = forward_cached(&c, &w, &x, &mut cache, 0);
        assert_eq!(uncached, cached, "cached IQ expert path differs");
        assert!(cached.iter().all(|v| v.is_finite()), "{cached:?}");
    }

    #[test]
    fn forward_is_deterministic_and_hidden_sized() {
        let c = cfg(4, 3, 2, 2, 3);
        let x = [0.5, -0.25, 0.75, 1.0];
        let w = Moe {
            gate_inp: qt(3, 4, &ramp(12, 0.1)),
            gate_inp_shexp: ramp(4, 0.25),
            gate_exps: qt(6, 4, &ramp(24, 0.05)),
            up_exps: qt(6, 4, &ramp(24, 0.07)),
            down_exps: qt(12, 2, &ramp(24, 0.03)),
            gate_sh: qt(3, 4, &ramp(12, 0.11)),
            up_sh: qt(3, 4, &ramp(12, 0.13)),
            down_sh: qt(4, 3, &ramp(12, 0.17)),
        };
        let a = forward(&c, &w, &x);
        assert_eq!(a.len(), c.hidden);
        assert_eq!(a, forward(&c, &w, &x));
    }

    #[test]
    fn top_one_router_equals_the_picked_experts_branch() {
        let c = cfg(4, 3, 1, 2, 3);
        let x = [0.5, -0.25, 0.75, 1.0];
        // Only expert 1 has a nonzero router row, so it is the top-1 pick.
        let mut router = vec![0.0; 12];
        router[4..8].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        // Expert 1 (gate/up rows 2..4): gate reads x0/x1, up reads x2/x3.
        let mut gate_exps = vec![0.0; 6 * 4];
        gate_exps[8..12].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        gate_exps[12..16].copy_from_slice(&[0.0, 1.0, 0.0, 0.0]);
        let mut up_exps = vec![0.0; 6 * 4];
        up_exps[8..12].copy_from_slice(&[0.0, 0.0, 1.0, 0.0]);
        up_exps[12..16].copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
        // down_exps rows are expert * hidden + row; expert 1 owns rows 4..8.
        let mut down_exps = vec![0.0; 12 * 2];
        down_exps[8..10].copy_from_slice(&[1.0, 0.0]);
        down_exps[10..12].copy_from_slice(&[0.0, 1.0]);
        let w = Moe {
            gate_inp: qt(3, 4, &router),
            gate_inp_shexp: vec![0.0; 4],
            gate_exps: qt(6, 4, &gate_exps),
            up_exps: qt(6, 4, &up_exps),
            down_exps: qt(12, 2, &down_exps),
            gate_sh: qt(3, 4, &[1.0; 12]),
            up_sh: qt(3, 4, &[1.0; 12]),
            // A zero shared down keeps the shared branch out of the result.
            down_sh: zeros(4, 3),
        };
        let out = forward(&c, &w, &x);
        // Top-1 renormalises to weight 1, so the output is exactly the branch.
        let expect = [silu(0.5) * 0.75, silu(-0.25), 0.0, 0.0];
        close(&out, &expect);
    }

    #[test]
    fn top_k_weights_are_renormalised_to_one() {
        let c = cfg(2, 4, 2, 2, 3);
        let x = [1.0, 0.5];
        let w = Moe {
            gate_inp: qt(4, 2, &[0.1, 0.0, 0.5, 0.2, -0.3, 0.4, 0.0, 0.0]),
            gate_inp_shexp: vec![0.0; 2],
            gate_exps: zeros(8, 2),
            up_exps: zeros(8, 2),
            down_exps: zeros(8, 2),
            gate_sh: zeros(3, 2),
            up_sh: zeros(3, 2),
            down_sh: zeros(2, 3),
        };
        let picked = route(&c, &w, &x);
        assert_eq!(picked.len(), 2);
        let total: f32 = picked.iter().map(|(_, p)| p).sum();
        assert!((total - 1.0).abs() < 1e-6, "{total}");
        // Heaviest first, distinct experts.
        assert!(picked[0].1 >= picked[1].1);
        assert_ne!(picked[0].0, picked[1].0);
    }

    #[test]
    fn shared_expert_is_sigmoid_gated_and_added() {
        let c = cfg(4, 2, 1, 2, 3);
        let x = [0.5, -0.25, 0.75, 1.0];
        // Expert 0 wins the top-1 tie and its branch reads x0/x1 -> x2/x3.
        let mut gate_exps = vec![0.0; 4 * 4];
        gate_exps[0..4].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        gate_exps[4..8].copy_from_slice(&[0.0, 1.0, 0.0, 0.0]);
        let mut up_exps = vec![0.0; 4 * 4];
        up_exps[0..4].copy_from_slice(&[0.0, 0.0, 1.0, 0.0]);
        up_exps[4..8].copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
        let mut down_exps = vec![0.0; 8 * 2];
        down_exps[0..2].copy_from_slice(&[1.0, 0.0]);
        down_exps[2..4].copy_from_slice(&[0.0, 1.0]);
        let w = Moe {
            gate_inp: zeros(2, 4),
            // gate_val = 0, so the shared branch is scaled by sigmoid(0) = 0.5.
            gate_inp_shexp: vec![0.0; 4],
            gate_exps: qt(4, 4, &gate_exps),
            up_exps: qt(4, 4, &up_exps),
            down_exps: qt(8, 2, &down_exps),
            // Shared gate reads x0..x2, up passes x3 (1.0), down copies the 3.
            gate_sh: qt(
                3,
                4,
                &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            ),
            up_sh: qt(
                3,
                4,
                &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ),
            down_sh: qt(
                4,
                3,
                &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ),
        };
        let out = forward(&c, &w, &x);
        // Routed (weight 1) plus 0.5 * shared, added on top.
        let routed = [silu(0.5) * 0.75, silu(-0.25), 0.0, 0.0];
        let shared = [silu(0.5), silu(-0.25), silu(0.75), 0.0];
        let expect: Vec<f32> = routed
            .iter()
            .zip(shared)
            .map(|(r, s)| r + 0.5 * s)
            .collect();
        close(&out, &expect);
    }

    /// A 1D tensor from raw values of `ty` (whole blocks only).
    fn qt_typed(ty: GgmlType, rows: usize, cols: usize, data: &[f32]) -> Qt {
        let bytes: Vec<u8> = match ty {
            GgmlType::F32 => data.iter().flat_map(|v| v.to_le_bytes()).collect(),
            GgmlType::F16 => data
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
                .collect(),
            GgmlType::Q8_0 => {
                // One block per 32 values: an f16 scale of 0.01, then q = round(v / d).
                let mut out = Vec::new();
                for chunk in data.chunks(32) {
                    let d = 0.01f32;
                    out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
                    for &v in chunk {
                        out.push((v / d).round() as i8 as u8);
                    }
                }
                out
            }
            other => panic!("no builder for {other:?}"),
        };
        Qt::from_parts(ty, rows, cols, bytes).unwrap()
    }

    /// A full Moe with every tensor non-trivial, all of type `ty`.
    fn moe_of(ty: GgmlType, hidden: usize, n_experts: usize, ffn_expert: usize) -> Moe {
        Moe {
            gate_inp: qt_typed(ty, n_experts, hidden, &ramp(n_experts * hidden, 0.1)),
            gate_inp_shexp: ramp(hidden, 0.25),
            gate_exps: qt_typed(
                ty,
                n_experts * ffn_expert,
                hidden,
                &ramp(n_experts * ffn_expert * hidden, 0.05),
            ),
            up_exps: qt_typed(
                ty,
                n_experts * ffn_expert,
                hidden,
                &ramp(n_experts * ffn_expert * hidden, 0.07),
            ),
            down_exps: qt_typed(
                ty,
                n_experts * hidden,
                ffn_expert,
                &ramp(n_experts * hidden * ffn_expert, 0.03),
            ),
            gate_sh: qt_typed(ty, ffn_expert, hidden, &ramp(ffn_expert * hidden, 0.11)),
            up_sh: qt_typed(ty, ffn_expert, hidden, &ramp(ffn_expert * hidden, 0.13)),
            down_sh: qt_typed(ty, hidden, ffn_expert, &ramp(hidden * ffn_expert, 0.17)),
        }
    }

    #[test]
    fn cached_forward_is_bit_identical_to_uncached() {
        // F32 and F16 rows take the scalar block-dot path, where
        // dequantize-then-dot is bit-identical by construction.
        for ty in [GgmlType::F32, GgmlType::F16] {
            let c = cfg(32, 4, 2, 32, 32);
            let w = moe_of(ty, 32, 4, 32);
            // Big enough for every expert, so nothing ever falls back.
            let mut cache = ExpertCache::new(1 << 20);
            for i in 0..5 {
                let x = ramp(32, 0.1 + i as f32 * 0.05);
                let plain = forward(&c, &w, &x);
                let cached = forward_cached(&c, &w, &x, &mut cache, 3);
                assert_eq!(plain, cached, "{ty:?} x{i}: cached path diverged");
            }
        }
    }

    #[test]
    fn cached_forward_matches_the_avx2_kernels_within_tolerance() {
        // Q8_0 rows go through the AVX2 dot_row kernel, which reassociates the
        // sum (the repo's dot_row_matches_the_scalar_loop allows 1e-4 for the
        // same reason), so the cached dequantize-then-dot path agrees only to
        // that tolerance.
        let c = cfg(32, 4, 2, 32, 32);
        let w = moe_of(GgmlType::Q8_0, 32, 4, 32);
        let mut cache = ExpertCache::new(1 << 20);
        for i in 0..5 {
            let x = ramp(32, 0.1 + i as f32 * 0.05);
            let plain = forward(&c, &w, &x);
            let cached = forward_cached(&c, &w, &x, &mut cache, 3);
            for (p, k) in plain.iter().zip(&cached) {
                assert!((p - k).abs() <= 1e-4 * p.abs().max(1.0), "x{i}: {p} vs {k}");
            }
        }
    }

    #[test]
    fn cached_forward_hits_on_the_second_call() {
        let c = cfg(32, 4, 2, 32, 32);
        let w = moe_of(GgmlType::F32, 32, 4, 32);
        let mut cache = ExpertCache::new(1 << 20);
        let x = ramp(32, 0.1);
        forward_cached(&c, &w, &x, &mut cache, 0);
        let first = cache.stats();
        assert_eq!(
            first.misses, c.n_experts_used as u64,
            "a cold call misses every pick"
        );
        forward_cached(&c, &w, &x, &mut cache, 0);
        let second = cache.stats();
        assert_eq!(first.hits, 0);
        // The second call on the same experts is all hits: no new misses, and
        // exactly one hit per picked expert.
        assert_eq!(second.misses, first.misses, "the second call must not miss");
        assert_eq!(
            second.hits - first.hits,
            c.n_experts_used as u64,
            "the second call must be all hits"
        );
        assert_eq!(second.evictions, 0);
    }

    /// Grouped expert batching must be bit-identical to the per-token chunked
    /// path, for tokens that share experts, tokens that pick disjoint experts,
    /// and both cache states (warm entries and the streamed fallback).
    #[test]
    fn grouped_chunk_matches_per_token_routing() {
        let c = cfg(32, 4, 2, 32, 32);
        let w = moe_of(GgmlType::F32, 32, 4, 32);
        let tokens = 6;
        // Tokens 0..3 are the same row (same picks), 3..6 are distinct: one
        // chunk holds both a shared group and disjoint groups.
        let mut xs = Vec::new();
        for t in 0..tokens {
            let base = if t < 3 { 0.1 } else { 0.1 + t as f32 * 0.07 };
            xs.extend(ramp(32, base));
        }
        // A warm cache (every expert admitted) and a budget too small to hold
        // one (the streamed fallback) must both agree.
        for budget in [1usize << 20, 16] {
            let mut a = ExpertCache::new(budget);
            let mut b = ExpertCache::new(budget);
            let per_token = forward_chunk_mode(&c, &w, &xs, tokens, &mut a, 0, Routed::PerToken);
            let grouped = forward_chunk_mode(&c, &w, &xs, tokens, &mut b, 0, Routed::Grouped);
            assert_eq!(
                per_token, grouped,
                "grouped chunk differs with a {budget} byte cache"
            );
        }
        // ... and the chunk equals the per-token `forward_cached` loop the
        // sequential prefill runs, for every token.
        let mut cache = ExpertCache::new(1 << 20);
        let grouped = forward_chunk_mode(&c, &w, &xs, tokens, &mut cache, 0, Routed::Grouped);
        let mut cache = ExpertCache::new(1 << 20);
        for t in 0..tokens {
            let x = &xs[t * 32..(t + 1) * 32];
            let want = forward_cached(&c, &w, x, &mut cache, 0);
            assert_eq!(
                &grouped[t * 32..(t + 1) * 32],
                &want[..],
                "token {t} differs from the sequential forward_cached row"
            );
        }
    }

    /// Grouped batching must stay bit-identical for the quant types the real
    /// checkpoint uses, not only for F32.
    ///
    /// This is the substitution the grouped path makes: it dots the expert's
    /// rows straight out of the mapping with the dequantize-once kernel, while
    /// the per-token path dots cached bytes with `dot_row` once per token.
    /// `Q8_0` and `IQ3_XXS` are the two group-32 plans the model's gate/up
    /// tensors use.
    #[test]
    fn grouped_chunk_is_bit_identical_for_quant_types() {
        // 256-value rows so an IQ3_XXS block covers a whole row.
        let iq3 = |rows: usize, seed: u8| -> Qt {
            let data: Vec<u8> = (0..rows)
                .flat_map(|_| {
                    let mut b = vec![0u8; 98];
                    b[0..2].copy_from_slice(&half::f16::from_f32(0.05).to_bits().to_le_bytes());
                    for (i, q) in b[2..].iter_mut().enumerate() {
                        *q = ((i as u8).wrapping_mul(37).wrapping_add(seed)) % 251;
                    }
                    b
                })
                .collect();
            Qt::from_parts(GgmlType::IQ3_XXS, rows, 256, data).unwrap()
        };
        for ty in [GgmlType::Q8_0, GgmlType::IQ3_XXS] {
            let c = cfg(256, 4, 2, 256, 256);
            // `qt_typed` only quantizes F32/F16/Q8_0, so build the IQ tensors
            // from raw blocks.
            let w = if ty == GgmlType::IQ3_XXS {
                Moe {
                    gate_inp: iq3(4, 11),
                    gate_inp_shexp: ramp(256, 0.25),
                    gate_exps: iq3(4 * 256, 3),
                    up_exps: iq3(4 * 256, 5),
                    down_exps: iq3(4 * 256, 7),
                    gate_sh: iq3(256, 13),
                    up_sh: iq3(256, 17),
                    down_sh: iq3(256, 19),
                }
            } else {
                moe_of(ty, 256, 4, 256)
            };
            let tokens = 5;
            let mut xs = Vec::new();
            for t in 0..tokens {
                xs.extend(ramp(256, 0.1 + t as f32 * 0.06));
            }
            // Warm cache (per-token path reads cached bytes) and a budget that
            // cannot hold an expert (it reads the mapping instead).
            for budget in [1usize << 22, 16] {
                let mut a = ExpertCache::new(budget);
                let mut b = ExpertCache::new(budget);
                let per_token =
                    forward_chunk_mode(&c, &w, &xs, tokens, &mut a, 0, Routed::PerToken);
                let grouped = forward_chunk_mode(&c, &w, &xs, tokens, &mut b, 0, Routed::Grouped);
                for (i, (p, g)) in per_token.iter().zip(&grouped).enumerate() {
                    assert_eq!(
                        p.to_bits(),
                        g.to_bits(),
                        "{ty:?} budget {budget} element {i}"
                    );
                }
            }
        }
    }

    /// `grouped_windows`' hoisted per-expert loop, spelled out against the raw
    /// row bytes: one integer dot per `(row, member)`, gate/up against the
    /// chunk's activation for that member's token, `down` against the member's
    /// own quantized `silu(gate) * up` row, and the routed sum in route order.
    ///
    /// This is the documented windowed semantics (token-major per expert,
    /// contiguous member rows) without any env knob, so it pins the flat pass's
    /// block layout even when `SPILE_QUANT_ACT` is off -- that flag is what
    /// makes `grouped_windows` take the same integer branch.
    fn windowed_reference(
        c: &Qwen4Config,
        w: &Moe,
        xs: &[f32],
        tokens: usize,
        picks: &[Vec<(usize, f32)>],
        groups: &Groups,
    ) -> Vec<f32> {
        let (hidden, f) = (c.hidden, c.ffn_expert);
        let k = c.n_experts_used.min(c.n_experts);
        let nx = GgmlType::Q8_0.n_bytes_for(hidden).unwrap();
        let nf = GgmlType::Q8_0.n_bytes_for(f).unwrap();
        let dot = |data: &[u8], row: usize, nb: usize, act: &Q8Act| -> f32 {
            dot_row_q8_act(GgmlType::Q8_0, &data[row * nb..(row + 1) * nb], act)
                .expect("Q8_0 has an integer activation kernel")
        };
        let xs_acts: Vec<Q8Act> = (0..tokens)
            .map(|t| Q8Act::quantize(&xs[t * hidden..(t + 1) * hidden]))
            .collect();
        let mut prod = vec![0.0f32; tokens * k * hidden];
        for e in 0..c.n_experts {
            let (lo, hi) = (groups.start[e], groups.start[e + 1]);
            for i in lo..hi {
                let token = groups.token[i];
                let act = &xs_acts[token];
                let mut actv = vec![0.0f32; f];
                for (r, v) in actv.iter_mut().enumerate() {
                    let g = dot(w.gate_exps.data(), e * f + r, nx, act);
                    let u = dot(w.up_exps.data(), e * f + r, nx, act);
                    *v = silu(g) * u;
                }
                let actq = Q8Act::quantize(&actv);
                let base = (token * k + groups.slot[i] as usize) * hidden;
                let weight = groups.weight[i];
                for r in 0..hidden {
                    prod[base + r] = weight * dot(w.down_exps.data(), e * hidden + r, nf, &actq);
                }
            }
        }
        let mut out = vec![0.0f32; tokens * hidden];
        let mut acc = vec![0.0f32; hidden];
        for (t, row) in out.chunks_exact_mut(hidden).enumerate() {
            acc.iter_mut().for_each(|a| *a = 0.0);
            for slot in 0..picks[t].len().min(k) {
                let base = (t * k + slot) * hidden;
                for (a, p) in acc.iter_mut().zip(&prod[base..base + hidden]) {
                    *a += p;
                }
            }
            for (o, a) in row.iter_mut().zip(acc.iter()) {
                *o += a;
            }
        }
        out
    }

    /// The flat pass must be bit-exact to the windowed one on a realistic
    /// multi-expert chunk.
    ///
    /// `grouped_flat` reads `matmul_groups_acts_rowmajor`'s output blocks
    /// directly, and those are row-major *inside each group's block*
    /// (`[row r][member j]` at `r * n + j`), while the per-window loop reads
    /// the token-major transpose. Consuming a block as if it were member-major
    /// permutes every member's activation and no assertion fires -- that is how
    /// flat drifted from the windowed path at chunk 256+ while still producing
    /// finite numbers -- so this test pins the layout: 40 tokens routed to
    /// three of eight experts (about fifteen members per expert, so `n` is
    /// neither 1 nor `ffn_expert`) against a per-window reference, bit for bit.
    #[test]
    fn flat_pass_is_bit_exact_to_the_windowed_reference() {
        if !multi_q8_act_supported(GgmlType::Q8_0) {
            return;
        }
        // Q8_0 rows are whole 32-value blocks: 128 = 4 blocks, 96 = 3.
        let (hidden, f, n_experts, n_used, tokens) = (128, 96, 8, 3, 40);
        let c = cfg(hidden, n_experts, n_used, f, f);
        let w = moe_of(GgmlType::Q8_0, hidden, n_experts, f);
        let xs: Vec<f32> = (0..tokens)
            .flat_map(|t| ramp(hidden, 0.1 + (t % 5) as f32 * 0.037))
            .collect();
        // Overlapping picks (experts repeat across tokens, no token picks the
        // same expert twice) with distinct weights.
        let picks: Vec<Vec<(usize, f32)>> = (0..tokens)
            .map(|t| {
                (0..n_used)
                    .map(|s| ((t * 3 + s * 5 + t / 7) % n_experts, 0.5 / (s as f32 + 1.0)))
                    .collect()
            })
            .collect();
        let groups = Groups::build(&picks, n_experts, n_used);
        assert!(
            groups.token.len() > 2 * n_experts,
            "the chunk must draw multi-member groups, got {} members",
            groups.token.len()
        );

        let xs_acts: Vec<Q8Act> = (0..tokens)
            .map(|t| Q8Act::quantize(&xs[t * hidden..(t + 1) * hidden]))
            .collect();
        let mut flat = vec![0.0f32; tokens * hidden];
        grouped_flat(&c, &w, tokens, &picks, &groups, &xs_acts, &mut flat);
        assert!(
            flat.iter().any(|v| *v != 0.0),
            "the chunk must produce a non-zero routed branch"
        );

        let want = windowed_reference(&c, &w, &xs, tokens, &picks, &groups);
        for (i, (a, b)) in flat.iter().zip(&want).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "element {i}: flat {a} vs windowed {b}"
            );
        }

        // ... and against `grouped_windows` itself where it takes the same
        // integer branch (it branches on `SPILE_QUANT_ACT`, which this test
        // cannot set for a runner that already read it).
        if w.gate_exps.wants_quant_act() && w.down_exps.wants_quant_act() {
            let mut windows = vec![0.0f32; tokens * hidden];
            grouped_windows(&c, &w, &xs, tokens, &picks, &groups, &mut windows);
            for (i, (a, b)) in flat.iter().zip(&windows).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "element {i}: flat {a} vs windows {b}"
                );
            }
        }
    }

    /// A streamed-bytes tensor: `rows x cols` of `ty`, block scale 0.02 and
    /// pseudo-random payload (the same filler as tensor.rs' stream bench), so a
    /// pass over it must come from DRAM the way the served experts do.
    fn qt_streamed(ty: GgmlType, rows: usize, cols: usize, seed: u64) -> Qt {
        let (be, bb) = ty.block();
        assert_eq!(cols % be, 0, "cols must be whole blocks");
        let row_bytes = cols / be * bb;
        let mut data = vec![0u8; row_bytes * rows];
        let mut s = seed | 1;
        let mut lcg = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        let d = half::f16::from_f32(0.02).to_bits().to_le_bytes();
        for b in data.chunks_exact_mut(bb) {
            b[0] = d[0];
            b[1] = d[1];
            for v in b[2..].iter_mut() {
                *v = (lcg() & 0xFF) as u8;
            }
        }
        Qt::from_parts(ty, rows, cols, data).unwrap()
    }

    /// The bench-vs-e2e gap probe: **one chunk-256 routed layer with the real
    /// per-expert token sets**, timed per glue section and per path.
    ///
    /// [`crate::tensor`]'s `grouped_stream_bench` hands every expert the same 8
    /// acts (`order = 0..8`), so its 108-140 GMAC/s at 6T on the 3050 is the
    /// kernel ceiling with L1-hot activations and no glue. The served chunk
    /// instead has 256 distinct member lists (each token picks 8 of 256
    /// experts), an `xs_e` gather per expert, and four whole-chunk glue passes.
    /// This builds exactly that — `(t + 23 s) % 256` gives every expert 8
    /// members and every token 8 distinct experts — and times the pieces:
    ///
    /// ```text
    /// SPILE_QUANT_ACT=1 cargo test --release --lib mimic_chunk256 -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "timing probe, not a correctness gate"]
    fn mimic_chunk256_bench() {
        let (hidden, f, experts, k, tokens) = (2048usize, 512usize, 256usize, 8usize, 256usize);
        let (gate_ty, down_ty) = (GgmlType::IQ3_XXS, GgmlType::IQ4_XS);
        if !(multi_q8_act_supported(gate_ty) && multi_q8_act_supported(down_ty)) {
            eprintln!("skipping: no multi-activation kernel for {gate_ty:?}/{down_ty:?}");
            return;
        }
        let c = cfg(hidden, experts, k, f, f);
        let w = Moe {
            gate_inp: zeros(1, 1),
            gate_inp_shexp: vec![0.0; 1],
            gate_exps: qt_streamed(gate_ty, experts * f, hidden, 0xA5A5),
            up_exps: qt_streamed(gate_ty, experts * f, hidden, 0x5A5A),
            down_exps: qt_streamed(down_ty, experts * hidden, f, 0x1234),
            gate_sh: zeros(1, 1),
            up_sh: zeros(1, 1),
            down_sh: zeros(1, 1),
        };
        let gate_bytes = w.gate_exps.data().len() * 2;
        let down_bytes = w.down_exps.data().len();
        let xs: Vec<f32> = ramp(tokens * hidden, 0.031);
        let picks: Vec<Vec<(usize, f32)>> = (0..tokens)
            .map(|t| {
                (0..k)
                    .map(|s| ((t + s * 23) % experts, 0.5 / (s as f32 + 1.0)))
                    .collect()
            })
            .collect();
        let groups = Groups::build(&picks, experts, k);
        assert_eq!(groups.token.len(), tokens * k, "all picks must land");
        // Every expert must draw exactly 8 members, like a real chunk.
        let members: Vec<usize> = (0..experts)
            .map(|e| groups.start[e + 1] - groups.start[e])
            .collect();
        assert_eq!(members.iter().filter(|&&n| n == k).count(), experts);
        let xs_acts: Vec<Q8Act> = (0..tokens)
            .map(|t| Q8Act::quantize(&xs[t * hidden..(t + 1) * hidden]))
            .collect();
        let total = groups.len();
        let macs = (tokens * k) as f64 * (3.0 * (f * hidden) as f64);
        println!(
            "chunk {tokens}: gate+up {:.0} MB + down {:.0} MB = {:.0} MB streamed per layer-chunk; \
             hoisted={} flat-eligible={}",
            gate_bytes as f64 / 1e6,
            down_bytes as f64 / 1e6,
            (gate_bytes + down_bytes) as f64 / 1e6,
            w.gate_exps.wants_quant_act(),
            w.gate_exps.wants_quant_act()
                && w.up_exps.wants_quant_act()
                && w.down_exps.wants_quant_act()
        );
        const REPS: usize = 3;
        for threads in [1usize, 6] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    // (a) chunk activation quantize (once per chunk).
                    let t = Instant::now();
                    for _ in 0..REPS {
                        let a: Vec<Q8Act> = (0..tokens)
                            .into_par_iter()
                            .map(|t| Q8Act::quantize(&xs[t * hidden..(t + 1) * hidden]))
                            .collect();
                        std::hint::black_box(&a);
                    }
                    let q = t.elapsed().as_secs_f64() / REPS as f64;
                    // (b) per-expert xs_e gather (only the windowed path pays it).
                    let mut buf = vec![0.0f32; k * hidden];
                    let t = Instant::now();
                    for _ in 0..REPS {
                        for e in 0..experts {
                            let ids = &groups.token[groups.start[e]..groups.start[e + 1]];
                            buf.clear();
                            for &tk in ids {
                                buf.extend_from_slice(&xs[tk * hidden..(tk + 1) * hidden]);
                            }
                            std::hint::black_box(&buf);
                        }
                    }
                    let g = t.elapsed().as_secs_f64() / REPS as f64;
                    // (c) the windowed chain.
                    let mut outw = vec![0.0f32; tokens * hidden];
                    let t = Instant::now();
                    for _ in 0..REPS {
                        outw.iter_mut().for_each(|v| *v = 0.0);
                        grouped_windows(&c, &w, &xs, tokens, &picks, &groups, &mut outw);
                    }
                    let win = t.elapsed().as_secs_f64() / REPS as f64;
                    // (d) the flat pass.
                    let mut outf = vec![0.0f32; tokens * hidden];
                    let t = Instant::now();
                    for _ in 0..REPS {
                        outf.iter_mut().for_each(|v| *v = 0.0);
                        grouped_flat(&c, &w, tokens, &picks, &groups, &xs_acts, &mut outf);
                    }
                    let flat = t.elapsed().as_secs_f64() / REPS as f64;
                    // (f) the full served path -- `Groups::build`, the cache
                    // bookkeeping, the chunk `xs_acts` quantize and the flat
                    // pass: exactly what `moe.routed` wraps, so a bench-vs-serve
                    // gap that is not a kernel is visible here.
                    let mut cache = ExpertCache::new(0);
                    let mut out_full = vec![0.0f32; tokens * hidden];
                    let t = Instant::now();
                    for _ in 0..REPS {
                        out_full.iter_mut().for_each(|v| *v = 0.0);
                        grouped_routed(&c, &w, &xs, tokens, &picks, &mut cache, 0, &mut out_full);
                    }
                    let full = t.elapsed().as_secs_f64() / REPS as f64;
                    assert_eq!(out_full, outf, "grouped_routed must match grouped_flat");
                    // (e) the flat pass' whole-chunk glue alone: silu over
                    // `f * total`, the weighted prod multiply, the route-order
                    // accumulate. Uniform-sized expert blocks put member `i`'s
                    // strided column at `i * k + r * k`.
                    let mut gate = vec![0.5f32; f * total];
                    let down = vec![0.25f32; hidden * total];
                    let mut prod = vec![0.0f32; tokens * k * hidden];
                    let t = Instant::now();
                    for _ in 0..REPS {
                        gate.par_iter_mut().for_each(|g| *g = silu(*g) * 0.5);
                        prod.par_chunks_mut(hidden)
                            .enumerate()
                            .for_each(|(row, p)| {
                                let i = row % total;
                                let weight = groups.weight[i];
                                // Member `i`'s column in expert `i / k`'s block:
                                // rows stride by `k` floats, the member picks
                                // the lane (the flat pass' real read pattern).
                                let base = (i / k) * hidden * k + (i % k);
                                for (r, a) in p.iter_mut().enumerate() {
                                    *a = weight * down[base + r * k];
                                }
                            });
                        outw.par_chunks_mut(hidden).enumerate().for_each_init(
                            || vec![0.0f32; hidden],
                            |acc, (t, row)| {
                                acc.iter_mut().for_each(|a| *a = 0.0);
                                for slot in 0..k {
                                    let base = (t * k + slot) * hidden;
                                    for (a, p) in acc.iter_mut().zip(&prod[base..base + hidden]) {
                                        *a += *p;
                                    }
                                }
                                for (o, a) in row.iter_mut().zip(acc.iter()) {
                                    *o += a;
                                }
                            },
                        );
                    }
                    let glue = t.elapsed().as_secs_f64() / REPS as f64;
                    let rate = |s: f64| macs / s / 1e9;
                    println!(
                        "  t{threads}: quantize {:5.2} ms | xs_e gather {:5.2} ms | \
                         glue(act+prod+acc) {:5.2} ms",
                        q * 1e3,
                        g * 1e3,
                        glue * 1e3
                    );
                    println!(
                        "  t{threads}: windows {:6.2} ms ({:6.1} GMAC/s, {:.2} GB/s) | \
                         flat {:6.2} ms ({:6.1} GMAC/s, {:.2} GB/s) | glue share {:4.1}% | \
                         full served path {:6.2} ms (glue+groups+bookkeeping {:5.2} ms)",
                        win * 1e3,
                        rate(win),
                        (gate_bytes + down_bytes) as f64 / win / 1e9,
                        flat * 1e3,
                        rate(flat),
                        (gate_bytes + down_bytes) as f64 / flat / 1e9,
                        100.0 * glue / flat,
                        full * 1e3,
                        (full - flat) * 1e3
                    );
                });
        }
    }

    #[test]
    fn block_tags_do_not_share_entries() {
        let c = cfg(32, 4, 2, 32, 32);
        let w = moe_of(GgmlType::F32, 32, 4, 32);
        let mut cache = ExpertCache::new(1 << 20);
        let x = ramp(32, 0.1);
        forward_cached(&c, &w, &x, &mut cache, 0);
        let after0 = cache.stats();
        forward_cached(&c, &w, &x, &mut cache, 1);
        let after1 = cache.stats();
        // The same experts under another block tag miss again: keys are per-block.
        assert_eq!(after1.misses, after0.misses + c.n_experts_used as u64);
    }

    #[test]
    fn an_entry_larger_than_the_budget_falls_back_to_matvec() {
        let c = cfg(32, 4, 2, 32, 32);
        let w = moe_of(GgmlType::F32, 32, 4, 32);
        // One expert entry is 2*32*32*4 + 32*32*4 = 12288 bytes; a 100-byte
        // budget cannot hold it, so every insert is rejected.
        let mut cache = ExpertCache::new(100);
        let x = ramp(32, 0.1);
        let plain = forward(&c, &w, &x);
        let cached = forward_cached(&c, &w, &x, &mut cache, 0);
        assert_eq!(
            plain, cached,
            "the uncached fallback must give the same result"
        );
        assert_eq!(cache.stats().bytes_used, 0);
        assert_eq!(cache.stats().misses, c.n_experts_used as u64);
    }

    #[test]
    fn a_tight_budget_still_gives_the_same_result() {
        // Room for one expert only: the top-2 picks constantly evict each other,
        // and the output must not change.
        let c = cfg(32, 4, 2, 32, 32);
        let w = moe_of(GgmlType::F32, 32, 4, 32);
        let mut cache = ExpertCache::new(12288);
        let x = ramp(32, 0.1);
        let plain = forward(&c, &w, &x);
        for _ in 0..3 {
            assert_eq!(forward_cached(&c, &w, &x, &mut cache, 0), plain);
        }
        assert!(cache.stats().evictions > 0);
    }

    /// Host glue cost of one MoE block's non-dot work, at production shapes.
    ///
    /// The `moe.mix` profile slot wraps `hc_mix` (block.rs), not this file, so
    /// before optimizing "router + silu + accumulate + joins" we need to know
    /// what that work actually costs. This times the pieces `forward_cached_ex`
    /// and `add_shared` spend outside the dots: the router's allocate, softmax
    /// and top-k select, the per-layer buffer allocations, the shared-expert
    /// scaling dot (a serial f32 chain the vectorizer cannot reassociate), the
    /// routed accumulate and shared add over `hidden`, and silu times up.
    /// Run: `cargo test --release --lib bench_route_glue_cost -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_route_glue_cost() {
        use std::time::Instant;
        let hidden = 2048usize;
        let ffn_shared = 2048usize;
        let k = 8usize;
        const ITERS: usize = 2000;
        for n_experts in [128usize, 256] {
            let logits: Vec<f32> = (0..n_experts)
                .map(|i| ((i as u32 * 37 % 1000) as f32) * 0.01 - 4.0)
                .collect();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = Instant::now();
                let mut sink = 0.0f32;
                for _ in 0..ITERS {
                    // exactly route()'s body, minus gate_inp.matvec
                    let mut probs = logits.clone();
                    softmax(&mut probs);
                    let mut order: Vec<usize> = (0..n_experts).collect();
                    order.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
                    let picked = &order[..k.min(n_experts)];
                    let total: f32 = picked.iter().map(|&e| probs[e]).sum();
                    let v: Vec<(usize, f32)> =
                        picked.iter().map(|&e| (e, probs[e] / total)).collect();
                    sink += v[0].1;
                }
                let dt = t.elapsed().as_secs_f64() / ITERS as f64;
                if dt < best {
                    best = dt;
                }
                std::hint::black_box(sink);
            }
            println!(
                "route ({} experts, k={k}): {:.3} us/layer  ({:.3} ms over 40 layers)",
                n_experts,
                best * 1e6,
                best * 1e3 * 40.0
            );
        }

        // add_shared's three buffers, allocated and zeroed per layer.
        let mut best_alloc = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            for _ in 0..ITERS {
                let g = vec![0.0f32; ffn_shared];
                let u = vec![0.0f32; ffn_shared];
                let d = vec![0.0f32; hidden];
                std::hint::black_box((g, u, d));
            }
            let dt = t.elapsed().as_secs_f64() / ITERS as f64;
            best_alloc = best_alloc.min(dt);
        }
        println!(
            "add_shared allocs (2x{ffn_shared} + {hidden} f32): {:.3} us/layer  ({:.3} ms over 40 layers)",
            best_alloc * 1e6,
            best_alloc * 1e3 * 40.0
        );

        // The shared-expert gate projection to one value: a scalar serial chain.
        let shexp: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.01).sin()).collect();
        let x: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.02).cos()).collect();
        let mut best_dot = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            let mut sink = 0.0;
            for _ in 0..ITERS {
                let v: f32 = shexp.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                sink += v;
            }
            let dt = t.elapsed().as_secs_f64() / ITERS as f64;
            best_dot = best_dot.min(dt);
            std::hint::black_box(sink);
        }
        println!(
            "gate_inp_shexp dot ({hidden}): {:.3} us/layer  ({:.3} ms over 40 layers)",
            best_dot * 1e6,
            best_dot * 1e3 * 40.0
        );

        // The accumulate loops: weighted routed sum then the shared add.
        let mut acc = vec![0.0f32; hidden];
        let out_init = vec![0.0f32; hidden];
        let prod: Vec<f32> = (0..k * hidden).map(|i| (i as f32 * 0.001).sin()).collect();
        let down: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.003).cos()).collect();
        let mut best_join = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            for _ in 0..ITERS {
                let mut out = out_init.clone();
                acc.iter_mut().for_each(|a| *a = 0.0);
                for slot in 0..k {
                    let base = slot * hidden;
                    for (a, p) in acc.iter_mut().zip(&prod[base..base + hidden]) {
                        *a += p;
                    }
                }
                for (o, a) in out.iter_mut().zip(acc.iter()) {
                    *o += a;
                }
                for (o, d) in out.iter_mut().zip(down.iter()) {
                    *o += 0.5 * d;
                }
                std::hint::black_box(&out);
            }
            let dt = t.elapsed().as_secs_f64() / ITERS as f64;
            best_join = best_join.min(dt);
        }
        println!(
            "accumulate+join (k={k}, hidden={hidden}): {:.3} us/layer  ({:.3} ms over 40 layers)",
            best_join * 1e6,
            best_join * 1e3 * 40.0
        );

        // silu over the shared expert's activation width.
        let gates: Vec<f32> = (0..ffn_shared)
            .map(|i| (i as f32 * 0.01).sin() * 4.0)
            .collect();
        let ups: Vec<f32> = (0..ffn_shared).map(|i| (i as f32 * 0.013).cos()).collect();
        let mut best_silu = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            let mut sink = 0.0f32;
            for _ in 0..ITERS {
                let mut g = gates.clone();
                for (g, u) in g.iter_mut().zip(ups.iter()) {
                    *g = silu(*g) * u;
                }
                sink += g[0];
            }
            let dt = t.elapsed().as_secs_f64() / ITERS as f64;
            best_silu = best_silu.min(dt);
            std::hint::black_box(sink);
        }
        println!(
            "silu*up ({ffn_shared}): {:.3} us/layer  ({:.3} ms over 40 layers)",
            best_silu * 1e6,
            best_silu * 1e3 * 40.0
        );
    }
}
