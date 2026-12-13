//! One registry for every host-side timer.
//!
//! Four timer systems grew up separately: the block sub-phases (`block.rs`), the
//! MoE breakdown (`moe.rs`), the hyper-connection/attention glue slots (`hc.rs`)
//! and the CUDA host counters. Each had its own `OnceLock` env probe, its own
//! static storage and its own reset path, for the same question - how long did
//! host code take. This module is the shared half: a flat, compile-time slot
//! namespace, one cached env probe, and one relaxed atomic add per call site.
//!
//! The cost when the profile is off is a single relaxed load of [`on`]'s flag;
//! the `Instant::now()` pair at the call site stays behind it. When the profile
//! is on, each site costs one `fetch_add` on its own cache line slot, so
//! concurrent adds never contend for a shared counter.
//!
//! Add a timer by appending a slot const and its name to [`NAMES`]. Never
//! reorder: readers index by the const, and `hc::glue::tick_mix` walks the glue
//! range in slot order.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

// --- Glue slots: host work the device arms cannot hide (hc mix/apply, CPU
// attention stages). Reported per token by `hc::glue::tick_mix`.
pub const MIX_NORM: usize = 0;
pub const MIX_DOWN: usize = 1;
pub const MIX_UP: usize = 2;
pub const MIX_TAIL: usize = 3;
pub const APPLY_NORM: usize = 4;
pub const APPLY_INJ: usize = 5;
pub const APPLY_SCATTER: usize = 6;
pub const ATTN_PROJ: usize = 7;
pub const ATTN_NORM_ROPE: usize = 8;
/// Cache append, indexer pool and the sparse block selection.
pub const ATTN_IDX_WRITE: usize = 9;
pub const ATTN_CORE: usize = 10;
pub const ATTN_O: usize = 11;
/// Used only by the CUDA attention path's glue timer.
#[allow(dead_code)]
pub const ATTN_ROPE_TABLE: usize = 12;
/// Number of glue slots; the glue range is `0..GLUE_SLOTS`.
pub const GLUE_SLOTS: usize = 13;

// --- MoE breakdown slots: the warm path's phases, printed by main.rs.
pub const MOE_ROUTE: usize = 13;
pub const MOE_GATE_UP: usize = 14;
pub const MOE_GATE: usize = 15;
pub const MOE_UP: usize = 16;
pub const MOE_DOWN: usize = 17;
pub const MOE_SHARED: usize = 18;
pub const MOE_CACHE_GET: usize = 19;
pub const MOE_EXPERT_COPY: usize = 20;
pub const MOE_SLOTS: usize = 8;

pub const SLOTS: usize = GLUE_SLOTS + MOE_SLOTS;

/// Slot labels in id order. The glue prefix is what `tick_mix` prints, so the
/// two ranges must stay contiguous.
pub const NAMES: [&str; SLOTS] = [
    "mix_norm",
    "mix_down",
    "mix_up",
    "mix_tail",
    "apply_norm",
    "apply_inj",
    "apply_scatter",
    "attn_proj",
    "attn_norm_rope",
    "attn_idx_write",
    "attn_core",
    "attn_o",
    "attn_rope_table",
    "route",
    "gate_up",
    "gate",
    "up",
    "down",
    "shared",
    "cache_get",
    "expert_copy",
];

/// Accumulated nanoseconds per slot. Fourteen of these share a cache line, which
/// is fine: they are written by one thread at a time in practice, and the cost
/// is dominated by the clock read that produced the duration.
pub static NS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];

/// Qwen4-35B-A3B: 41 decoder layers (one mix per hyper-connection site) and
/// 10 full-attention layers. Only used to turn per-call means into ms/token.
pub const LAYERS: u64 = 41;
pub const ATTN_LAYERS: u64 = 10;

/// Hyper-connection mixes and attention blocks seen so far; `tick_mix` prints
/// running means every `LAYERS` mixes.
pub static MIX_CALLS: AtomicU64 = AtomicU64::new(0);
pub static ATTN_CALLS: AtomicU64 = AtomicU64::new(0);

static ON: OnceLock<AtomicBool> = OnceLock::new();

/// Whether the timers are live. Cached: one relaxed read per call site.
///
/// `SPILE_PROFILE` is the umbrella switch (it is what `README` and
/// `scripts/soak.py` set). `SPILE_GLUE_PROFILE` is still honoured on its own so
/// an existing glue-only run keeps printing glue lines; both are probed once,
/// here, and turned into one atomic.
#[inline]
pub fn on() -> bool {
    ON.get_or_init(|| {
        AtomicBool::new(
            std::env::var_os("SPILE_PROFILE").is_some()
                || std::env::var_os("SPILE_GLUE_PROFILE").is_some(),
        )
    })
    .load(Relaxed)
}

/// Add one measured duration to `slot`.
#[inline]
pub fn slot_add(slot: usize, d: Duration) {
    NS[slot].fetch_add(d.as_nanos() as u64, Relaxed);
}

/// Add the time elapsed since `since` to `slot`.
#[inline]
pub fn add(slot: usize, since: Instant) {
    slot_add(slot, since.elapsed());
}

/// Run `f`, charging its wall time to `slot` when profiling is on.
///
/// The untimed arm compiles to `f()` plus the flag load: no clock read, no
/// atomic add.
#[inline]
pub fn scope<R>(slot: usize, f: impl FnOnce() -> R) -> R {
    if !on() {
        return f();
    }
    let t = Instant::now();
    let r = f();
    slot_add(slot, t.elapsed());
    r
}

/// Nanoseconds recorded in `slot` so far.
#[inline]
pub fn ns(slot: usize) -> u64 {
    NS[slot].load(Relaxed)
}

/// Read-and-reset one slot, in seconds.
#[inline]
pub fn take_secs(slot: usize) -> f64 {
    NS[slot].swap(0, Relaxed) as f64 / 1e9
}
