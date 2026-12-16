//! Full attention for the 10 non-recurrent Qwen4 blocks: GQA with partial
//! rotary, q/k RMS norms, and the sparse indexer that picks which cached keys
//! to attend to.
//!
//! The authority is transformers' `Qwen4ExpTextAttention` and
//! `Qwen4ExpTextQSAIndexer` (`modeling_qwen4_exp.py`); every step below is a
//! transcription of theirs.
//!
//! - `q_proj` emits `head_dim` query values and `head_dim` gate values per head
//!   (`[query, gate]` per head, the reference's `torch.chunk(..., 2, dim=-1)`);
//!   `k_proj` and `v_proj` emit one `head_dim` chunk per KV head.
//! - `q_norm` / `k_norm` are per-head RMS norms. The reference's
//!   `Qwen4ExpTextRMSNorm` multiplies by `1 + weight` (its weights are
//!   zero-centred), so the same is done here.
//! - Rotary is partial: only the first `rope_dim` values of each head turn, in
//!   the reference's `rotate_half` layout (value `i` pairs with
//!   `i + rope_dim/2`, not with its neighbour), with
//!   `theta^(-i / (rope_dim/2))` frequencies.
//! - GQA attention: `n_heads / n_kv_heads` query heads share a KV head, the
//!   causal mask covers the `pos + 1` visible keys, the softmax runs in f32,
//!   and each head's output is gated by `sigmoid(gate)` before `o_proj`.
//! - The indexer pools every complete block of `compress_ratio` cached keys,
//!   norms and scores the pools against the query's indexer heads, and keeps
//!   the tokens of at most `indexer_top_k / compress_ratio` blocks plus the
//!   tokens of the incomplete tail block.
//!
//! `rope_sections` describes the reference's multimodal (mrope) frequency
//! layout. For text every grid position is the same, which makes the section
//! recomposition (`recomposition_frequencies`) an identity; it only changes
//! vision-grid positions, which this engine does not run.

use super::{FullAttn, Qwen4Config};
use crate::ops::softmax;
use crate::qwen4::hc::glue;
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;
use std::cell::RefCell;

/// Per-thread reused buffers for one attention step. `forward` takes the whole
/// set by value and puts it back before returning, so a token reuses the
/// previous token's allocations. Every buffer is cleared and re-sized to the
/// same values a fresh `vec![0.0; n]` would hold, so the arithmetic is
/// unchanged.
#[derive(Default)]
struct Scratch {
    q: Vec<f32>,
    both: Vec<f32>,
    gate: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    key: Vec<f32>,
    q_idx: Vec<f32>,
    out: Vec<f32>,
    scores: Vec<f32>,
}

/// `theta^(-i / (n_rot/2))` for one rotary width, rebuilt only when the width
/// or theta changes (they are per-run constants today).
struct RopeFreqs {
    key: (usize, u32),
    freqs: Vec<f32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = const { RefCell::new(Scratch {
        q: Vec::new(),
        both: Vec::new(),
        gate: Vec::new(),
        k: Vec::new(),
        v: Vec::new(),
        key: Vec::new(),
        q_idx: Vec::new(),
        out: Vec::new(),
        scores: Vec::new(),
    }) };
    static ROPE_FREQS: RefCell<RopeFreqs> = const { RefCell::new(RopeFreqs {
        key: (0, 0),
        freqs: Vec::new(),
    }) };
    /// Transposed queries of one token's group: `hd * group` values, reused by
    /// every attention call on this thread so a chunk costs no allocation per
    /// layer and per token.
    static QT: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    /// Per-thread score/row buffers of the chunk core, so a chunk token's
    /// attention call allocates nothing.
    static CORE_BUF: RefCell<(Vec<f32>, Vec<f32>)> =
        const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Per-thread buffers of the chunked prefill path: the projection outputs,
/// the gate split, the attention output and the row-major transpose scratch
/// of the int8 batch kernels, plus the chunk's quantized activations.
///
/// These are laid out exactly as the fresh `vec![0.0; n]` each call used to
/// build, so reusing them changes no value - only the page faults and zeroing
/// of a fresh allocation per layer and per chunk.
#[derive(Default)]
struct ChunkScratch {
    qboth: Vec<f32>,
    kall: Vec<f32>,
    vall: Vec<f32>,
    idxk: Vec<f32>,
    q_all: Vec<f32>,
    gate_all: Vec<f32>,
    out_all: Vec<f32>,
    /// Row-major transpose scratch shared by the chunk's matmuls.
    tmp: Vec<f32>,
    /// `Q8Act::quantize` of every chunk row of the block input, computed once
    /// and reused by the q/k/v/indexer-key projections (they dot the same
    /// rows against the same activations).
    acts: Vec<crate::quant::Q8Act>,
    /// The same, for the output projection's input (`out_all`).
    acts_o: Vec<crate::quant::Q8Act>,
}

thread_local! {
    static CHUNK: RefCell<ChunkScratch> = RefCell::new(ChunkScratch::default());
}

#[derive(Clone, Debug, PartialEq)]
enum Rows {
    Full(Vec<f32>),
    Half(Vec<f16>),
}
impl Rows {
    fn new(count: usize, half: bool) -> Self {
        if half {
            Self::Half(vec![f16::ZERO; count])
        } else {
            Self::Full(vec![0.; count])
        }
    }
    fn put(&mut self, start: usize, x: &[f32]) {
        let range = start..start + x.len();
        match self {
            Self::Full(v) => v[range].copy_from_slice(x),
            Self::Half(v) => v[range].convert_from_f32_slice(x),
        }
    }
    fn read<'a>(&'a self, start: usize, tmp: &'a mut [f32]) -> &'a [f32] {
        let range = start..start + tmp.len();
        match self {
            Self::Full(v) => &v[range],
            Self::Half(v) => {
                decode_f16(&v[range], tmp);
                tmp
            }
        }
    }
    #[cfg(test)]
    fn len(&self) -> usize {
        match self {
            Self::Full(v) => v.len(),
            Self::Half(v) => v.len(),
        }
    }
}

/// A copy of a cache's mutable positions: everything that changes when one
/// more token runs through [`forward`].
///
/// The key/value rows are fixed-capacity and append-only, so only `len` needs
/// saving: a restored cache overwrites row `len` on its next forward and never
/// reads past `len`. `idx_k` is also append-only, so its length is its content
/// boundary - the pooled keys before it are immutable - while `pending` is a
/// partial sum that gets normalized in place, so it is copied.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    len: usize,
    idx_len: usize,
    pending: Vec<f32>,
    /// Full KV/index payload, only from [`AttnCache::snapshot_full`]: lets a
    /// snapshot restore into a *fresh* cache (prefix caching), where the
    /// rewind-only path below would have no rows to rewind over.
    full: Option<(Rows, Rows, Vec<f32>)>,
}

/// Per-layer key/value history of one full-attention block.
///
/// One cache serves one layer: the model keeps one per full-attention block.
/// Complete index blocks are normalized and rotated once, not once per query.
pub struct AttnCache {
    /// `ctx` rows of `n_kv_heads * head_dim` key values (after rotary).
    k: Rows,
    /// `ctx` rows of `n_kv_heads * head_dim` value values.
    v: Rows,
    /// One pooled key per complete block and one partial sum.
    idx_k: Vec<f32>,
    pending: Vec<f32>,
    ratio: usize,
    kv_row: usize,
    idx_row: usize,
    ctx: usize,
    len: usize,
}

impl AttnCache {
    /// A cache for `ctx` positions of one full-attention layer.
    ///
    /// The indexer has a single key head (the reference requires
    /// `indexer_kv_heads == 1`), so its rows are `indexer_key_dim` wide.
    pub fn new(cfg: &Qwen4Config, ctx: usize) -> Self {
        Self::for_layer(cfg, ctx, 0, false)
    }

    pub(super) fn for_layer(cfg: &Qwen4Config, ctx: usize, layer: usize, half: bool) -> Self {
        let kv_row = cfg.n_kv_heads * cfg.head_dim;
        let idx_row = cfg.indexer_key_dim;
        let ratio = cfg.compress_ratios.get(layer).copied().unwrap_or(0) as usize;
        Self {
            k: Rows::new(ctx * kv_row, half),
            v: Rows::new(ctx * kv_row, half),
            idx_k: Vec::with_capacity(ctx.checked_div(ratio).unwrap_or(0) * idx_row),
            pending: vec![0.; idx_row],
            ratio,
            kv_row,
            idx_row,
            ctx,
            len: 0,
        }
    }

    /// Positions held so far: the next forward must run at exactly this position.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// How many more positions the cache can take before [`forward`] would run
    /// past its allocation.
    pub fn room(&self) -> usize {
        self.ctx - self.len
    }

    /// Capture the cache's positions so [`restore`](Self::restore) can rewind it.
    ///
    /// Cheap: no key or value row is copied, only the length, the pooled-key
    /// boundary and the pending partial sum.
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            len: self.len,
            idx_len: self.idx_k.len(),
            pending: self.pending.clone(),
            full: None,
        }
    }

    /// Like [`snapshot`](Self::snapshot) but also copies the K/V rows and
    /// pooled keys, so the snapshot can restore into a fresh cache that
    /// never ran those positions (serve prefix caching). Memory cost is
    /// the cache's full capacity per layer; snapshots are few and long-lived.
    pub fn snapshot_full(&self) -> Snapshot {
        Snapshot {
            len: self.len,
            idx_len: self.idx_k.len(),
            pending: self.pending.clone(),
            full: Some((self.k.clone(), self.v.clone(), self.idx_k.clone())),
        }
    }

    /// Rewind the cache to a snapshot taken earlier.
    ///
    /// Truncates the pooled keys to the snapshot's boundary and restores the
    /// pending partial sum, so a forward that runs after a restore sees exactly
    /// the state the snapshot was taken in. Restoring a snapshot from the
    /// future is a bug in the caller: pooled keys past the boundary were
    /// overwritten, not saved.
    pub fn restore(&mut self, snap: &Snapshot) {
        if let Some((k, v, idx)) = &snap.full {
            let same = |a: &Rows, b: &Rows| match (a, b) {
                (Rows::Full(x), Rows::Full(y)) => x.len() == y.len(),
                (Rows::Half(x), Rows::Half(y)) => x.len() == y.len(),
                _ => false,
            };
            assert!(
                same(k, &self.k) && same(v, &self.v),
                "full snapshot shapes do not match this cache"
            );
            self.k = k.clone();
            self.v = v.clone();
            self.idx_k.clone_from(idx);
            self.len = snap.len;
            self.pending.clone_from(&snap.pending);
            return;
        }
        assert!(
            snap.len <= self.len,
            "snapshot is ahead of the cache ({} > {})",
            snap.len,
            self.len
        );
        assert!(
            snap.idx_len <= self.idx_k.len(),
            "snapshot idx_k is ahead of the cache"
        );
        self.len = snap.len;
        self.idx_k.truncate(snap.idx_len);
        self.pending.clone_from(&snap.pending);
    }
}

/// Dot product of two equal-length vectors.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// f16 -> f32 decode of one cache row, runtime-dispatched.
///
/// The cache row is the hot load of the GQA core: two decodes per selected key
/// per KV head per token (one for the score pass, one for the value pass). On
/// x86 with F16C the eight-at-a-time hardware convert runs; everywhere else
/// `half`'s scalar [`HalfFloatSliceExt::convert_to_f32_slice`] does.
///
/// Bit-exactness: f16 -> f32 is exact for every finite f16 (f32's exponent
/// range covers f16's, and an f16 subnormal becomes a normal f32 of the same
/// value), so both paths give the same f32 for every non-NaN pattern - the
/// test below checks all 65536 of them. NaN is the only place they can differ
/// (hardware may quiet a signalling NaN), so it is worth stating that no NaN
/// can reach a decode whose result is consumed arithmetically: a NaN score
/// poisons only its own key's score, and the test skips those rows rather than
/// asserting a payload the ISA does not fix.
#[inline]
fn decode_f16(src: &[f16], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "destination and source slices have different lengths"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if x86_avx2() && std::is_x86_feature_detected!("f16c") {
            // SAFETY: the CPU has F16C and AVX2, both checked just above;
            // `src` and `dst` have equal lengths (asserted).
            unsafe { decode_f16c(src.reinterpret_cast(), dst) };
            return;
        }
    }
    src.convert_to_f32_slice(dst);
}

/// True when the running CPU has AVX2. Checked once, then cached.
#[cfg(target_arch = "x86_64")]
fn x86_avx2() -> bool {
    use std::sync::OnceLock;
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| std::is_x86_feature_detected!("avx2"))
}

/// True when the running CPU has AVX-512F. Checked once, then cached.
#[cfg(target_arch = "x86_64")]
fn x86_avx512() -> bool {
    use std::sync::OnceLock;
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| std::is_x86_feature_detected!("avx512f"))
}

/// Eight f16 values per instruction into eight f32: the hardware conversion,
/// exact for every non-NaN pattern (see [`decode_f16`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx", enable = "f16c")]
unsafe fn decode_f16c(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let (s, d) = (src.as_ptr(), dst.as_mut_ptr());
    let mut i = 0;
    while i + 8 <= n {
        let h = _mm_loadu_si128(s.add(i).cast::<__m128i>());
        _mm256_storeu_ps(d.add(i), _mm256_cvtph_ps(h));
        i += 8;
    }
    while i < n {
        // half's own scalar tail, so a row shorter than eight is identical.
        *d.add(i) = f16::from_bits(*s.add(i)).to_f32();
        i += 1;
    }
}

/// Eight lanes of independent K dots: the GQA group's eight query heads
/// against one decoded key row.
///
/// Lane `j` adds `qt[d * 8 + j] * k[d]` for `d = 0, 1, 2, ...` to an
/// accumulator that starts at zero - `dot`'s operations in `dot`'s order, one
/// `d` at a time - so every score is bit-identical to the scalar chain. `mul`
/// and `add` stay separate: an FMA would round once instead of twice and move
/// the low bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn k_row_scores_8(krow: &[f32], qt: &[f32], acc: &mut [f32; 8]) {
    use std::arch::x86_64::*;
    let mut sum = _mm256_setzero_ps();
    for d in 0..krow.len() {
        let q = _mm256_loadu_ps(qt.as_ptr().add(d * 8));
        let k = _mm256_set1_ps(*krow.get_unchecked(d));
        sum = _mm256_add_ps(sum, _mm256_mul_ps(q, k));
    }
    _mm256_storeu_ps(acc.as_mut_ptr(), sum);
}

/// Scores of `m` of a group's query heads against one decoded key row: the
/// AVX2 eight-lane kernel when the group is exactly eight wide (the real GQA
/// ratio here) and the CPU has AVX2, otherwise the scalar lane chain.
#[inline]
fn k_group_scores(
    krow: &[f32],
    qt: &[f32],
    group: usize,
    jb: usize,
    m: usize,
    acc: &mut [f32; Gqa::LANES],
) {
    #[cfg(target_arch = "x86_64")]
    if m == Gqa::LANES && group == Gqa::LANES && x86_avx2() {
        // SAFETY: the CPU has AVX2 (checked). With `group == LANES` the eight
        // lanes of dimension `d` are contiguous from `qt[d * 8 + jb]`, `qt` is
        // `hd * group` long, and `krow` is `hd` long.
        unsafe { k_row_scores_8(krow, &qt[jb..], acc) };
        return;
    }
    for (d, &k) in krow.iter().enumerate() {
        let lane = &qt[d * group + jb..d * group + jb + m];
        for (a, &qv) in acc[..m].iter_mut().zip(lane) {
            *a += qv * k;
        }
    }
}

/// One value row folded into one head's output, eight lanes wide.
///
/// These lanes are *output elements*, not separate sums: element `d` still
/// takes its `p * v[d]` additions one key at a time, in key order, so widening
/// the lane count cannot reorder any element's chain.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn v_fold_8(out: &mut [f32], p: f32, vrow: &[f32]) {
    use std::arch::x86_64::*;
    let n = out.len().min(vrow.len());
    let pv = _mm256_set1_ps(p);
    let (o, v) = (out.as_mut_ptr(), vrow.as_ptr());
    let mut d = 0;
    while d + 8 <= n {
        let acc = _mm256_loadu_ps(o.add(d));
        let r = _mm256_add_ps(acc, _mm256_mul_ps(pv, _mm256_loadu_ps(v.add(d))));
        _mm256_storeu_ps(o.add(d), r);
        d += 8;
    }
    while d < n {
        *o.add(d) += p * *v.add(d);
        d += 1;
    }
}

/// [`v_fold_8`] sixteen lanes wide (AVX-512F). Same per-element arithmetic.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn v_fold_16(out: &mut [f32], p: f32, vrow: &[f32]) {
    use std::arch::x86_64::*;
    let n = out.len().min(vrow.len());
    let pv = _mm512_set1_ps(p);
    let (o, v) = (out.as_mut_ptr(), vrow.as_ptr());
    let mut d = 0;
    while d + 16 <= n {
        let acc = _mm512_loadu_ps(o.add(d));
        let r = _mm512_add_ps(acc, _mm512_mul_ps(pv, _mm512_loadu_ps(v.add(d))));
        _mm512_storeu_ps(o.add(d), r);
        d += 16;
    }
    while d + 8 <= n {
        let acc = _mm256_loadu_ps(o.add(d));
        let r = _mm256_add_ps(
            acc,
            _mm256_mul_ps(_mm256_set1_ps(p), _mm256_loadu_ps(v.add(d))),
        );
        _mm256_storeu_ps(o.add(d), r);
        d += 8;
    }
    while d < n {
        *o.add(d) += p * *v.add(d);
        d += 1;
    }
}

/// `out[d] += p * vrow[d]` for every `d`, widest lane count the CPU has.
#[inline]
fn v_fold(out: &mut [f32], p: f32, vrow: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if x86_avx512() {
            // SAFETY: the CPU has AVX-512F (checked) and AVX2 (implied).
            unsafe { v_fold_16(out, p, vrow) };
            return;
        }
        if x86_avx2() {
            // SAFETY: the CPU has AVX2 (checked).
            unsafe { v_fold_8(out, p, vrow) };
            return;
        }
    }
    for (o, v) in out.iter_mut().zip(vrow) {
        *o += p * v;
    }
}

/// The GQA sharing pattern of one layer: `group = n_heads / n_kv_heads` query
/// heads read the same `hd`-wide slice of a KV row, `kv_row = n_kv_heads * hd`
/// apart.
#[derive(Clone, Copy)]
struct Gqa {
    kv_row: usize,
    hd: usize,
    group: usize,
    scale: f32,
}

/// Scratch for [`Gqa::core`]: `group * keys` scores laid out head-major, one
/// decoded cache row (`hd` wide) that every K and every V read converts into,
/// and the transposed queries (`hd * group`, lane-major) the K pass sums over.
struct GqaBufs<'a> {
    scores: &'a mut [f32],
    row: &'a mut [f32],
    /// `hd * group` values: `qt[d * group + j]` is query head `j`'s value at
    /// dimension `d`, i.e. the group's queries transposed so the `group` lanes
    /// of one dimension are contiguous.
    qt: &'a mut [f32],
}

impl Gqa {
    /// How many independent score chains the K pass runs at once. Each lane is
    /// one query head of the group, so the width is a width of *unrelated* sums:
    /// it costs nothing in accuracy and everything in throughput.
    const LANES: usize = 8;

    /// Scores, softmax and value aggregation for one token, kv-head-outer:
    /// each selected K and V cache row is decoded **once per KV head** and the
    /// decoded slice is then reused by the `group` query heads that share it.
    ///
    /// A per-query-head loop would decode every cache row `group` times (the
    /// f16 cache is the whole reason a decode exists), so the outer loop here
    /// is the KV head and the group's heads run inside it. What does *not*
    /// move is per head the arithmetic: each score is still `dot(qh, krow)` on
    /// the same decoded bytes, each softmax still runs over that head's score
    /// sequence in key order, and each output element still sees its `p * v`
    /// additions in key order (the V pass walks keys outermost and touches one
    /// output element per key per head, exactly like the per-head loop did).
    /// Only the *interleaving* between heads changes, and heads share no
    /// arithmetic - disjoint outputs, disjoint score rows - so the result is
    /// bit-identical to the per-head loop.
    ///
    /// `scores` must be `group * keys.len()` long, `row` `hd` long, and `out`
    /// (`n_heads * hd` long) zeroed. `gates` is empty when the projection has
    /// no gate rows.
    fn core(
        &self,
        cache: &AttnCache,
        q: &[f32],
        keys: &[usize],
        gates: &[f32],
        out: &mut [f32],
        bufs: &mut GqaBufs<'_>,
    ) {
        let (hd, group, kv_row, scale) = (self.hd, self.group, self.kv_row, self.scale);
        let n = keys.len();
        if n == 0 {
            // No visible keys: every output stays zero and the gate is a no-op
            // on zero, so there is nothing to do.
            return;
        }
        let GqaBufs { scores, row, qt } = bufs;
        for g in 0..kv_row / hd {
            let kbase = g * hd;
            let h0 = g * group;
            let qg = &q[h0 * hd..(h0 + group) * hd];
            // Transpose the group's queries once per token: dimension `d`'s
            // `group` values become contiguous, so the K pass below runs one
            // `group`-lane accumulator through `d`.
            let qt = &mut qt[..hd * group];
            for (j, qh) in qg.chunks_exact(hd).enumerate() {
                for (d, &v) in qh.iter().enumerate() {
                    qt[d * group + j] = v;
                }
            }
            // K: decode each selected row once, then the group's dots on it.
            //
            // The `group` dots that one K row feeds are independent sums, so
            // they run as `group` accumulator lanes in lockstep over `d`. Lane
            // `j` still adds `q[j][d] * k[d]` for `d = 0, 1, 2, ...` to an
            // accumulator that starts at `0.0` and is scaled at the end -
            // exactly the operations `dot` performs, in exactly `dot`'s order -
            // so every score is bit-identical to the per-head chain. Only the
            // instruction shape changes: one `LANES`-wide multiply-add replaces
            // `LANES` dependent scalar chains. The real GQA ratio here is 8, so
            // the usual case is a single block and one decode per K row.
            let mut jb = 0;
            while jb < group {
                let m = (group - jb).min(Self::LANES);
                for (i, &t) in keys.iter().enumerate() {
                    let krow = cache.k.read(t * kv_row + kbase, &mut row[..hd]);
                    let mut acc = [0.0f32; Self::LANES];
                    k_group_scores(krow, qt, group, jb, m, &mut acc);
                    for (j, &a) in acc[..m].iter().enumerate() {
                        scores[(jb + j) * n + i] = a * scale;
                    }
                }
                jb += m;
            }
            for head_scores in scores.chunks_exact_mut(n) {
                softmax(head_scores);
            }
            // V: decode each selected row once and fold it into the group's
            // outputs, key by key, so each output element's additions land in
            // the same order as before.
            let og = &mut out[h0 * hd..(h0 + group) * hd];
            for (i, &t) in keys.iter().enumerate() {
                let vrow = cache.v.read(t * kv_row + kbase, &mut row[..hd]);
                for (j, oh) in og.chunks_exact_mut(hd).enumerate() {
                    v_fold(oh, scores[j * n + i], vrow);
                }
            }
            if !gates.is_empty() {
                let gg = &gates[h0 * hd..(h0 + group) * hd];
                for (oh, gh) in og.chunks_exact_mut(hd).zip(gg.chunks_exact(hd)) {
                    for (o, gv) in oh.iter_mut().zip(gh) {
                        *o *= sigmoid(*gv);
                    }
                }
            }
        }
    }
}

/// `1 / (1 + e^-x)`, the gate applied to each head's output.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The reference's `Qwen4ExpTextRMSNorm`, in place: `x / rms(x) * (1 + w)`.
fn rmsnorm_centered(x: &mut [f32], w: &[f32], eps: f32) {
    assert_eq!(x.len(), w.len(), "norm weight has the wrong length");
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    for (v, wi) in x.iter_mut().zip(w) {
        *v = *v * inv_rms * (1.0 + wi);
    }
}

/// `cos`/`sin` of one position for a partial rotary of `n_rot` values:
/// `cos[i] = cos(pos * theta^(-i / (n_rot/2)))`, laid out so that value `i`
/// pairs with `i + n_rot/2` (the reference's `rotate_half`).
fn rope_tables(n_rot: usize, theta: f32, pos: usize) -> (Vec<f32>, Vec<f32>) {
    let half = n_rot / 2;
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    ROPE_FREQS.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.key != (n_rot, theta.to_bits()) {
            cache.freqs.clear();
            cache.freqs.reserve(half);
            for i in 0..half {
                // Same expression as before; caching only hoists it out of the
                // per-token call, so every stored value is bit-identical.
                cache.freqs.push(theta.powf(-(i as f32) / half as f32));
            }
            cache.key = (n_rot, theta.to_bits());
        }
        for &freq in &cache.freqs {
            let angle = pos as f32 * freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    });
    (cos, sin)
}

/// Rotate `n_rot` values of every head in place; the rest of each head passes
/// through untouched. `x` is `n_heads * head_dim` values.
fn apply_rope(x: &mut [f32], n_heads: usize, head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = cos.len().min(head_dim / 2);
    if half == 0 {
        return;
    }
    for head in x.chunks_exact_mut(head_dim).take(n_heads) {
        let (lo, hi) = head.split_at_mut(half);
        for ((c, s), (x0, x1)) in cos.iter().zip(sin).zip(lo.iter_mut().zip(hi)) {
            let (a, b) = (*x0, *x1);
            *x0 = a * c - b * s;
            *x1 = b * c + a * s;
        }
    }
}

/// One chunk row's per-token attention prep: split `[query, gate]` per head out
/// of the q projection row, run the query/key RMS norms and the partial rotary
/// at `pos` - exactly [`forward`]'s statements, on this row alone.
#[allow(clippy::too_many_arguments)]
fn prep_queries_kv(
    cfg: &Qwen4Config,
    w: &FullAttn,
    has_gate: bool,
    pos: usize,
    src: &[f32],
    q: &mut [f32],
    gate: &mut [f32],
    k: &mut [f32],
) {
    let hd = cfg.head_dim;
    if has_gate {
        for ((qs, gs), s) in q
            .chunks_exact_mut(hd)
            .zip(gate.chunks_exact_mut(hd))
            .zip(src.chunks_exact(2 * hd))
        {
            qs.copy_from_slice(&s[..hd]);
            gs.copy_from_slice(&s[hd..]);
        }
    } else {
        q.copy_from_slice(src);
    }
    let (cos, sin) = rope_tables(cfg.rope_dim, cfg.theta, pos);
    for head in q.chunks_exact_mut(hd) {
        rmsnorm_centered(head, &w.q_norm, cfg.eps);
    }
    apply_rope(q, cfg.n_heads, hd, &cos, &sin);
    for head in k.chunks_exact_mut(hd) {
        rmsnorm_centered(head, &w.k_norm, cfg.eps);
    }
    apply_rope(k, cfg.n_kv_heads, hd, &cos, &sin);
}

/// The reference's `Qwen4ExpTextQSAIndexer._select_tokens` for one query: the
/// cached positions the sparse attention may see, ascending.
///
/// The reference runs this on every full-attention layer - there is no length
/// threshold; while fewer blocks exist than the budget allows it simply keeps
/// everything.
fn select_tokens(cfg: &Qwen4Config, cache: &AttnCache, q_idx: &[f32]) -> Vec<usize> {
    let visible = cache.len;
    let ratio = cache.ratio;
    if ratio == 0 || visible / ratio <= cfg.indexer_top_k / ratio {
        return (0..visible).collect();
    }
    let n_blocks = visible / ratio;
    let block_budget = cfg.indexer_top_k / ratio;
    let idx_hd = cfg.indexer_key_dim;
    let mut selected = Vec::new();
    if n_blocks > 0 && block_budget > 0 {
        let mut scores = vec![0.0f32; n_blocks];
        for (pooled, score) in cache.idx_k.chunks_exact(idx_hd).zip(&mut scores) {
            let mut s = 0.0;
            for qh in q_idx.chunks_exact(idx_hd) {
                s += dot(qh, pooled).max(0.0);
            }
            *score = s / (idx_hd as f32).sqrt();
        }
        // Highest score first, lowest block index on a tie (torch.topk).
        let mut order: Vec<usize> = (0..n_blocks).collect();
        let (kept, _, _) = order.select_nth_unstable_by(block_budget, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
        });
        kept.sort_unstable();
        for &b in kept.iter() {
            selected.extend(b * ratio..(b + 1) * ratio);
        }
    }
    // The tokens of the incomplete tail block are always kept, so even a
    // zero budget selects something whenever the cache is non-empty.
    selected.extend(n_blocks * ratio..visible);
    selected
}

/// One token through a full-attention block: `x` is the block input (already
/// normed), `pos` the token's position, and `cache` that layer's history.
///
/// Returns the block output, `hidden` values wide, to be added to the residual
/// stream by the caller.
pub fn forward(
    cfg: &Qwen4Config,
    w: &FullAttn,
    x: &[f32],
    pos: usize,
    cache: &mut AttnCache,
) -> Vec<f32> {
    assert_eq!(
        pos, cache.len,
        "the cache must hold exactly the previous positions"
    );
    assert!(pos < cache.ctx, "position past the cache");
    assert!(
        cfg.n_kv_heads > 0 && cfg.n_heads.is_multiple_of(cfg.n_kv_heads),
        "query heads must split evenly over KV heads"
    );
    let hd = cfg.head_dim;
    let q_row = cfg.n_heads * hd;
    let kv_row = cache.kv_row;
    let idx_hd = cfg.indexer_key_dim;
    let prof = glue::on();
    if prof {
        glue::ATTN_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let mut stage = prof.then(std::time::Instant::now);
    let Scratch {
        mut q,
        mut both,
        gate: mut gate_buf,
        mut k,
        mut v,
        mut key,
        mut q_idx,
        mut out,
        mut scores,
    } = SCRATCH.with(|c| std::mem::take(&mut *c.borrow_mut()));

    // q_proj: per head the reference emits [query, gate]. A tensor without the
    // gate rows is read as query only (no gate), which the reference never has.
    q.clear();
    q.resize(q_row, 0.0);
    let has_gate = w.q.rows() == 2 * q_row;
    if has_gate {
        both.clear();
        both.resize(2 * q_row, 0.0);
        w.q.matvec(x, &mut both);
        gate_buf.clear();
        gate_buf.resize(q_row, 0.0);
        for ((qs, gs), src) in q
            .chunks_exact_mut(hd)
            .zip(gate_buf.chunks_exact_mut(hd))
            .zip(both.chunks_exact(2 * hd))
        {
            qs.copy_from_slice(&src[..hd]);
            gs.copy_from_slice(&src[hd..]);
        }
    } else {
        w.q.matvec(x, &mut q);
    }
    k.clear();
    k.resize(kv_row, 0.0);
    v.clear();
    v.resize(kv_row, 0.0);
    w.k.matvec(x, &mut k);
    w.v.matvec(x, &mut v);
    if let Some(t) = stage.take() {
        glue::add(glue::ATTN_PROJ, t);
    }
    stage = prof.then(std::time::Instant::now);

    // Per-head RMS norms, then partial rotary - the reference's order.
    for head in q.chunks_exact_mut(hd) {
        rmsnorm_centered(head, &w.q_norm, cfg.eps);
    }
    for head in k.chunks_exact_mut(hd) {
        rmsnorm_centered(head, &w.k_norm, cfg.eps);
    }
    let (cos, sin) = rope_tables(cfg.rope_dim, cfg.theta, pos);
    apply_rope(&mut q, cfg.n_heads, hd, &cos, &sin);
    apply_rope(&mut k, cfg.n_kv_heads, hd, &cos, &sin);
    if let Some(t) = stage.take() {
        glue::add(glue::ATTN_NORM_ROPE, t);
    }
    stage = prof.then(std::time::Instant::now);

    // Append to the cache. From here on `cache.len` is `pos + 1`, and the causal
    // mask is simply the visible range `0..cache.len`.
    cache.k.put(pos * kv_row, &k);
    cache.v.put(pos * kv_row, &v);

    cache.len += 1;
    q_idx.clear();
    let ratio = cache.ratio;
    if ratio != 0 {
        key.clear();
        key.resize(cache.idx_row, 0.);
        w.idx_k.matvec(x, &mut key);
        for (sum, val) in cache.pending.iter_mut().zip(&key) {
            *sum += val;
        }
        if cache.len.is_multiple_of(ratio) {
            for val in &mut cache.pending {
                *val /= ratio as f32;
            }
            rmsnorm_centered(&mut cache.pending, &w.idx_k_norm, cfg.eps);
            let (c, s) = rope_tables(cfg.rope_dim, cfg.theta, cache.len - ratio);
            apply_rope(&mut cache.pending, 1, idx_hd, &c, &s);
            cache.idx_k.extend_from_slice(&cache.pending);
            cache.pending.fill(0.);
        }
        if cache.len / ratio > cfg.indexer_top_k / ratio {
            q_idx.resize(cfg.indexer_heads * idx_hd, 0.);
            w.idx_q.matvec(x, &mut q_idx);
            for head in q_idx.chunks_exact_mut(idx_hd) {
                rmsnorm_centered(head, &w.idx_q_norm, cfg.eps);
            }
            apply_rope(&mut q_idx, cfg.indexer_heads, idx_hd, &cos, &sin);
        }
    }
    let selected = select_tokens(cfg, cache, &q_idx);
    if let Some(t) = stage.take() {
        glue::add(glue::ATTN_IDX_WRITE, t);
    }
    stage = prof.then(std::time::Instant::now);

    // GQA attention over the selected keys (all of them at or before `pos`, so
    // the causal mask is already enforced by the selection range), f32 softmax,
    // value aggregation, then the gate.
    let gqa = Gqa {
        kv_row,
        hd,
        group: cfg.n_heads / cfg.n_kv_heads,
        scale: 1.0 / (hd as f32).sqrt(),
    };
    out.clear();
    out.resize(q_row, 0.0);
    scores.clear();
    scores.resize(gqa.group * selected.len(), 0.0);
    let gates = if has_gate { &gate_buf[..] } else { &[][..] };
    let mut qt = QT.with(|c| std::mem::take(&mut *c.borrow_mut()));
    qt.clear();
    qt.resize(gqa.group * hd, 0.0);
    gqa.core(
        cache,
        &q,
        &selected,
        gates,
        &mut out,
        &mut GqaBufs {
            scores: &mut scores,
            row: &mut k[..hd],
            qt: &mut qt,
        },
    );
    QT.with(|c| *c.borrow_mut() = qt);

    let mut y = vec![0.0f32; cfg.hidden];
    if let Some(t) = stage.take() {
        glue::add(glue::ATTN_CORE, t);
    }
    stage = prof.then(std::time::Instant::now);
    w.o.matvec(&out, &mut y);
    if let Some(t) = stage.take() {
        glue::add(glue::ATTN_O, t);
    }
    SCRATCH.with(|c| {
        *c.borrow_mut() = Scratch {
            q,
            both,
            gate: gate_buf,
            k,
            v,
            key,
            q_idx,
            out,
            scores,
        };
    });
    y
}

/// A whole chunk of tokens through one full-attention block: the batched twin
/// of [`forward`].
///
/// Chunked prefill used to call [`forward`] once per chunk row, so every
/// projection `matvec` re-read its weight matrix once per token - for the ten
/// full-attention layers that is ~200 MB of weight traffic per token, which is
/// what held prefill at ~10 tok/s. Here q/k/v/o and the indexer key are
/// projected once for the whole chunk with [`Qt::matmul_rows`], so each weight
/// row is decoded once per chunk instead of once per token. Everything that
/// depends on a token's own position or on the growing cache - the per-head
/// norms, the rotary, the cache append, the indexer, the GQA core, the gate -
/// still runs per token, in [`forward`]'s order.
///
/// `matmul_rows` is bit-identical to a loop of `matvec_rows` (see its doc and
/// `tensor::tests::dequant_once_matmul_matches_a_loop_of_matvecs`), and the
/// per-token steps below are the same statements on the same values in the
/// same order, so the block output and the cache state match the per-token
/// path bit for bit.
///
/// [`Qt::matmul_rows`]: crate::tensor::Qt::matmul_rows
pub fn forward_chunk(
    cfg: &Qwen4Config,
    w: &FullAttn,
    xs: &[f32],
    tokens: usize,
    base: usize,
    cache: &mut AttnCache,
) -> Vec<f32> {
    assert!(tokens > 0, "a chunk needs at least one token");
    assert_eq!(
        xs.len(),
        tokens * cfg.hidden,
        "chunk rows have the wrong width"
    );
    assert_eq!(
        base, cache.len,
        "the cache must hold exactly the previous positions"
    );
    assert!(base + tokens <= cache.ctx, "chunk past the cache");
    assert!(
        cfg.n_kv_heads > 0 && cfg.n_heads.is_multiple_of(cfg.n_kv_heads),
        "query heads must split evenly over KV heads"
    );
    let hd = cfg.head_dim;
    let q_row = cfg.n_heads * hd;
    let kv_row = cache.kv_row;
    let idx_hd = cfg.indexer_key_dim;
    let hidden = cfg.hidden;
    let ratio = cache.ratio;
    let prof = glue::on();
    if prof {
        glue::ATTN_CALLS.fetch_add(tokens as u64, std::sync::atomic::Ordering::Relaxed);
    }
    // Every stage below spans the whole chunk while the profile reports
    // `ms/token`, so a stage is charged its mean per token - the same unit the
    // per-token call site records.
    let per_token = |t: std::time::Instant| t.elapsed().div_f64(tokens as f64);
    let mut stage = prof.then(std::time::Instant::now);

    // 1. Projections: one pass per matrix over every chunk row. q emits
    //    [query, gate] per head when the tensor carries the gate rows.
    //
    //    The four block-input projections dot the same chunk rows against the
    //    same activations, so the chunk's int8 activation quantization is
    //    hoisted out of them (one `Q8Act::quantize` per row instead of one per
    //    projection), and the row-major transpose scratch plus every output
    //    buffer are reused from the thread's chunk pool. The kernels and the
    //    values they see are unchanged, so every output stays bit-identical.
    let has_gate = w.q.rows() == 2 * q_row;
    let ChunkScratch {
        mut qboth,
        mut kall,
        mut vall,
        mut idxk,
        mut q_all,
        mut gate_all,
        mut out_all,
        mut tmp,
        mut acts,
        mut acts_o,
    } = CHUNK.with(|c| std::mem::take(&mut *c.borrow_mut()));
    qboth.clear();
    qboth.resize(tokens * w.q.rows(), 0.0);
    kall.clear();
    kall.resize(tokens * kv_row, 0.0);
    vall.clear();
    vall.resize(tokens * kv_row, 0.0);
    idxk.clear();
    idxk.resize(tokens * idx_hd, 0.0);
    acts.clear();
    if w.q.wants_quant_act()
        || w.k.wants_quant_act()
        || w.v.wants_quant_act()
        || (ratio != 0 && w.idx_k.wants_quant_act())
    {
        acts.extend(xs.chunks_exact(hidden).map(crate::quant::Q8Act::quantize));
    }
    w.q.matmul_rows_scratch_acts(0, w.q.rows(), xs, tokens, &mut qboth, &mut tmp, &acts);
    w.k.matmul_rows_scratch_acts(0, kv_row, xs, tokens, &mut kall, &mut tmp, &acts);
    w.v.matmul_rows_scratch_acts(0, kv_row, xs, tokens, &mut vall, &mut tmp, &acts);
    // The indexer pools a key row for every token it sees, so its projection
    // is batched too; the pending sum below still advances token by token.
    if ratio != 0 {
        w.idx_k
            .matmul_rows_scratch_acts(0, idx_hd, xs, tokens, &mut idxk, &mut tmp, &acts);
    }
    if let Some(t) = stage.take() {
        crate::profile::slot_add(glue::ATTN_PROJ, per_token(t));
    }
    stage = prof.then(std::time::Instant::now);

    // 2. Split the gate off the query and run the per-head norms and the
    //    partial rotary - per token, because the rotary angle is the token's
    //    position. Chunk rows are independent here (each writes its own
    //    query/gate/key row from its own projection rows), so the rows run on
    //    different threads; a row's arithmetic is untouched.
    q_all.clear();
    q_all.resize(tokens * q_row, 0.0);
    if has_gate {
        gate_all.clear();
        gate_all.resize(tokens * q_row, 0.0);
        q_all
            .par_chunks_mut(q_row)
            .zip(gate_all.par_chunks_mut(q_row))
            .zip(kall.par_chunks_mut(kv_row))
            .enumerate()
            .for_each(|(t, ((q, g), k))| {
                prep_queries_kv(
                    cfg,
                    w,
                    true,
                    base + t,
                    &qboth[t * 2 * q_row..(t + 1) * 2 * q_row],
                    q,
                    g,
                    k,
                );
            });
    } else {
        q_all
            .par_chunks_mut(q_row)
            .zip(kall.par_chunks_mut(kv_row))
            .enumerate()
            .for_each(|(t, (q, k))| {
                prep_queries_kv(
                    cfg,
                    w,
                    false,
                    base + t,
                    &qboth[t * q_row..(t + 1) * q_row],
                    q,
                    &mut [],
                    k,
                );
            });
    }
    if let Some(t) = stage.take() {
        crate::profile::slot_add(glue::ATTN_NORM_ROPE, per_token(t));
    }
    stage = prof.then(std::time::Instant::now);

    // 3. Append the chunk's keys/values in position order and run the indexer,
    //    then pick the visible keys of each token. The cache only moves
    //    forward, so doing this for the whole chunk up front leaves exactly the
    //    state the per-token loop would have written before each token's core.
    let Scratch {
        k: krow,
        v: vrow,
        mut q_idx,
        scores: score_buf,
        ..
    } = SCRATCH.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let mut selected: Vec<Vec<usize>> = Vec::with_capacity(tokens);
    // The chunk's rows land at consecutive cache positions, so the key and
    // value rows are stored in one pass; the per-element f32 -> f16 conversion
    // and the slots written are the same row-by-row stores produced.
    cache.k.put(base * kv_row, &kall);
    cache.v.put(base * kv_row, &vall);
    for t in 0..tokens {
        let pos = base + t;
        cache.len += 1;
        q_idx.clear();
        if ratio != 0 {
            let key = &idxk[t * idx_hd..(t + 1) * idx_hd];
            for (sum, val) in cache.pending.iter_mut().zip(key) {
                *sum += val;
            }
            if cache.len.is_multiple_of(ratio) {
                for val in &mut cache.pending {
                    *val /= ratio as f32;
                }
                rmsnorm_centered(&mut cache.pending, &w.idx_k_norm, cfg.eps);
                let (c, s) = rope_tables(cfg.rope_dim, cfg.theta, cache.len - ratio);
                apply_rope(&mut cache.pending, 1, idx_hd, &c, &s);
                cache.idx_k.extend_from_slice(&cache.pending);
                cache.pending.fill(0.);
            }
            if cache.len / ratio > cfg.indexer_top_k / ratio {
                q_idx.resize(cfg.indexer_heads * idx_hd, 0.);
                w.idx_q
                    .matvec(&xs[t * hidden..(t + 1) * hidden], &mut q_idx);
                for head in q_idx.chunks_exact_mut(idx_hd) {
                    rmsnorm_centered(head, &w.idx_q_norm, cfg.eps);
                }
                let (c, s) = rope_tables(cfg.rope_dim, cfg.theta, pos);
                apply_rope(&mut q_idx, cfg.indexer_heads, idx_hd, &c, &s);
            }
        }
        selected.push(select_tokens(cfg, cache, &q_idx));
    }
    if let Some(t) = stage.take() {
        crate::profile::slot_add(glue::ATTN_IDX_WRITE, per_token(t));
    }
    stage = prof.then(std::time::Instant::now);

    // 4. GQA attention over each token's selected keys, then the gate. The
    //    selection only holds keys at or before the token's position.
    let gqa = Gqa {
        kv_row,
        hd,
        group: cfg.n_heads / cfg.n_kv_heads,
        scale: 1.0 / (hd as f32).sqrt(),
    };
    // Each token of the chunk is an independent job: it owns its output row and
    // reads only cache rows at or before its own position. Inside a token the
    // core is `forward`'s own [`Gqa::core`] (kv-head-outer, one decode per KV
    // head instead of one per query head), so the arithmetic is unchanged bit
    // for bit - the only difference is that different rows now run on different
    // threads.
    let cache_ro: &AttnCache = &*cache;
    out_all.clear();
    out_all.resize(tokens * q_row, 0.0);
    out_all
        .par_chunks_mut(q_row)
        .zip(selected.par_iter())
        .enumerate()
        .for_each(|(t, (out, sel))| {
            let q = &q_all[t * q_row..(t + 1) * q_row];
            let gates = if has_gate {
                &gate_all[t * q_row..(t + 1) * q_row]
            } else {
                &[][..]
            };
            // Per-job scratch: the group's score rows, one decoded cache row and
            // the transposed group queries (taken from the thread's own buffer,
            // so a chunk allocates nothing per token).
            let (mut scores, mut row) = CORE_BUF.with(|c| std::mem::take(&mut *c.borrow_mut()));
            scores.clear();
            scores.resize(gqa.group * sel.len(), 0.0);
            row.clear();
            row.resize(hd, 0.0);
            let mut qt = QT.with(|c| std::mem::take(&mut *c.borrow_mut()));
            qt.clear();
            qt.resize(gqa.group * hd, 0.0);
            gqa.core(
                cache_ro,
                q,
                sel,
                gates,
                out,
                &mut GqaBufs {
                    scores: &mut scores,
                    row: &mut row,
                    qt: &mut qt,
                },
            );
            QT.with(|c| *c.borrow_mut() = qt);
            CORE_BUF.with(|c| *c.borrow_mut() = (scores, row));
        });
    SCRATCH.with(|c| {
        let mut s = c.borrow_mut();
        s.k = krow;
        s.v = vrow;
        s.q_idx = q_idx;
        s.scores = score_buf;
    });
    if let Some(t) = stage.take() {
        crate::profile::slot_add(glue::ATTN_CORE, per_token(t));
    }
    stage = prof.then(std::time::Instant::now);

    // 5. The output projection, again one pass over the whole chunk.
    acts_o.clear();
    if w.o.wants_quant_act() {
        acts_o.extend(
            out_all
                .chunks_exact(q_row)
                .map(crate::quant::Q8Act::quantize),
        );
    }
    let mut y = vec![0.0f32; tokens * hidden];
    w.o.matmul_rows_scratch_acts(0, w.o.rows(), &out_all, tokens, &mut y, &mut tmp, &acts_o);
    CHUNK.with(|c| {
        *c.borrow_mut() = ChunkScratch {
            qboth,
            kall,
            vall,
            idxk,
            q_all,
            gate_all,
            out_all,
            tmp,
            acts,
            acts_o,
        };
    });
    if let Some(t) = stage.take() {
        crate::profile::slot_add(glue::ATTN_O, per_token(t));
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use crate::tensor::Qt;

    /// hidden 4, one query head, one KV head, head width 2, one indexer head.
    fn cfg() -> Qwen4Config {
        Qwen4Config {
            n_layers: 1,
            hidden: 4,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 2,
            value_dim: 2,
            rope_dim: 2,
            rope_sections: vec![1, 1, 0, 0],
            theta: 10_000.0,
            eps: 1e-6,
            n_experts: 0,
            n_experts_used: 0,
            ffn_expert: 0,
            ffn_shared: 0,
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
            indexer_heads: 1,
            indexer_key_dim: 2,
            indexer_top_k: 8,
            compress_ratios: vec![1],
            ple_layers: vec![],
            ple_ngram: 0,
            ple_heads_per_ngram: 0,
            ple_conv: 0,
            ple_eos: 0,
            ple_embd: 0,
            ctx: 8,
            vocab: 2,
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            ple_layer_multipliers: Vec::new(),
        }
    }

    fn qt(rows: usize, cols: usize, vals: &[f32]) -> Qt {
        let bytes = vals.iter().flat_map(|f| f.to_le_bytes()).collect();
        Qt::from_parts(GgmlType::F32, rows, cols, bytes).unwrap()
    }

    // q_proj is [query, gate] per head: rows 0..2 are the query, 2..4 the gate.
    // k0 = [2, 0], k1 = [0, 3]; v0 = [0, 3], v1 = [0, 1] for e0 and e1.
    fn weights() -> FullAttn {
        FullAttn {
            q: qt(
                4,
                4,
                &[
                    1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
                ],
            ),
            k: qt(2, 4, &[2., 0., 0., 0., 0., 3., 1., 0.]),
            v: qt(2, 4, &[0., 0., 1., 0., 3., 1., 0., 1.]),
            o: qt(4, 2, &[1., 0., 0., 1., 0., 0., 0., 0.]),
            q_norm: vec![0.0; 2],
            k_norm: vec![0.0; 2],
            idx_q: qt(2, 4, &[1., 0., 0., 0., 0., 1., 0., 0.]),
            idx_k: qt(2, 4, &[1., 0., 0., 0., 0., 1., 0., 0.]),
            idx_q_norm: vec![0.0; 2],
            idx_k_norm: vec![0.0; 2],
        }
    }

    fn close(got: f32, want: f32) {
        assert!((got - want).abs() < 1e-5, "{got} != {want}");
    }

    #[test]
    fn single_position_matches_a_hand_computed_softmax() {
        let cfg = cfg();
        let w = weights();
        let mut cache = AttnCache::new(&cfg, 4);
        let y = forward(&cfg, &w, &[1.0, 0.0, 0.0, 0.0], 0, &mut cache);
        // q = [1, 0] / rms -> [1/sqrt(0.5+eps), 0]; k = [2, 0] / rms -> [2/sqrt(2+eps), 0].
        // One visible key, so the softmax is [1] and the head output is v = [0, 3],
        // gated by sigmoid(0) = 0.5; o_proj keeps the first two values.
        let q0 = 1.0 / (0.5 + cfg.eps).sqrt();
        let k0 = 2.0 / (2.0 + cfg.eps).sqrt();
        let score = q0 * k0 / (cfg.head_dim as f32).sqrt();
        assert!(score.is_finite());
        close(y[0], 0.0);
        close(y[1], 3.0 * 0.5);
        close(y[2], 0.0);
        close(y[3], 0.0);
        assert_eq!(y.len(), cfg.hidden);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn two_keys_weight_by_the_softmax_of_their_scores() {
        let mut cfg = cfg();
        cfg.rope_dim = 0; // keep the hand computation free of rotation
        let w = weights();
        let mut cache = AttnCache::new(&cfg, 4);
        forward(&cfg, &w, &[1.0, 0.0, 0.0, 0.0], 0, &mut cache);
        let y = forward(&cfg, &w, &[0.0, 1.0, 0.0, 0.0], 1, &mut cache);
        // q = [0, 1] / rms = [0, sqrt 2]. k0 = [sqrt 2, 0], k1 = [0, sqrt 2], so the
        // scaled scores are [0, sqrt 2]. v0 = [0, 3], v1 = [0, 1]; the gate is
        // sigmoid(0) = 0.5 and o_proj keeps the second value.
        let p1 = 1.0 / (1.0 + (-std::f32::consts::SQRT_2).exp());
        let p0 = 1.0 - p1;
        close(y[1], (p0 * 3.0 + p1 * 1.0) * 0.5);
        close(y[0], 0.0);
    }

    #[test]
    fn changing_a_future_key_does_not_change_an_earlier_output() {
        let cfg = cfg();
        let w = weights();
        let run = |seq: &[[f32; 4]]| -> Vec<Vec<f32>> {
            let mut cache = AttnCache::new(&cfg, 4);
            seq.iter()
                .enumerate()
                .map(|(pos, x)| forward(&cfg, &w, x, pos, &mut cache))
                .collect()
        };
        let a = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let b = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let (ya, yb) = (run(&a), run(&b));
        // Same past, different future: position 1 is bit-identical...
        assert_eq!(ya[1], yb[1]);
        // ...while position 2, which can see the difference, is not.
        assert_ne!(ya[2], yb[2]);
    }

    #[test]
    fn partial_rope_rotates_half_split_pairs() {
        let (cos, sin) = rope_tables(4, 10_000.0, 1);
        let mut x = [1.0, 1.0, 0.0, 0.0];
        apply_rope(&mut x, 1, 4, &cos, &sin);
        // value i pairs with i + n_rot/2, not with its neighbour.
        close(x[0], 1.0f32.cos());
        close(x[2], 1.0f32.sin());
        let f = 10_000f32.powf(-0.5);
        close(x[1], f.cos());
        close(x[3], f.sin());
        // Only the first n_rot values turn; the tail of the head passes through.
        let mut y = [1.0, 0.0, 5.0, 6.0];
        apply_rope(&mut y, 1, 4, &cos[..1], &sin[..1]);
        assert_eq!(&y[2..], &[5.0, 6.0]);
    }

    #[test]
    fn gqa_shares_one_kv_head_across_query_heads() {
        let mut cfg = cfg();
        cfg.n_heads = 2;
        // Two query heads with identical projections, one KV head, and an
        // o_proj that is the identity so each head's output stays readable.
        let w = FullAttn {
            q: qt(
                4,
                4,
                &[
                    1., 0., 0., 0., 0., 1., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0.,
                ],
            ),
            o: qt(
                4,
                4,
                &[
                    1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
                ],
            ),
            ..weights()
        };
        let mut cache = AttnCache::new(&cfg, 4);
        let y = forward(&cfg, &w, &[1.0, 0.0, 0.0, 0.0], 0, &mut cache);
        // Both query heads read the single KV head's v = [0, 3]; q has no gate
        // rows here, so nothing scales them.
        close(y[0], 0.0);
        close(y[1], 3.0);
        close(y[2], 0.0);
        close(y[3], 3.0);
        assert_eq!(y.len(), cfg.hidden);
    }

    #[test]
    fn indexer_keeps_at_most_top_k_tokens() {
        let mut cfg = cfg();
        let w = weights();
        let mut cache = AttnCache::new(&cfg, 4);
        for (pos, x) in [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
        .iter()
        .enumerate()
        {
            forward(&cfg, &w, x, pos, &mut cache);
        }
        let q_idx = vec![0.0; cfg.indexer_heads * cfg.indexer_key_dim];
        // A budget at least as large as the context keeps everything: no threshold.
        cfg.indexer_top_k = 2048;
        assert_eq!(select_tokens(&cfg, &cache, &q_idx), vec![0, 1, 2]);
        // A one-token budget keeps one block (ties go to the lowest index).
        cfg.indexer_top_k = 1;
        assert_eq!(select_tokens(&cfg, &cache, &q_idx), vec![0]);
    }

    #[test]
    fn indexer_keeps_the_incomplete_tail_block() {
        let mut cfg = cfg();
        cfg.compress_ratios = vec![2];
        cfg.indexer_top_k = 2;
        let w = weights();
        let mut cache = AttnCache::new(&cfg, 8);
        for pos in 0..5 {
            let x = [1.0, (pos as f32) * 0.5, -0.25, 0.75];
            forward(&cfg, &w, &x, pos, &mut cache);
        }
        let q_idx = vec![0.0; cfg.indexer_heads * cfg.indexer_key_dim];
        // 5 positions, ratio 2: two complete blocks and a one-token tail; the
        // budget is one block, and the tail is always kept.
        assert_eq!(select_tokens(&cfg, &cache, &q_idx), vec![0, 1, 4]);
    }

    #[test]
    fn sustained_sparse_half_cache() {
        let mut cfg = cfg();
        cfg.compress_ratios = vec![0, 8];
        cfg.indexer_top_k = 16;
        let w = weights();
        let mut a = AttnCache::for_layer(&cfg, 8192, 1, false);
        let mut b = AttnCache::for_layer(&cfg, 8192, 1, true);
        let cap = b.idx_k.capacity();
        for pos in 0..8192 {
            let x = [1., (pos % 17) as f32 / 17., -0.25, 0.75];
            let y = forward(&cfg, &w, &x, pos, &mut a);
            let z = forward(&cfg, &w, &x, pos, &mut b);
            assert!(y.iter().zip(z).all(|(v, u)| (v - u).abs() < 0.002));
        }
        assert_eq!(b.idx_k.len(), 1024 * cfg.indexer_key_dim);
        assert_eq!(cap, b.idx_k.capacity());
    }

    #[test]
    fn snapshot_restore_round_trips_a_continued_forward() {
        let mut cfg = cfg();
        cfg.compress_ratios = vec![2];
        let w = weights();
        let x = |pos: usize| [1.0, (pos as f32) * 0.5, -0.25, 0.75];

        let mut cache = AttnCache::new(&cfg, 8);
        for pos in 0..3 {
            forward(&cfg, &w, &x(pos), pos, &mut cache);
        }
        // Three positions with ratio 2 leave one pooled block and one pending
        // token - the exact mid-block state a restore must reproduce.
        let snap = cache.snapshot();
        assert_eq!(snap.len, 3);
        assert_eq!(snap.idx_len, cfg.indexer_key_dim);

        let uninterrupted: Vec<Vec<f32>> = (3..6)
            .map(|pos| forward(&cfg, &w, &x(pos), pos, &mut cache))
            .collect();
        let idx_k = cache.idx_k.clone();
        let pending = cache.pending.clone();
        assert_eq!(cache.len, 6);

        cache.restore(&snap);
        assert_eq!(cache.len, 3);
        assert_eq!(cache.idx_k.len(), snap.idx_len);
        assert_eq!(cache.pending, snap.pending);

        // Continuing after the restore repeats the uninterrupted run exactly.
        let replayed: Vec<Vec<f32>> = (3..6)
            .map(|pos| forward(&cfg, &w, &x(pos), pos, &mut cache))
            .collect();
        assert_eq!(replayed, uninterrupted);
        assert_eq!(cache.idx_k, idx_k);
        assert_eq!(cache.pending, pending);
    }

    #[test]
    fn restore_discards_positions_written_after_the_snapshot() {
        let mut cfg = cfg();
        cfg.compress_ratios = vec![2];
        let w = weights();
        let a = [1.0, 0.5, -0.25, 0.75];
        let b = [0.25, -0.5, 0.0, 1.0];
        let tail = [0.0, 1.0, 1.0, 0.0];

        let mut cache = AttnCache::new(&cfg, 8);
        for (pos, x) in [a, b, tail].iter().enumerate() {
            forward(&cfg, &w, x, pos, &mut cache);
        }
        let snap = cache.snapshot();

        // A speculative future: position 3 completes the first pooled block.
        forward(&cfg, &w, &[1.0, 1.0, 1.0, 1.0], 3, &mut cache);
        assert_eq!(cache.len, 4);
        assert_eq!(cache.idx_k.len(), 2 * cfg.indexer_key_dim);
        cache.restore(&snap);

        // After the restore a different token at the same position is unaffected
        // by the discarded one: identical to a run that never saw it.
        let mut fresh = AttnCache::new(&cfg, 8);
        for (pos, x) in [a, b, tail].iter().enumerate() {
            forward(&cfg, &w, x, pos, &mut fresh);
        }
        for (pos, x) in [a, b].iter().enumerate() {
            let y = forward(&cfg, &w, x, 3 + pos, &mut cache);
            let z = forward(&cfg, &w, x, 3 + pos, &mut fresh);
            assert_eq!(y, z);
        }
        assert_eq!(cache.idx_k, fresh.idx_k);
        assert_eq!(cache.pending, fresh.pending);
        assert_eq!(cache.len, fresh.len);
    }

    #[test]
    fn room_counts_the_positions_left_before_the_forward_would_overrun() {
        let cfg = cfg();
        let w = weights();
        let mut cache = AttnCache::new(&cfg, 3);
        assert_eq!(cache.room(), 3);
        for pos in 0..3 {
            forward(&cfg, &w, &[1.0, 0.5, -0.5, 0.25], pos, &mut cache);
            assert_eq!(cache.room(), 3 - (pos + 1));
        }
        // Full: no room, so a chain helper clamps to zero instead of overrunning.
        assert_eq!(cache.room(), 0);

        // A restore hands the room back to the snapshot's boundary.
        let mut again = AttnCache::new(&cfg, 3);
        forward(&cfg, &w, &[1.0, 0.5, -0.5, 0.25], 0, &mut again);
        let snap = again.snapshot();
        forward(&cfg, &w, &[1.0, 0.5, -0.5, 0.25], 1, &mut again);
        assert_eq!(again.room(), 1);
        again.restore(&snap);
        assert_eq!(again.room(), 2);
    }

    #[test]
    fn keeps_shapes_through_the_forward() {
        let cfg = cfg();
        let w = weights();
        let mut cache = AttnCache::new(&cfg, 4);
        for pos in 0..4 {
            let y = forward(&cfg, &w, &[1.0, 0.5, -0.5, 0.25], pos, &mut cache);
            assert_eq!(y.len(), cfg.hidden);
            assert_eq!(cache.len(), pos + 1);
        }
        assert_eq!(cache.k.len(), 4 * cfg.n_kv_heads * cfg.head_dim);
        assert_eq!(cache.v.len(), 4 * cfg.n_kv_heads * cfg.head_dim);
        assert_eq!(cache.idx_k.len(), 4 * cfg.indexer_key_dim);
    }

    /// The GQA core as it was before the kv-head-outer rewrite: one query head
    /// at a time, decoding every selected K and V row again for each head.
    /// [`Gqa::core`] has to reproduce this bit for bit for any `group`.
    #[allow(clippy::too_many_arguments)]
    fn per_head_reference(
        cache: &AttnCache,
        q: &[f32],
        keys: &[usize],
        gates: &[f32],
        group: usize,
        hd: usize,
        kv_row: usize,
        scale: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; q.len()];
        let mut scores = vec![0.0f32; keys.len()];
        let mut krow = vec![0.0f32; hd];
        let mut vrow = vec![0.0f32; hd];
        for (h, (qh, oh)) in q.chunks_exact(hd).zip(out.chunks_exact_mut(hd)).enumerate() {
            let kbase = (h / group) * hd;
            for (s, &t) in scores.iter_mut().zip(keys) {
                *s = dot(qh, cache.k.read(t * kv_row + kbase, &mut krow[..hd])) * scale;
            }
            softmax(&mut scores);
            for (&p, &t) in scores.iter().zip(keys) {
                let vb = cache.v.read(t * kv_row + kbase, &mut vrow[..hd]);
                for (o, val) in oh.iter_mut().zip(vb) {
                    *o += p * val;
                }
            }
            if !gates.is_empty() {
                for (o, g) in oh.iter_mut().zip(&gates[h * hd..(h + 1) * hd]) {
                    *o *= sigmoid(*g);
                }
            }
        }
        out
    }

    /// Two KV heads, `group` heads each, several keys, both cache types: the
    /// kv-head-outer core must equal the per-head loop exactly, and swapping
    /// which KV head a group reads must show up (a single KV head would hide
    /// a mis-mapped `kbase`).
    #[test]
    fn kv_head_outer_core_is_bit_identical_to_the_per_head_loop() {
        let mut cfg = cfg();
        cfg.n_kv_heads = 2;
        cfg.compress_ratios = vec![0];
        let hd = cfg.head_dim;
        let kv_row = cfg.n_kv_heads * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        for group in [1usize, 2, 3, 8] {
            cfg.n_heads = cfg.n_kv_heads * group;
            let q_row = cfg.n_heads * hd;
            for half in [false, true] {
                let mut cache = AttnCache::for_layer(&cfg, 6, 0, half);
                // Deterministic pseudo-random K/V rows, distinct per position and
                // per KV head, so a swapped or reused row cannot pass unnoticed.
                for pos in 0..5 {
                    let row: Vec<f32> = (0..kv_row)
                        .map(|j| (((pos * 5 + j * 7) % 13) as f32 - 6.0) / 3.0)
                        .collect();
                    cache.k.put(pos * kv_row, &row);
                    let row: Vec<f32> = (0..kv_row)
                        .map(|j| (((pos * 3 + j * 11) % 17) as f32 - 8.0) / 4.0)
                        .collect();
                    cache.v.put(pos * kv_row, &row);
                }
                let q: Vec<f32> = (0..q_row)
                    .map(|i| (((i * 5 + 3) % 19) as f32 - 9.0) / 5.0)
                    .collect();
                let gates: Vec<f32> = (0..q_row).map(|i| (i as f32 - 3.0) / 7.0).collect();
                for keys in [vec![0usize], vec![0, 1, 2, 3, 4], vec![4, 2, 0]] {
                    for use_gates in [false, true] {
                        let gates = if use_gates { &gates[..] } else { &[][..] };
                        let want =
                            per_head_reference(&cache, &q, &keys, gates, group, hd, kv_row, scale);
                        let mut got = vec![0.0f32; q_row];
                        let mut scores = vec![0.0f32; group * keys.len()];
                        let mut row = vec![0.0f32; hd];
                        let mut qt = vec![0.0f32; group * hd];
                        Gqa {
                            kv_row,
                            hd,
                            group,
                            scale,
                        }
                        .core(
                            &cache,
                            &q,
                            &keys,
                            gates,
                            &mut got,
                            &mut GqaBufs {
                                scores: &mut scores,
                                row: &mut row,
                                qt: &mut qt,
                            },
                        );
                        assert_eq!(got, want, "group {group} half {half} keys {keys:?}");
                    }
                }
            }
        }
    }

    /// Every f16 bit pattern decodes to the same f32 through the F16C path as
    /// through `half`'s conversion. NaN rows are skipped (hardware may pick a
    /// different quiet-NaN payload; the payload is not arithmetic identity) and
    /// counted instead, so a change in the NaN set still fails the test.
    #[test]
    fn f16c_decode_matches_half_for_every_bit_pattern() {
        let all: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
        let mut got = vec![0.0f32; all.len()];
        decode_f16(&all, &mut got);
        let (mut checked, mut nan) = (0, 0);
        for (bits, &g) in (0..=u16::MAX).zip(&got) {
            let want = f16::from_bits(bits).to_f32();
            if want.is_nan() {
                nan += 1;
                continue;
            }
            assert_eq!(g.to_bits(), want.to_bits(), "pattern {bits:#06x}");
            checked += 1;
        }
        assert_eq!(checked + nan, 65536);
        assert_eq!(nan, 2 * 1023, "f16 has 2 * 1023 NaN patterns");
        // Both signs of zero, every subnormal, every normal and both
        // infinities are compared above.
        assert_eq!(got[0x0000].to_bits(), 0x0000_0000);
        assert_eq!(got[0x8000].to_bits(), 0x8000_0000);
    }

    /// The wider lanes (the AVX2 eight-lane K kernel and AVX-512 value fold)
    /// change only instruction shape, never a sum: an `hd` of 8 or 16 makes the
    /// test cover a full vector plus a scalar tail in every lane.
    #[test]
    fn wide_lanes_are_bit_identical_to_the_scalar_chains() {
        let mut cfg = cfg();
        cfg.n_kv_heads = 2;
        cfg.compress_ratios = vec![0];
        for hd in [2usize, 8, 16] {
            cfg.head_dim = hd;
            cfg.value_dim = hd;
            let kv_row = cfg.n_kv_heads * hd;
            let scale = 1.0 / (hd as f32).sqrt();
            for group in [1usize, 8] {
                cfg.n_heads = cfg.n_kv_heads * group;
                let q_row = cfg.n_heads * hd;
                let mut cache = AttnCache::for_layer(&cfg, 5, 0, true);
                for pos in 0..4 {
                    let row: Vec<f32> = (0..kv_row)
                        .map(|j| (((pos * 7 + j * 5) % 23) as f32 - 11.0) / 8.0)
                        .collect();
                    cache.k.put(pos * kv_row, &row);
                    let row: Vec<f32> = (0..kv_row)
                        .map(|j| (((pos * 11 + j * 3) % 29) as f32 - 14.0) / 16.0)
                        .collect();
                    cache.v.put(pos * kv_row, &row);
                }
                let q: Vec<f32> = (0..q_row)
                    .map(|i| (((i * 7 + 5) % 31) as f32 - 15.0) / 9.0)
                    .collect();
                let gates: Vec<f32> = (0..q_row).map(|i| (i as f32 - 4.0) / 5.0).collect();
                for keys in [vec![0usize], vec![0, 1, 2, 3], vec![3, 1]] {
                    let want =
                        per_head_reference(&cache, &q, &keys, &gates, group, hd, kv_row, scale);
                    let mut got = vec![0.0f32; q_row];
                    let mut scores = vec![0.0f32; group * keys.len()];
                    let mut row = vec![0.0f32; hd];
                    let mut qt = vec![0.0f32; group * hd];
                    Gqa {
                        kv_row,
                        hd,
                        group,
                        scale,
                    }
                    .core(
                        &cache,
                        &q,
                        &keys,
                        &gates,
                        &mut got,
                        &mut GqaBufs {
                            scores: &mut scores,
                            row: &mut row,
                            qt: &mut qt,
                        },
                    );
                    assert_eq!(got, want, "hd {hd} group {group} keys {keys:?}");
                }
            }
        }
    }
}
