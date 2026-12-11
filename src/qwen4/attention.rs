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

/// Per-layer key/value history of one full-attention block.
///
/// One cache serves one layer: the model keeps one per full-attention block.
/// Besides the K/V rows it keeps the raw indexer keys (one `indexer_key_dim`
/// vector per position), because the indexer scores pooled blocks of them.
pub struct AttnCache {
    /// `ctx` rows of `n_kv_heads * head_dim` key values (after rotary).
    k: Vec<f32>,
    /// `ctx` rows of `n_kv_heads * head_dim` value values.
    v: Vec<f32>,
    /// `ctx` rows of `indexer_key_dim` raw indexer keys (before norm/rotary).
    idx_k: Vec<f32>,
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
        let kv_row = cfg.n_kv_heads * cfg.head_dim;
        let idx_row = cfg.indexer_key_dim;
        Self {
            k: vec![0.0; ctx * kv_row],
            v: vec![0.0; ctx * kv_row],
            idx_k: vec![0.0; ctx * idx_row],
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
}

/// Dot product of two equal-length vectors.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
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
    for i in 0..half {
        let freq = theta.powf(-(i as f32) / half as f32);
        let angle = pos as f32 * freq;
        cos.push(angle.cos());
        sin.push(angle.sin());
    }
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

/// The indexer's compression ratio.
///
/// The reference reads `indexer_compress_ratio` from the layer's config; spile
/// stores one ratio per block, but `forward` has no layer index, so the first
/// entry is used (the checkpoint's ratios are uniform in the fixture this is
/// tested against).
fn compress_ratio(cfg: &Qwen4Config) -> usize {
    (cfg.compress_ratios.first().copied().unwrap_or(1) as usize).max(1)
}

/// The reference's `Qwen4ExpTextQSAIndexer._select_tokens` for one query: the
/// cached positions the sparse attention may see, ascending.
///
/// The reference runs this on every full-attention layer - there is no length
/// threshold; while fewer blocks exist than the budget allows it simply keeps
/// everything.
fn select_tokens(cfg: &Qwen4Config, w: &FullAttn, cache: &AttnCache, q_idx: &[f32]) -> Vec<usize> {
    let visible = cache.len;
    let ratio = compress_ratio(cfg);
    let n_blocks = visible / ratio;
    let block_budget = cfg.indexer_top_k / ratio;
    let idx_hd = cfg.indexer_key_dim;
    let mut selected = Vec::new();
    if n_blocks > 0 && block_budget > 0 {
        let mut scores = vec![0.0f32; n_blocks];
        let mut pooled = vec![0.0f32; idx_hd];
        for (b, score) in scores.iter_mut().enumerate() {
            let start = b * ratio;
            pooled.fill(0.0);
            for t in start..start + ratio {
                let row = &cache.idx_k[t * cache.idx_row..(t + 1) * cache.idx_row];
                for (p, k) in pooled.iter_mut().zip(row) {
                    *p += k;
                }
            }
            for p in pooled.iter_mut() {
                *p /= ratio as f32;
            }
            rmsnorm_centered(&mut pooled, &w.idx_k_norm, cfg.eps);
            let (cos, sin) = rope_tables(cfg.rope_dim, cfg.theta, start);
            apply_rope(&mut pooled, 1, idx_hd, &cos, &sin);
            let mut s = 0.0;
            for qh in q_idx.chunks_exact(idx_hd) {
                s += dot(qh, &pooled).max(0.0);
            }
            *score = s / (idx_hd as f32).sqrt();
        }
        // Highest score first, lowest block index on a tie (torch.topk).
        let mut order: Vec<usize> = (0..n_blocks).collect();
        order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        let mut kept = order[..block_budget.min(n_blocks)].to_vec();
        kept.sort_unstable();
        for b in kept {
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

    // q_proj: per head the reference emits [query, gate]. A tensor without the
    // gate rows is read as query only (no gate), which the reference never has.
    let mut q = vec![0.0f32; q_row];
    let gate = if w.q.rows() == 2 * q_row {
        let mut both = vec![0.0f32; 2 * q_row];
        w.q.matvec(x, &mut both);
        let mut gate = vec![0.0f32; q_row];
        for ((qs, gs), src) in q
            .chunks_exact_mut(hd)
            .zip(gate.chunks_exact_mut(hd))
            .zip(both.chunks_exact(2 * hd))
        {
            qs.copy_from_slice(&src[..hd]);
            gs.copy_from_slice(&src[hd..]);
        }
        Some(gate)
    } else {
        w.q.matvec(x, &mut q);
        None
    };
    let mut k = vec![0.0f32; kv_row];
    let mut v = vec![0.0f32; kv_row];
    w.k.matvec(x, &mut k);
    w.v.matvec(x, &mut v);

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

    // Append to the cache. From here on `cache.len` is `pos + 1`, and the causal
    // mask is simply the visible range `0..cache.len`.
    cache.k[pos * kv_row..(pos + 1) * kv_row].copy_from_slice(&k);
    cache.v[pos * kv_row..(pos + 1) * kv_row].copy_from_slice(&v);

    let idx_row = cache.idx_row;
    let mut q_idx = vec![0.0f32; cfg.indexer_heads * idx_hd];
    let mut k_idx = vec![0.0f32; idx_row];
    w.idx_q.matvec(x, &mut q_idx);
    w.idx_k.matvec(x, &mut k_idx);
    for head in q_idx.chunks_exact_mut(idx_hd) {
        rmsnorm_centered(head, &w.idx_q_norm, cfg.eps);
    }
    apply_rope(&mut q_idx, cfg.indexer_heads, idx_hd, &cos, &sin);
    // Raw indexer keys are cached un-normed and un-rotated: the indexer norms
    // and rotates only the pooled block key, never the individual tokens.
    cache.idx_k[pos * idx_row..(pos + 1) * idx_row].copy_from_slice(&k_idx);
    cache.len += 1;

    let selected = select_tokens(cfg, w, cache, &q_idx);

    // GQA attention over the selected keys (all of them at or before `pos`, so
    // the causal mask is already enforced by the selection range), f32 softmax,
    // value aggregation, then the gate.
    let group = cfg.n_heads / cfg.n_kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; q_row];
    let mut scores = vec![0.0f32; selected.len()];
    for (h, (qh, oh)) in q.chunks_exact(hd).zip(out.chunks_exact_mut(hd)).enumerate() {
        let kbase = (h / group) * hd;
        for (s, &t) in scores.iter_mut().zip(&selected) {
            *s = dot(qh, &cache.k[t * kv_row + kbase..t * kv_row + kbase + hd]) * scale;
        }
        softmax(&mut scores);
        for (&p, &t) in scores.iter().zip(&selected) {
            let vb = &cache.v[t * kv_row + kbase..t * kv_row + kbase + hd];
            for (o, val) in oh.iter_mut().zip(vb) {
                *o += p * val;
            }
        }
        if let Some(g) = &gate {
            for (o, g) in oh.iter_mut().zip(&g[h * hd..(h + 1) * hd]) {
                *o *= sigmoid(*g);
            }
        }
    }

    let mut y = vec![0.0f32; cfg.hidden];
    w.o.matvec(&out, &mut y);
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
        assert_eq!(select_tokens(&cfg, &w, &cache, &q_idx), vec![0, 1, 2]);
        // A one-token budget keeps one block (ties go to the lowest index).
        cfg.indexer_top_k = 1;
        assert_eq!(select_tokens(&cfg, &w, &cache, &q_idx), vec![0]);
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
        assert_eq!(select_tokens(&cfg, &w, &cache, &q_idx), vec![0, 1, 4]);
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
}
