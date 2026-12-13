//! The per-layer-token embedding (PLE) and the n-gram embedding branch.
//!
//! PLE gives one decoder layer an extra input: the hashed n-gram embedding of
//! the token history, projected to one key per hyper-connection stream and to a
//! shared value, gated by the normalized hidden state, then refined by a dilated
//! depthwise convolution. The block adds the result to its hidden state.
//!
//! Reference: `transformers/models/qwen4_exp/modeling_qwen4_exp.py`,
//! `Qwen4ExpTextNGramEmbedding` + `Qwen4ExpTextPLELayer`.
//!
//! Stated by the reference: the n-gram hash (an order-`n` mix of the last `n`
//! tokens with splitmix64-derived odd multipliers, one prime-sized vocabulary
//! slice per head), the grouped RMS norms, the signed-square-root gate, the
//! SiLU depthwise convolution dilated by the n-gram size, and the
//! `gated_value + conv` output that the block adds to the residual.
//!
//! Inferred, because [`Qwen4Config`] carries no PLE hash constants (the GGUF
//! keeps them in `qwen4exp.ple.*` metadata this crate does not read yet): the
//! per-head slice sizes and offsets are the reference's prime walk started from
//! the token vocabulary, and the seed is the reference default (1234).

use crate::ops::{rmsnorm, silu};
use crate::qwen4::{Ple, Qwen4Config};

// SplitMix64 constants, as in the reference's `_splitmix64`.
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;
/// The reference's default hash seed.
const HASH_SEED: u64 = 1234;
/// Position of this PLE module among the model's PLE layers: [`Ple`] holds one.
const PLE_LAYER_INDEX: usize = 0;

/// Number of hashed heads: one set of `heads_per_ngram` per n-gram order.
fn head_count(cfg: &Qwen4Config) -> usize {
    cfg.ple_ngram.saturating_sub(1) * cfg.ple_heads_per_ngram
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// One odd multiplier per context position, from the reference's
/// `_build_layer_multipliers`: large enough to spread small token ids apart,
/// and bounded so the products cannot overflow.
fn layer_multipliers(cfg: &Qwen4Config) -> Vec<u64> {
    if !cfg.ple_layer_multipliers.is_empty() {
        return cfg
            .ple_layer_multipliers
            .iter()
            .map(|&v| v as u64)
            .collect();
    }
    let unigram = cfg.vocab.max(1) as u64;
    let multiplier_max = ((1u64 << 63) - 1) / unigram;
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = HASH_SEED.wrapping_add(PRIME_1 * PLE_LAYER_INDEX as u64);
    (0..cfg.ple_ngram)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1));
            2 * (splitmix64(value) % half_bound) + 1
        })
        .collect()
}

fn is_prime(value: usize) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    (3..=value.isqrt())
        .step_by(2)
        .all(|d| !value.is_multiple_of(d))
}

/// The `count`-th prime strictly after `start`, as in `_find_nth_prime_after`.
fn nth_prime_after(start: usize, count: usize) -> usize {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// Sizes and offsets of each head's vocabulary slice in the PLE table.
///
/// The reference gives every head its own prime-sized slice, walking the primes
/// from `ngram_vocab_size_base` and accumulating the offsets. That base, the
/// seed's effect and the resulting arrays are GGUF metadata; since
/// [`Qwen4Config`] does not carry them, the token vocabulary stands in for the
/// base: the walk is the reference's, only its starting point is inferred.
fn head_ranges(cfg: &Qwen4Config) -> (Vec<usize>, Vec<usize>) {
    if !cfg.ple_head_vocab_sizes.is_empty() {
        return (
            cfg.ple_head_vocab_sizes
                .iter()
                .map(|&v| v as usize)
                .collect(),
            cfg.ple_head_offsets.iter().map(|&v| v as usize).collect(),
        );
    }
    let base = cfg.vocab.max(1);
    let heads = head_count(cfg);
    let mut sizes = Vec::with_capacity(heads);
    let mut offsets = Vec::with_capacity(heads);
    let mut total = 0;
    for head in 0..heads {
        let size = nth_prime_after(base - 1, PLE_LAYER_INDEX * heads + head + 1);
        sizes.push(size);
        offsets.push(total);
        total += size;
    }
    (sizes, offsets)
}

/// The per-call, config-only half of the hash: the multipliers and each head's
/// prime-sized table slice. It depends on nothing but [`Qwen4Config`], so a
/// [`PleConvState`] computes it once instead of once per token per PLE layer
/// (the prime walk is a lot of trial division).
#[derive(Clone)]
struct Derived {
    multipliers: Vec<u64>,
    sizes: Vec<usize>,
    offsets: Vec<usize>,
}

impl Derived {
    fn new(cfg: &Qwen4Config) -> Self {
        let (sizes, offsets) = head_ranges(cfg);
        Self {
            multipliers: layer_multipliers(cfg),
            sizes,
            offsets,
        }
    }
}

/// One hashed table row per n-gram head, for the token at `end` of `token_ids`.
///
/// Empty when there is no token to hash. Missing predecessors (before the
/// sequence start) read as the checkpoint's PLE EOS token, and an EOS in the
/// window resets every older position to EOS too - both exactly as the
/// reference's `set_input` does. The current token's own EOS does not cut its
/// context.
fn ngram_row_ids(
    cfg: &Qwen4Config,
    derived: &Derived,
    token_ids: &[u32],
    end: usize,
) -> Vec<usize> {
    let heads = head_count(cfg);
    if token_ids.is_empty() || heads == 0 {
        return Vec::new();
    }
    let end = end.min(token_ids.len() - 1);
    let eos = cfg.ple_eos as u64;
    let n_gram = cfg.ple_ngram.max(1);
    // ctx[0] is the current token; ctx[s] the s-th predecessor, already cut.
    let mut ctx = vec![0u64; n_gram];
    ctx[0] = token_ids[end] as u64;
    let mut cut = false;
    for s in 1..n_gram {
        let t = if cut || s > end {
            None
        } else {
            Some(token_ids[end - s] as u64)
        };
        cut = cut || t.is_none() || t == Some(eos);
        ctx[s] = if cut { eos } else { t.unwrap_or(eos) };
    }
    let multipliers = &derived.multipliers;
    let (sizes, offsets) = (&derived.sizes, &derived.offsets);
    let mut ids = Vec::with_capacity(heads);
    for ngram in 2..=n_gram {
        let mut mixed = ctx[0].wrapping_mul(multipliers[0]);
        for (position, &multiplier) in multipliers.iter().enumerate().take(ngram).skip(1) {
            mixed ^= ctx[position].wrapping_mul(multiplier);
        }
        let first = (ngram - 2) * cfg.ple_heads_per_ngram;
        for head in first..first + cfg.ple_heads_per_ngram {
            ids.push((mixed % sizes[head] as u64) as usize + offsets[head]);
        }
    }
    ids
}

/// The hashed n-gram embedding of the last token of `token_ids`.
///
/// One value per head (n-gram order major, head minor), in head order: the row
/// index into the PLE table that each head selects. The values are row indices
/// rather than gathered rows because the table lives in [`Ple`], which this
/// signature does not take; [`forward`] gathers them.
pub fn ngram_embedding(cfg: &Qwen4Config, token_ids: &[u32]) -> Vec<f32> {
    let end = token_ids.len().saturating_sub(1);
    let derived = Derived::new(cfg);
    ngram_row_ids(cfg, &derived, token_ids, end)
        .into_iter()
        .map(|id| id as f32)
        .collect()
}

/// The reference's `Qwen4ExpTextRMSNorm(group_size = hidden_size)`: one RMS norm
/// per group, each with its own slice of the 1-D weight. The GGUF stores these
/// weights already one-centred, so there is no `1 +`.
fn grouped_rmsnorm(x: &[f32], weight: &[f32], groups: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len(), "a norm weight must match its input");
    assert!(
        groups > 0 && x.len().is_multiple_of(groups),
        "input must split into whole groups"
    );
    let group = x.len() / groups;
    let mut out = vec![0.0; x.len()];
    for ((xs, ws), os) in x
        .chunks(group)
        .zip(weight.chunks(group))
        .zip(out.chunks_mut(group))
    {
        rmsnorm(xs, ws, eps, os);
    }
    out
}

/// The PLE contribution of one position: what the block adds to its hidden
/// state.
///
/// `token_ids` is the token history and `pos` the position of the current
/// token; the n-gram window ends there (clamped to the history). `x` is the
/// block's hidden state, `hc_count * hidden` wide. The return value is the
/// reference's PLE output (gated value plus the short convolution) - the block
/// adds it to `x`, it is not the summed residual.
///
/// The PLE short-convolution history: the last `(kernel - 1) * dilation`
/// normalized inputs per channel, oldest first.
#[derive(Clone)]
pub struct PleConvState {
    hist: Vec<f32>,
    /// The checkpoint's `conv1d` weights, dequantized once instead of once per
    /// token (`hc_dim` rows read out of the tensor every call otherwise).
    /// Shared by clones so a state snapshot stays cheap.
    conv_w: std::sync::Arc<Vec<f32>>,
    /// The tensor `conv_w` came from (address and shape), to rebuild if a
    /// different model ever runs through this state.
    conv_key: (usize, usize, usize),
    /// The config-only hash constants, computed on first use.
    derived: Option<Derived>,
}

impl PleConvState {
    pub fn new(cfg: &Qwen4Config) -> Self {
        Self {
            hist: vec![0.0; cfg.hc_count * cfg.hidden * Self::taps(cfg)],
            conv_w: std::sync::Arc::new(Vec::new()),
            conv_key: (0, 0, 0),
            derived: None,
        }
    }

    fn taps(cfg: &Qwen4Config) -> usize {
        cfg.ple_conv.saturating_sub(1) * cfg.ple_ngram.max(1)
    }

    /// The `conv1d` weights as `[channel][tap]` f32, dequantized on the first
    /// token and reused after that. The values are exactly what
    /// `w.conv1d.row(channel, ..)` returns, so this is bit-identical.
    fn conv_weights(&mut self, w: &Ple, channels: usize, kernel: usize) -> &[f32] {
        let key = (
            std::ptr::from_ref(&w.conv1d) as usize,
            w.conv1d.rows(),
            w.conv1d.cols(),
        );
        if self.conv_key != key || self.conv_w.len() != channels * kernel {
            let mut conv_w = vec![0.0; channels * kernel];
            for (channel, taps) in conv_w.chunks_mut(kernel).enumerate() {
                w.conv1d.row(channel, taps);
            }
            self.conv_w = std::sync::Arc::new(conv_w);
            self.conv_key = key;
        }
        &self.conv_w[..]
    }
}

/// The convolution is dilated by the n-gram size and causal; `conv` carries its
/// history so every tap reads a real earlier position (zeros before the start).
pub fn forward(
    cfg: &Qwen4Config,
    w: &Ple,
    token_ids: &[u32],
    x: &[f32],
    pos: usize,
    conv: &mut PleConvState,
) -> Vec<f32> {
    let hc = cfg.hc_count;
    let hidden = cfg.hidden;
    let hc_dim = hc * hidden;
    let heads = head_count(cfg);
    let head_dim = w.token_embd.cols();
    let emb_dim = heads * head_dim;

    assert_eq!(
        x.len(),
        hc_dim,
        "the hidden state must be hc_count * hidden wide"
    );
    assert_eq!(w.key.rows(), hc_dim);
    assert_eq!(w.key.cols(), emb_dim);
    assert_eq!(w.value.rows(), hidden);
    assert_eq!(w.value.cols(), emb_dim);
    assert_eq!(w.conv1d.rows(), hc_dim);
    assert_eq!(w.conv1d.cols(), cfg.ple_conv);
    assert!(cfg.ple_conv >= 1, "the PLE convolution needs a kernel");

    // 1. The n-gram embedding: one table row per head, concatenated. The table
    //    is the huge global embedding, so it is read row by row, never expanded.
    let ids = {
        if conv.derived.is_none() {
            conv.derived = Some(Derived::new(cfg));
        }
        let derived = conv.derived.as_ref().expect("just filled");
        ngram_row_ids(cfg, derived, token_ids, pos)
    };
    let mut emb = vec![0.0; emb_dim];
    for (head, chunk) in emb.chunks_mut(head_dim).enumerate() {
        let Some(&id) = ids.get(head) else {
            // no token to hash: the embedding stays zero
            break;
        };
        assert!(
            id < w.token_embd.rows(),
            "n-gram head {head} hashes to row {id}, past the PLE table's {} rows",
            w.token_embd.rows()
        );
        w.token_embd.row(id, chunk);
    }

    // 2. Key per hyper-connection stream, value shared by all of them.
    let mut key = vec![0.0; hc_dim];
    w.key.matvec(&emb, &mut key);
    let mut value = vec![0.0; hidden];
    w.value.matvec(&emb, &mut value);

    // 3. The grouped norms of the key and of the block's hidden state.
    let key_normed = grouped_rmsnorm(&key, &w.norm_key, hc, cfg.eps);
    let query_normed = grouped_rmsnorm(x, &w.norm_query, hc, cfg.eps);

    // 4. One gate per stream: the key/query dot product scaled by sqrt(hidden),
    //    through a signed square root.
    let scale = 1.0 / (hidden as f32).sqrt();
    let gate: Vec<f32> = (0..hc)
        .map(|stream| {
            let at = stream * hidden..(stream + 1) * hidden;
            let dot: f32 = key_normed[at.clone()]
                .iter()
                .zip(&query_normed[at])
                .map(|(k, q)| k * q)
                .sum();
            let g = dot * scale;
            if g > 0.0 {
                g.max(1e-6).sqrt()
            } else if g < 0.0 {
                -(-g).max(1e-6).sqrt()
            } else {
                0.0
            }
        })
        .collect();

    // 5. The gated value: one copy of `value` per stream, scaled by its gate.
    let mut gated = vec![0.0; hc_dim];
    for (stream, &g) in gate.iter().enumerate() {
        let weight = 1.0 / (1.0 + (-g).exp());
        for (out, &v) in gated[stream * hidden..(stream + 1) * hidden]
            .iter_mut()
            .zip(&value)
        {
            *out = weight * v;
        }
    }

    // 6. norm_conv, then the depthwise convolution, then SiLU.
    let conv_in = grouped_rmsnorm(&gated, &w.norm_conv, hc, cfg.eps);
    let kernel = cfg.ple_conv;
    let dilation = cfg.ple_ngram.max(1);
    let taps_n = PleConvState::taps(cfg);
    let mut hist = std::mem::take(&mut conv.hist);
    assert_eq!(
        hist.len(),
        hc_dim * taps_n,
        "the conv state belongs to another config"
    );
    let conv_w = conv.conv_weights(w, hc_dim, kernel);

    // 7. The block adds this to its hidden state.
    let mut out = gated;
    for (channel, (o, &normalized)) in out.iter_mut().zip(&conv_in).enumerate() {
        let base = channel * taps_n;
        let taps = &conv_w[channel * kernel..(channel + 1) * kernel];
        // Record this position, then read every tap: out[c] = sum_k w[k] * h[t - (K-1-k)*d].
        hist.copy_within(base + 1..base + taps_n, base);
        if taps_n > 0 {
            hist[base + taps_n - 1] = normalized;
        }
        let mut acc = 0.0;
        for (k, &weight) in taps.iter().enumerate() {
            let lag = (kernel - 1 - k) * dilation;
            if lag == 0 {
                acc += weight * normalized;
            } else if lag < taps_n {
                acc += weight * hist[base + taps_n - 1 - lag];
            }
        }
        *o += silu(acc);
    }
    conv.hist = hist;
    let _ = pos;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use crate::tensor::Qt;

    /// A small Qwen4 shape: hidden 8, 2 hyper-connection streams, 4 n-gram heads
    /// of width 4.
    fn cfg() -> Qwen4Config {
        Qwen4Config {
            n_layers: 4,
            hidden: 8,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            value_dim: 4,
            rope_dim: 2,
            rope_sections: vec![1, 1, 0, 0],
            theta: 10_000.0,
            eps: 1e-6,
            n_experts: 2,
            n_experts_used: 1,
            ffn_expert: 4,
            ffn_shared: 4,
            n_nextn: 0,
            ssm_conv: 2,
            ssm_state: 4,
            ssm_groups: 1,
            ssm_dt_rank: 2,
            ssm_inner: 8,
            recurrent: vec![true; 4],
            full_attn_interval: 4,
            hc_count: 2,
            hc_lowrank: 4,
            indexer_heads: 1,
            indexer_key_dim: 2,
            indexer_top_k: 2,
            compress_ratios: vec![1; 4],
            ple_layers: vec![1],
            ple_ngram: 3,
            ple_heads_per_ngram: 2,
            ple_conv: 2,
            ple_eos: 0,
            ple_embd: 4,
            ctx: 32,
            vocab: 16,
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            ple_layer_multipliers: Vec::new(),
        }
    }

    /// The checkpoint's real head layout: 16 heads of 128 values, 4 streams.
    fn wide_cfg() -> Qwen4Config {
        Qwen4Config {
            hidden: 64,
            hc_count: 4,
            ple_heads_per_ngram: 8,
            ple_embd: 128,
            ple_conv: 4,
            ple_eos: 0,
            vocab: 32,
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            ple_layer_multipliers: Vec::new(),
            ..cfg()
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
        Qt::from_parts(GgmlType::F32, rows, cols, data).unwrap()
    }

    fn n_heads(cfg: &Qwen4Config) -> usize {
        head_count(cfg)
    }

    /// A PLE whose n-gram table is `table(r, c)` and whose projections are
    /// small non-zero patterns.
    fn ple(cfg: &Qwen4Config, table: impl Fn(usize, usize) -> f32) -> Ple {
        let heads = n_heads(cfg);
        let (sizes, offsets) = head_ranges(cfg);
        let rows = offsets[heads - 1] + sizes[heads - 1];
        let hc_dim = cfg.hc_count * cfg.hidden;
        Ple {
            token_embd: qt(rows, cfg.ple_embd, table),
            key: qt(hc_dim, heads * cfg.ple_embd, |r, c| {
                ((r + c) % 7) as f32 * 0.1 - 0.3
            }),
            value: qt(cfg.hidden, heads * cfg.ple_embd, |r, c| {
                ((r * 3 + c) % 5) as f32 * 0.2 - 0.4
            }),
            conv1d: qt(hc_dim, cfg.ple_conv, |r, c| {
                ((r + c) % 3) as f32 * 0.5 - 0.25
            }),
            norm_conv: vec![1.0; hc_dim],
            norm_key: vec![1.0; hc_dim],
            norm_query: vec![1.0; hc_dim],
        }
    }

    fn hidden_state(cfg: &Qwen4Config) -> Vec<f32> {
        (0..cfg.hc_count * cfg.hidden)
            .map(|i| (i as f32 * 0.37).sin())
            .collect()
    }

    // -- n-gram branch ------------------------------------------------------

    #[test]
    fn ngram_embedding_has_one_entry_per_head() {
        let c = cfg();
        assert_eq!(ngram_embedding(&c, &[1, 2, 3, 4, 5]).len(), n_heads(&c));
    }

    #[test]
    fn ngram_embedding_is_empty_without_tokens() {
        let c = cfg();
        assert!(ngram_embedding(&c, &[]).is_empty());
    }

    #[test]
    fn ngram_embedding_is_deterministic() {
        let c = cfg();
        assert_eq!(
            ngram_embedding(&c, &[3, 6, 9, 12]),
            ngram_embedding(&c, &[3, 6, 9, 12])
        );
    }

    #[test]
    fn ngram_embedding_changes_when_the_last_token_changes() {
        let c = cfg();
        assert_ne!(
            ngram_embedding(&c, &[1, 2, 3, 4, 5]),
            ngram_embedding(&c, &[1, 2, 3, 4, 7])
        );
    }

    #[test]
    fn ngram_embedding_ignores_tokens_outside_the_window() {
        let c = cfg(); // ngram size 3: only the last three tokens hash
        let base = ngram_embedding(&c, &[1, 2, 3, 4, 5]);
        assert_eq!(ngram_embedding(&c, &[9, 2, 3, 4, 5]), base);
        assert_eq!(ngram_embedding(&c, &[1, 8, 3, 4, 5]), base);
    }

    #[test]
    fn ngram_embedding_stays_inside_the_table() {
        let c = cfg();
        let (sizes, offsets) = head_ranges(&c);
        let total = offsets[sizes.len() - 1] + sizes[sizes.len() - 1];
        for id in ngram_embedding(&c, &[4, 5, 6, 7, 8]) {
            assert!((0.0..total as f32).contains(&id), "{id} outside {total}");
        }
    }

    // -- the PLE layer ------------------------------------------------------

    #[test]
    fn forward_returns_one_value_per_hyper_connection_stream() {
        let c = cfg();
        let p = ple(&c, |r, col| ((r * 31 + col) % 11) as f32 * 0.1 - 0.5);
        let out = forward(
            &c,
            &p,
            &[1, 2, 3],
            &hidden_state(&c),
            2,
            &mut PleConvState::new(&c),
        );
        assert_eq!(out.len(), c.hc_count * c.hidden);
        assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
    }

    #[test]
    fn forward_is_deterministic() {
        let c = cfg();
        let p = ple(&c, |r, col| ((r * 31 + col) % 11) as f32 * 0.1 - 0.5);
        let x = hidden_state(&c);
        assert_eq!(
            forward(&c, &p, &[3, 5, 7, 9], &x, 3, &mut PleConvState::new(&c)),
            forward(&c, &p, &[3, 5, 7, 9], &x, 3, &mut PleConvState::new(&c))
        );
    }

    #[test]
    fn an_all_zero_table_yields_zeros() {
        let c = cfg();
        let p = ple(&c, |_, _| 0.0);
        let out = forward(
            &c,
            &p,
            &[1, 2, 3, 4],
            &hidden_state(&c),
            3,
            &mut PleConvState::new(&c),
        );
        assert!(out.iter().all(|v| *v == 0.0), "{out:?}");
    }

    #[test]
    fn forward_depends_on_the_last_token() {
        let c = cfg();
        let p = ple(&c, |r, col| ((r * 31 + col) % 11) as f32 * 0.1 - 0.5);
        let x = hidden_state(&c);
        assert_ne!(
            forward(&c, &p, &[1, 2, 3, 4, 5], &x, 4, &mut PleConvState::new(&c)),
            forward(&c, &p, &[1, 2, 3, 4, 7], &x, 4, &mut PleConvState::new(&c))
        );
    }

    #[test]
    fn forward_ignores_tokens_outside_the_window() {
        let c = cfg();
        let p = ple(&c, |r, col| ((r * 31 + col) % 11) as f32 * 0.1 - 0.5);
        let x = hidden_state(&c);
        assert_eq!(
            forward(&c, &p, &[9, 2, 3, 4], &x, 3, &mut PleConvState::new(&c)),
            forward(&c, &p, &[1, 2, 3, 4], &x, 3, &mut PleConvState::new(&c))
        );
    }

    #[test]
    fn forward_is_scale_invariant_in_the_hidden_state() {
        // x only feeds norm_query, and an RMS norm divides out any positive scale.
        let c = cfg();
        let p = ple(&c, |r, col| ((r * 31 + col) % 11) as f32 * 0.1 - 0.5);
        let x = hidden_state(&c);
        let scaled: Vec<f32> = x.iter().map(|v| v * 5.0).collect();
        let (a, b) = (
            forward(&c, &p, &[2, 4, 6], &x, 2, &mut PleConvState::new(&c)),
            forward(&c, &p, &[2, 4, 6], &scaled, 2, &mut PleConvState::new(&c)),
        );
        for (u, v) in a.iter().zip(&b) {
            assert!((u - v).abs() < 1e-5, "{u} != {v}");
        }
    }

    #[test]
    fn forward_handles_the_checkpoint_head_layout() {
        let c = wide_cfg();
        assert_eq!(n_heads(&c), 16);
        let p = ple(&c, |r, col| ((r * 13 + col) % 17) as f32 * 0.05 - 0.4);
        let out = forward(
            &c,
            &p,
            &[1, 2, 3, 4],
            &hidden_state(&c),
            3,
            &mut PleConvState::new(&c),
        );
        assert_eq!(out.len(), c.hc_count * c.hidden);
        assert!(out.iter().any(|v| *v != 0.0));
    }
}
