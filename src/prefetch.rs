//! Prefetch prediction: which experts is the next token likely to touch?
//!
//! [`Prefetcher`] keeps one exponential moving average (EMA) per
//! `(layer, expert)` pair, fed by the router's top-k on every token. Ranking
//! the averages gives the experts worth prefetching when the budget is
//! smaller than the expert count.
//!
//! Halflife: an expert's accumulated evidence in a layer halves every
//! [`HALFLIFE_TOKENS`] tokens. Each token produces exactly one record per
//! layer, so `record` scales only that layer's row by
//! `0.5^(1 / HALFLIFE_TOKENS)` before adding the new picks. Other layers are
//! untouched: a record for layer 3 must not age layer 4's history, otherwise
//! the effective halflife would shrink by the layer count.

/// Tokens after which an expert's accumulated evidence loses half its weight.
pub const HALFLIFE_TOKENS: f32 = 512.0;

/// Learned expert affinity per `(layer, expert)`, as EMA scores.
#[derive(Debug, Clone)]
pub struct Prefetcher {
    n_layers: usize,
    n_experts: usize,
    /// Row-major `(layer, expert)` scores, `n_experts` per layer.
    scores: Vec<f32>,
    /// Decay applied to a layer's row on every record, from [`HALFLIFE_TOKENS`].
    per_record_decay: f32,
}

impl Prefetcher {
    /// A predictor with no history: every expert scores zero.
    pub fn new(n_layers: usize, n_experts: usize) -> Self {
        Self {
            n_layers,
            n_experts,
            scores: vec![0.0; n_layers * n_experts],
            per_record_decay: 0.5f32.powf(1.0 / HALFLIFE_TOKENS),
        }
    }

    /// Fold one token's router top-k for `layer` into the averages.
    ///
    /// Out-of-range layers and expert ids are ignored, so a caller can pass
    /// router output without sanitizing it first.
    pub fn record(&mut self, layer: usize, picked: &[usize]) {
        if layer >= self.n_layers {
            return;
        }
        let decay = self.per_record_decay;
        let row = &mut self.scores[layer * self.n_experts..(layer + 1) * self.n_experts];
        for s in row.iter_mut() {
            *s *= decay;
        }
        for &e in picked {
            if e < self.n_experts {
                row[e] += 1.0;
            }
        }
    }

    /// The `n` highest-scoring experts of `layer`, best first, ties by lower id.
    ///
    /// `n` is clamped to the expert count; an unknown layer ranks nothing.
    pub fn rank(&mut self, layer: usize, n: usize) -> Vec<usize> {
        if layer >= self.n_layers || n == 0 {
            return Vec::new();
        }
        let row = &self.scores[layer * self.n_experts..(layer + 1) * self.n_experts];
        let mut order: Vec<usize> = (0..self.n_experts).collect();
        order.sort_unstable_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        order.truncate(n.min(self.n_experts));
        order
    }

    /// Multiply every score by `factor`, forgetting old activity.
    ///
    /// `record` already applies the halflife decay to the layer it touches;
    /// this is the bulk version, for context switches or a caller-tuned rate.
    /// The factor is clamped to `0.0..=1.0` (a NaN factor forgets everything)
    /// so scores can never be poisoned into NaN or infinity.
    pub fn decay(&mut self, factor: f32) {
        let factor = if factor.is_nan() {
            0.0
        } else {
            factor.clamp(0.0, 1.0)
        };
        for s in &mut self.scores {
            *s *= factor;
        }
    }

    /// The learned score of one `(layer, expert)` pair, if both are in range.
    pub fn score(&self, layer: usize, expert: usize) -> Option<f32> {
        if layer >= self.n_layers || expert >= self.n_experts {
            return None;
        }
        Some(self.scores[layer * self.n_experts + expert])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_start_ranks_low_ids_ascending() {
        let mut p = Prefetcher::new(2, 8);
        assert_eq!(p.rank(0, 4), vec![0, 1, 2, 3]);
        assert_eq!(p.rank(1, 8), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn rank_is_clamped_to_the_expert_count() {
        let mut p = Prefetcher::new(1, 4);
        assert_eq!(p.rank(0, 100).len(), 4);
        assert!(p.rank(0, 0).is_empty());
        assert!(p.rank(5, 2).is_empty(), "unknown layer ranks nothing");
    }

    #[test]
    fn recording_raises_rank() {
        let mut p = Prefetcher::new(1, 8);
        for _ in 0..16 {
            p.record(0, &[5, 2]);
        }
        // Equal scores tie-break by lower id.
        assert_eq!(p.rank(0, 2), vec![2, 5]);
        assert!(p.score(0, 2).unwrap() > p.score(0, 0).unwrap());
    }

    #[test]
    fn layers_are_independent() {
        let mut p = Prefetcher::new(2, 6);
        for _ in 0..8 {
            p.record(0, &[4]);
            p.record(1, &[1]);
        }
        assert_eq!(p.rank(0, 1), vec![4]);
        assert_eq!(p.rank(1, 1), vec![1]);
    }

    #[test]
    fn recent_picks_dominate_older_ones() {
        let mut p = Prefetcher::new(1, 4);
        for _ in 0..8 {
            p.record(0, &[3]);
        }
        for _ in 0..16 {
            p.record(0, &[1]);
        }
        assert_eq!(p.rank(0, 1), vec![1]);
    }

    #[test]
    fn decay_forgets_old_picks() {
        let mut p = Prefetcher::new(1, 8);
        for _ in 0..32 {
            p.record(0, &[6]);
        }
        assert_eq!(p.rank(0, 1), vec![6]);
        p.decay(0.0);
        assert_eq!(p.rank(0, 1), vec![0]);
        assert_eq!(p.score(0, 6), Some(0.0));
    }

    #[test]
    fn scores_stay_finite() {
        let mut p = Prefetcher::new(2, 4);
        for i in 0..10_000 {
            p.record(i % 2, &[i % 4, (i + 1) % 4]);
        }
        for layer in 0..2 {
            for e in 0..4 {
                assert!(p.score(layer, e).unwrap().is_finite());
            }
        }
        // A hostile factor must not poison the table.
        p.decay(f32::NAN);
        for layer in 0..2 {
            for e in 0..4 {
                assert!(p.score(layer, e).unwrap().is_finite());
            }
        }
    }

    #[test]
    fn invalid_inputs_are_ignored() {
        let mut p = Prefetcher::new(1, 3);
        p.record(9, &[0]); // unknown layer
        p.record(0, &[7]); // unknown expert
        assert_eq!(p.score(0, 0), Some(0.0));
        assert_eq!(p.score(0, 7), None);
        assert_eq!(p.rank(0, 3), vec![0, 1, 2]);
    }
}
