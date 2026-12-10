//! Speculative decoding: drafting with the MTP head and verifying with the model.
//!
//! This module is the pure decision logic only: given the draft tokens and the
//! target model's greedy choices, decide how many draft tokens to accept. No
//! sampling, no model wiring.

/// How many draft tokens greedy verification accepts.
///
/// A draft token `i` is accepted iff `draft[i] == target_argmax[i]`; the scan
/// stops at the first mismatch, since after a rejection the target's own token
/// replaces the rest of the draft.
///
/// Length mismatch is clamped, not an error: only the first
/// `min(draft.len(), target_argmax.len())` positions are compared. A draft
/// longer than the target output can never accept more than the target
/// produced; a target longer than the draft can never accept more than was
/// drafted.
pub fn verify_greedy(draft: &[u32], target_argmax: &[u32]) -> usize {
    draft
        .iter()
        .zip(target_argmax.iter())
        .take_while(|(d, t)| d == t)
        .count()
}

/// Running acceptance statistics for speculative decoding.
///
/// `accepted` counts draft tokens the target model kept, `drafted` counts
/// tokens the draft head proposed. The acceptance rate is
/// `accepted / drafted` over everything recorded so far; with nothing drafted
/// it is defined as `0.0`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AcceptStats {
    accepted: usize,
    drafted: usize,
}

impl AcceptStats {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one verification round: `accepted` of `drafted` draft tokens kept.
    ///
    /// `accepted` is expected to be at most `drafted` (invariant checked in
    /// debug builds only).
    pub fn record(&mut self, accepted: usize, drafted: usize) {
        debug_assert!(
            accepted <= drafted,
            "accepted {accepted} exceeds drafted {drafted}"
        );
        self.accepted += accepted;
        self.drafted += drafted;
    }

    /// Total draft tokens accepted so far.
    pub fn accepted(&self) -> usize {
        self.accepted
    }

    /// Total draft tokens proposed so far.
    pub fn drafted(&self) -> usize {
        self.drafted
    }

    /// Running acceptance rate in `[0.0, 1.0]`; `0.0` before anything is drafted.
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_all_when_draft_matches_target() {
        assert_eq!(verify_greedy(&[1, 2, 3], &[1, 2, 3]), 3);
    }

    #[test]
    fn accepts_none_when_first_token_differs() {
        assert_eq!(verify_greedy(&[5, 6, 7], &[1, 2, 3]), 0);
    }

    #[test]
    fn stops_at_the_first_mismatch() {
        // Later positions match, but they are not reached after a rejection.
        assert_eq!(verify_greedy(&[1, 2, 9, 4], &[1, 2, 3, 4]), 2);
    }

    #[test]
    fn draft_longer_than_target_is_clamped() {
        // Documented behavior: clamp to the shorter length, never error.
        assert_eq!(verify_greedy(&[1, 2, 3, 4], &[1, 2]), 2);
        assert_eq!(verify_greedy(&[1, 2, 3, 4], &[1, 9]), 1);
    }

    #[test]
    fn target_longer_than_draft_accepts_at_most_the_draft() {
        assert_eq!(verify_greedy(&[1, 2], &[1, 2, 3, 4]), 2);
    }

    #[test]
    fn empty_inputs_accept_nothing() {
        assert_eq!(verify_greedy(&[], &[]), 0);
        assert_eq!(verify_greedy(&[], &[1, 2]), 0);
        assert_eq!(verify_greedy(&[1, 2], &[]), 0);
    }

    #[test]
    fn fresh_stats_have_zero_rate() {
        let stats = AcceptStats::new();
        assert_eq!(stats.accepted(), 0);
        assert_eq!(stats.drafted(), 0);
        assert_eq!(stats.acceptance_rate(), 0.0);
    }

    #[test]
    fn acceptance_rate_is_accepted_over_drafted() {
        let mut stats = AcceptStats::new();
        stats.record(3, 4);
        assert!((stats.acceptance_rate() - 0.75).abs() < 1e-12);

        stats.record(1, 2);
        assert_eq!(stats.accepted(), 4);
        assert_eq!(stats.drafted(), 6);
        assert!((stats.acceptance_rate() - 4.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn acceptance_rate_saturates_at_full_acceptance() {
        let mut stats = AcceptStats::new();
        stats.record(5, 5);
        assert_eq!(stats.acceptance_rate(), 1.0);
    }

    #[test]
    fn recording_zero_drafted_keeps_rate_defined() {
        let mut stats = AcceptStats::new();
        stats.record(0, 0);
        assert_eq!(stats.drafted(), 0);
        assert_eq!(stats.acceptance_rate(), 0.0);
    }
}
