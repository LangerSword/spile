//! Small numeric primitives: norms, rotary positions, activations.

/// Root-mean-square layer norm: `out = x / rms(x) * w`, with `rms = sqrt(mean(x^2) + eps)`.
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    assert_eq!(x.len(), w.len());
    assert_eq!(x.len(), out.len());
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * w[i];
    }
}

/// SiLU: `x * sigmoid(x)`.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Softmax in place, shifted by the maximum so large logits cannot overflow.
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// Rotary position embedding over adjacent pairs of each head.
#[derive(Debug, Clone, Copy)]
pub struct Rope {
    pub theta: f32,
    /// How many values of each head are rotated (the rest pass through).
    pub n_rot: usize,
}

/// Deterministic pseudo-random source (xorshift64*), so a seed repeats a run.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// Uniform in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Sampling parameters. `temp` 0 means greedy.
#[derive(Debug, Clone, Copy)]
pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
        }
    }
}

/// Pick a token from `logits` (values are left untouched).
pub fn sample(logits: &[f32], s: &Sampler, rng: &mut Rng) -> usize {
    if s.temp <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .fold(0, |best, (i, &v)| if v > logits[best] { i } else { best });
    }
    let mut scaled: Vec<f32> = logits.iter().map(|v| v / s.temp).collect();
    if s.top_k > 0 && s.top_k < scaled.len() {
        let mut order: Vec<usize> = (0..scaled.len()).collect();
        order.sort_unstable_by(|&a, &b| scaled[b].total_cmp(&scaled[a]));
        let cutoff = scaled[order[s.top_k - 1]];
        for v in scaled.iter_mut() {
            if *v < cutoff {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    softmax(&mut scaled);
    if s.top_p < 1.0 {
        // Keep the smallest set of most likely tokens whose mass reaches top_p.
        let mut order: Vec<usize> = (0..scaled.len()).collect();
        order.sort_unstable_by(|&a, &b| scaled[b].total_cmp(&scaled[a]));
        let mut mass = 0.0;
        let mut keep = order.len();
        for (rank, &i) in order.iter().enumerate() {
            mass += scaled[i];
            if mass >= s.top_p {
                keep = rank + 1;
                break;
            }
        }
        let kept: std::collections::HashSet<usize> = order[..keep].iter().copied().collect();
        for (i, v) in scaled.iter_mut().enumerate() {
            if !kept.contains(&i) {
                *v = 0.0;
            }
        }
        let sum: f32 = scaled.iter().sum();
        for v in scaled.iter_mut() {
            *v /= sum;
        }
    }
    let mut r = rng.next_f32();
    for (i, &p) in scaled.iter().enumerate() {
        if r < p {
            return i;
        }
        r -= p;
    }
    // Rounding can leave r just past the last mass: take the most likely token.
    scaled
        .iter()
        .enumerate()
        .fold(0, |best, (i, &v)| if v > scaled[best] { i } else { best })
}

impl Rope {
    /// Rotate `n_heads` heads of `head_dim` starting at `pos`.
    pub fn apply(&self, x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize) {
        let n_rot = self.n_rot.min(head_dim) & !1; // whole pairs only
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in (0..n_rot).step_by(2) {
                let freq = 1.0 / self.theta.powf(i as f32 / n_rot as f32);
                let angle = pos as f32 * freq;
                let (s, c) = angle.sin_cos();
                let (x0, x1) = (x[base + i], x[base + i + 1]);
                x[base + i] = x0 * c - x1 * s;
                x[base + i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-5, "{a} != {b}");
    }

    #[test]
    fn rmsnorm_scales_by_root_mean_square() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let w = [1.0, 2.0, 1.0, 0.5];
        let mut out = [0.0; 4];
        rmsnorm(&x, &w, 0.0, &mut out);
        // rms = sqrt((1+4+9+16)/4) = sqrt(7.5)
        let rms = 7.5f32.sqrt();
        for i in 0..4 {
            close(out[i], x[i] / rms * w[i]);
        }
    }

    #[test]
    fn rmsnorm_eps_guards_a_zero_vector() {
        let x = [0.0; 4];
        let w = [1.0; 4];
        let mut out = [1.0; 4];
        rmsnorm(&x, &w, 1e-6, &mut out);
        for v in out {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn silu_is_x_times_sigmoid() {
        close(silu(0.0), 0.0);
        close(silu(1.0), 1.0 / (1.0 + (-1.0f32).exp()));
        close(silu(-2.0), -2.0 / (1.0 + 2.0f32.exp()));
    }

    #[test]
    fn softmax_is_normalized_and_shift_invariant() {
        let mut a = [1.0, 2.0, 3.0];
        softmax(&mut a);
        close(a.iter().sum(), 1.0);
        close(a[1] / a[0], 1.0f32.exp());
        close(a[2] / a[0], 2.0f32.exp());
        // large inputs must not overflow
        let mut b = [1000.0, 1001.0];
        softmax(&mut b);
        close(b.iter().sum(), 1.0);
    }

    #[test]
    fn rope_rotates_adjacent_pairs_by_position() {
        let mut x = [1.0, 0.0, 1.0, 0.0];
        Rope {
            theta: 10_000.0,
            n_rot: 4,
        }
        .apply(&mut x, 1, 4, 1);
        close(x[0], 1.0f32.cos());
        close(x[1], 1.0f32.sin());
        // second pair: angle = pos * theta^(-2/4) = 0.01
        close(x[2], 0.01f32.cos());
        close(x[3], 0.01f32.sin());
    }

    #[test]
    fn rope_at_position_zero_is_identity() {
        let mut x = [0.7, -0.3, 0.2, 0.9];
        let orig = x;
        Rope {
            theta: 10_000.0,
            n_rot: 4,
        }
        .apply(&mut x, 1, 4, 0);
        for i in 0..4 {
            close(x[i], orig[i]);
        }
    }

    #[test]
    fn rope_leaves_unrotated_tail_alone() {
        let mut x = [1.0, 0.0, 5.0, 6.0];
        Rope {
            theta: 10_000.0,
            n_rot: 2,
        }
        .apply(&mut x, 1, 4, 1);
        assert_eq!(x[2], 5.0);
        assert_eq!(x[3], 6.0);
    }

    #[test]
    fn greedy_sampling_is_argmax() {
        let logits = [0.1, 0.9, 0.3];
        let mut rng = Rng::new(7);
        for _ in 0..10 {
            assert_eq!(sample(&logits, &Sampler::default(), &mut rng), 1);
        }
    }

    #[test]
    fn top_k_one_is_argmax_even_with_temperature() {
        let logits = [0.1, 0.9, 0.3];
        let mut rng = Rng::new(7);
        let s = Sampler {
            temp: 1.0,
            top_k: 1,
            top_p: 1.0,
        };
        for _ in 0..10 {
            assert_eq!(sample(&logits, &s, &mut rng), 1);
        }
    }

    #[test]
    fn sampling_is_deterministic_for_a_seed() {
        let logits = [0.2, 0.5, 0.25, 0.05];
        let s = Sampler {
            temp: 0.8,
            top_k: 0,
            top_p: 1.0,
        };
        let run = |seed| {
            let mut rng = Rng::new(seed);
            (0..20)
                .map(|_| sample(&logits, &s, &mut rng))
                .collect::<Vec<_>>()
        };
        assert_eq!(run(42), run(42));
        assert_ne!(run(42), run(43));
    }

    #[test]
    fn top_p_keeps_only_the_likely_mass() {
        // 0.9 dominates: with top_p 0.5 only it can be drawn.
        let logits = [10.0, 0.0, 0.0];
        let s = Sampler {
            temp: 1.0,
            top_k: 0,
            top_p: 0.5,
        };
        let mut rng = Rng::new(3);
        for _ in 0..20 {
            assert_eq!(sample(&logits, &s, &mut rng), 0);
        }
    }

    #[test]
    fn rng_stays_in_the_unit_interval() {
        let mut rng = Rng::new(1);
        for _ in 0..1000 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v), "{v}");
        }
    }
}
