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
        Rope { theta: 10_000.0, n_rot: 4 }.apply(&mut x, 1, 4, 1);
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
        Rope { theta: 10_000.0, n_rot: 4 }.apply(&mut x, 1, 4, 0);
        for i in 0..4 {
            close(x[i], orig[i]);
        }
    }

    #[test]
    fn rope_leaves_unrotated_tail_alone() {
        let mut x = [1.0, 0.0, 5.0, 6.0];
        Rope { theta: 10_000.0, n_rot: 2 }.apply(&mut x, 1, 4, 1);
        assert_eq!(x[2], 5.0);
        assert_eq!(x[3], 6.0);
    }
}
