//! The routed-expert MoE and its always-on shared expert.

use crate::ops::{silu, softmax};
use crate::qwen4::{Moe, Qwen4Config};

/// `1 / (1 + e^-x)`.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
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

/// One token through the MoE: the routed experts plus the gated shared expert.
pub fn forward(cfg: &Qwen4Config, w: &Moe, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; cfg.hidden];
    let mut down = vec![0.0f32; cfg.hidden];

    // Each picked expert runs its own SwiGLU over a row window of the stacked
    // tensors: expert e owns rows e * ffn_expert of gate/up, e * hidden of down.
    let mut gate = vec![0.0f32; cfg.ffn_expert];
    let mut up = vec![0.0f32; cfg.ffn_expert];
    for (e, weight) in route(cfg, w, x) {
        w.gate_exps.matvec_rows(e * cfg.ffn_expert, x, &mut gate);
        w.up_exps.matvec_rows(e * cfg.ffn_expert, x, &mut up);
        for (g, u) in gate.iter_mut().zip(up.iter()) {
            *g = silu(*g) * u;
        }
        w.down_exps.matvec_rows(e * cfg.hidden, &gate, &mut down);
        for (o, d) in out.iter_mut().zip(down.iter()) {
            *o += weight * d;
        }
    }

    // The shared expert is always on; its own router is a projection to one
    // value, squashed by a sigmoid and used to scale the branch.
    let mut gate = vec![0.0f32; cfg.ffn_shared];
    let mut up = vec![0.0f32; cfg.ffn_shared];
    w.gate_sh.matvec(x, &mut gate);
    w.up_sh.matvec(x, &mut up);
    for (g, u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
    w.down_sh.matvec(&gate, &mut down);
    let gate_val: f32 = w.gate_inp_shexp.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    let scale = sigmoid(gate_val);
    for (o, d) in out.iter_mut().zip(down.iter()) {
        *o += scale * d;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use crate::tensor::Qt;

    /// A full config with only the dimensions the MoE reads set to something.
    fn cfg(hidden: usize, n_experts: usize, n_used: usize, ffn_expert: usize, ffn_shared: usize) -> Qwen4Config {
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
            ple_embd: 0,
            ctx: 8,
            vocab: 8,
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

    fn close(out: &[f32], expect: &[f32]) {
        assert_eq!(out.len(), expect.len());
        for (o, e) in out.iter().zip(expect) {
            assert!((o - e).abs() < 1e-6, "{o} != {e}");
        }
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
            gate_sh: qt(3, 4, &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            up_sh: qt(3, 4, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            down_sh: qt(4, 3, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        };
        let out = forward(&c, &w, &x);
        // Routed (weight 1) plus 0.5 * shared, added on top.
        let routed = [silu(0.5) * 0.75, silu(-0.25), 0.0, 0.0];
        let shared = [silu(0.5), silu(-0.25), silu(0.75), 0.0];
        let expect: Vec<f32> = routed.iter().zip(shared).map(|(r, s)| r + 0.5 * s).collect();
        close(&out, &expect);
    }
}
