use super::{DeviceExt, Head, U};
use crate::quant::GgmlType;
use crate::qwen4::{LinearAttn, Qwen4Config};

/// `row · x` with eight independent accumulators so the compiler can keep
/// lanes in flight instead of serialising one `f32` add chain.
fn dot8(row: &[f32], x: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (rv, tail) = row.as_chunks::<8>();
    let (xv, _) = x.as_chunks::<8>();
    for (a, b) in rv.iter().zip(xv) {
        for (o, (av, bv)) in acc.iter_mut().zip(a.iter().zip(b)) {
            *o += av * bv;
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for j in row.len() - tail.len()..row.len() {
        s += row[j] * x[j];
    }
    s
}

/// A sequence owns the history and recurrent buffers. Never share a plan across sessions.
pub(crate) struct Delta {
    plan: Head,
    factors: wgpu::Buffer,
}
impl Delta {
    pub fn bytes(c: &Qwen4Config, w: &LinearAttn) -> Option<usize> {
        let d = c.ssm_state;
        let k = c.ssm_groups;
        let v = c.ssm_dt_rank;
        let t = c.ssm_conv;
        if !d.is_power_of_two()
            || d > 256
            || !(2..=32).contains(&t)
            || !(1..=256).contains(&k)
            || !(1..=256).contains(&v)
            || v * d > 65535
            || c.ssm_inner != v * d
            || c.hidden > 65535
            || !c.eps.is_finite()
            || c.eps <= 0.
        {
            return None;
        }
        let channels = (2 * k + v) * d;
        if (w.qkv_gate.rows(), w.qkv_gate.cols()) != (channels + v * d, c.hidden)
            || (w.out.rows(), w.out.cols()) != (c.hidden, v * d)
            || (w.conv1d.rows(), w.conv1d.cols()) != (channels, t)
            || w.norm.len() != d
            || w.a.len() != v
            || w.dt_bias.len() != v
            || (w.beta_alpha.rows(), w.beta_alpha.cols()) != (2 * v, c.hidden)
        {
            return None;
        }
        let floats =
            3 * c.hidden + channels + 2 * v * d + channels * (2 * t - 1) + d + v * d * d + 2 * v;
        (4 * floats)
            .checked_add(w.qkv_gate.data().len().next_multiple_of(4))?
            .checked_add(w.out.data().len().next_multiple_of(4))
    }
    pub fn new(
        c: &Qwen4Config,
        w: &LinearAttn,
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Self, String> {
        let bytes = Self::bytes(c, w).ok_or("unsupported DeltaNet shape")?;
        let d = c.ssm_state;
        let k = c.ssm_groups;
        let v = c.ssm_dt_rank;
        let t = c.ssm_conv;
        let channels = (2 * k + v) * d;
        let mut first = Head::on(&w.qkv_gate, bytes, dev, queue)?;
        let last = Head::on(&w.out, bytes, dev, queue)?;
        let scope = dev.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let alloc = |n: usize| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                size: (n * 4) as u64,
                usage: U::STORAGE | U::COPY_DST,
                label: None,
                mapped_at_creation: false,
            })
        };
        let mut taps = vec![0.; channels * t];
        for (r, row) in taps.chunks_exact_mut(t).enumerate() {
            w.conv1d.row(r, row);
        }
        taps.extend_from_slice(&w.norm);
        let params = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            contents: bytemuck::cast_slice(&taps),
            usage: U::STORAGE,
            label: None,
        });
        let history = alloc(channels * (t - 1));
        let qkv = alloc(channels);
        let state = alloc(v * d * d);
        let factors = alloc(2 * v);
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(e.to_string());
        }
        let source = format!(
            "const D={d}u; const K={k}u; const V={v}u; const T={t}u; const EPS={:e}f;\n{}",
            c.eps,
            include_str!("../delta.wgsl")
        );
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("DeltaNet"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let buffers = [
            &first.output,
            &params,
            &history,
            &qkv,
            &state,
            &last.input,
            &factors,
        ];
        // Everything the CPU's beta/alpha factors feed is `update` and later;
        // the qkv projection and the causal conv only need the activations and
        // `params`, which is why the factor matvec can be issued after them.
        {
            let mut add = |name: &str, bindings: &[usize], n: usize| {
                let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: None,
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                });
                let entries: Vec<_> = bindings
                    .iter()
                    .map(|&i: &usize| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: buffers[i].as_entire_binding(),
                    })
                    .collect();
                let group = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(name),
                    layout: &pipe.get_bind_group_layout(0),
                    entries: &entries,
                });
                first.chunks.push((pipe, group, n as u32));
            };
            add("conv", &[0, 1, 2, 3], 2 * k + v);
            add("update", &[3, 4, 5, 6], v * d);
            add("gate", &[0, 1, 5], v);
        }
        first.chunks.extend(last.chunks);
        first.output = last.output;
        first.read = last.read;
        Ok(Self {
            plan: first,
            factors,
        })
    }
    /// `2*v` dots of one `beta_alpha` row against `x`.
    ///
    /// An `F32` tensor is read straight out of its bytes and dotted with eight
    /// accumulators, because the generic `Qt::matvec` path routes every type
    /// through `dot_row`'s per-block loop and an `F32` block is a *single*
    /// element: one non-inlined call plus two slice bounds checks per multiply.
    /// At the `2*v x hidden` factor shape that is 20k-165k calls, which is the
    /// whole reason the factor step costs hundreds of microseconds. Anything
    /// unaligned or non-`F32` keeps the generic path.
    fn project_ba(w: &LinearAttn, x: &[f32], ba: &mut [f32]) {
        let t = &w.beta_alpha;
        if t.ty() == GgmlType::F32 && t.cols() == x.len() && t.rows() == ba.len() {
            if let Ok(all) = bytemuck::try_cast_slice::<u8, f32>(t.data()) {
                let cols = t.cols();
                for (r, o) in ba.iter_mut().enumerate() {
                    *o = dot8(&all[r * cols..(r + 1) * cols], x);
                }
                return;
            }
        }
        t.matvec(x, ba);
    }

    /// The beta/alpha factors: one sigmoid-gated scalar per value head each,
    /// computed on the CPU from the layer's `beta_alpha` projection.
    fn factors(w: &LinearAttn, x: &[f32]) -> Vec<f32> {
        let n = w.a.len();
        let mut ba = vec![0.; 2 * n];
        Self::project_ba(w, x, &mut ba);
        for h in 0..n {
            ba[h] = 1. / (1. + (-ba[h]).exp());
            let z = ba[n + h] + w.dt_bias[h];
            ba[n + h] = (w.a[h] * if z > 20. { z } else { z.exp().ln_1p() }).exp();
        }
        ba
    }

    /// Stage one DeltaNet layer: compute the beta/alpha factors on the CPU,
    /// upload them, and submit the whole chain (projection → conv → update →
    /// gate → projection) without waiting for the GPU.
    ///
    /// One submission, one wait: a two-phase split of the same stream
    /// (`run_overlapped`, removed in wave 5) measured no win at the real
    /// `dt_rank` shape — see `overlap_verdict` for the numbers.
    pub fn run_async(&mut self, w: &LinearAttn, x: &[f32]) -> bool {
        let ba = Self::factors(w, x);
        self.plan
            .queue
            .write_buffer(&self.factors, 0, bytemuck::cast_slice(&ba));
        self.plan.run_async(x)
    }

    /// Wait for the layer staged by `run_async` and copy its output out.
    /// A non-finite row is the CPU fallback signal, same as `run`.
    pub fn finish(&mut self, y: &mut [f32]) -> bool {
        self.plan.finish(y) && y.iter().all(|v| v.is_finite())
    }

    pub fn run(&mut self, w: &LinearAttn, x: &[f32]) -> Option<Vec<f32>> {
        if !self.run_async(w, x) {
            return None;
        }
        let mut y = vec![0.; x.len()];
        self.finish(&mut y).then_some(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType::{F32, Q8_0};
    use crate::tensor::Qt;

    fn f32t(rows: usize, cols: usize, data: &[f32]) -> Qt {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        Qt::from_parts(F32, rows, cols, bytes).unwrap()
    }

    /// A well-formed Q8_0 tensor: one constant per-block scale, in-range
    /// quants, so the rows decode to small finite values.
    fn q8(rows: usize, cols: usize, salt: usize) -> Qt {
        let mut bytes = Vec::with_capacity(34 * (cols / 32) * rows);
        let scale = half::f16::from_f32(0.02).to_le_bytes();
        for r in 0..rows {
            for b in 0..cols / 32 {
                bytes.extend_from_slice(&scale);
                for j in 0..32 {
                    bytes.push((((r * 11 + b * 5 + j * 7 + salt) * 37) % 255) as u8);
                }
            }
        }
        Qt::from_parts(Q8_0, rows, cols, bytes).unwrap()
    }

    /// A `hidden`-wide DeltaNet block with `head_dim` wide key/value heads:
    /// the same shape family the deltanet tests drive, scaled up to a real
    /// checkpoint's projection sizes.
    fn fixture(head_dim: usize, k: usize, v: usize, hidden: usize) -> (Qwen4Config, LinearAttn) {
        let cfg = Qwen4Config {
            n_layers: 1,
            hidden,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim,
            value_dim: v * head_dim,
            rope_dim: 2,
            rope_sections: vec![1, 1, 0, 0],
            theta: 10_000.0,
            eps: 1e-6,
            n_experts: 1,
            n_experts_used: 1,
            ffn_expert: 2,
            ffn_shared: 2,
            n_nextn: 0,
            ssm_conv: 4,
            ssm_state: head_dim,
            ssm_groups: k,
            ssm_dt_rank: v,
            ssm_inner: v * head_dim,
            recurrent: vec![true],
            full_attn_interval: 4,
            hc_count: 1,
            hc_lowrank: 2,
            indexer_heads: 1,
            indexer_key_dim: 2,
            indexer_top_k: 2,
            compress_ratios: vec![1],
            ple_layers: vec![],
            ple_ngram: 1,
            ple_heads_per_ngram: 1,
            ple_conv: 1,
            ple_eos: 0,
            ple_embd: 2,
            ctx: 16,
            vocab: 4,
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            ple_layer_multipliers: Vec::new(),
        };
        let channels = (2 * k + v) * head_dim;
        let value_dim = v * head_dim;
        let taps = (0..channels * 4)
            .map(|i| {
                if i % 4 == 3 {
                    0.7
                } else {
                    0.05 * ((i % 5) as f32 - 2.)
                }
            })
            .collect::<Vec<_>>();
        let w = LinearAttn {
            qkv_gate: q8(channels + value_dim, hidden, 7),
            conv1d: f32t(channels, 4, &taps),
            a: (0..v).map(|h| -0.25 * (h % 4 + 1) as f32).collect(),
            beta_alpha: f32t(
                2 * v,
                hidden,
                &(0..2 * v * hidden)
                    .map(|i| (((i * 17) % 29) as f32 - 14.) / 64.)
                    .collect::<Vec<_>>(),
            ),
            dt_bias: (0..v).map(|h| 0.5 - 0.1 * (h % 5) as f32).collect(),
            norm: (0..head_dim).map(|i| 0.5 + 0.01 * i as f32).collect(),
            out: q8(hidden, value_dim, 3),
        };
        (cfg, w)
    }

    fn input(hidden: usize, salt: usize) -> Vec<f32> {
        (0..hidden)
            .map(|i| (((i * (salt + 3) % 31) as f32) - 15.) / 32.)
            .collect()
    }

    fn median(mut v: Vec<u128>) -> u128 {
        v.sort_unstable();
        v[v.len() / 2]
    }

    /// The pre-wave-4 factor path, kept only so the bench can price the change:
    /// everything through `Qt::matvec`.
    fn factors_scalar(w: &LinearAttn, x: &[f32]) -> Vec<f32> {
        let n = w.a.len();
        let mut ba = vec![0.; 2 * n];
        w.beta_alpha.matvec(x, &mut ba);
        for h in 0..n {
            ba[h] = 1. / (1. + (-ba[h]).exp());
            let z = ba[n + h] + w.dt_bias[h];
            ba[n + h] = (w.a[h] * if z > 20. { z } else { z.exp().ln_1p() }).exp();
        }
        ba
    }

    /// Why the two-phase submission is gone, in numbers.
    ///
    /// Wave 3 split the layer's single command stream into prefix (projection →
    /// conv) and rest (update → gate → out) so the CPU factor matvec could run
    /// under phase 1. Wave 4 showed the split itself was never the problem: the
    /// F32 beta/alpha dot cost 930 us at v=32. Wave 5 re-ran the split after
    /// that fix (20 us) on the same laptop, median of 100:
    ///
    /// | shape | `run()` | `run_overlapped` | difference |
    /// |---|---|---|---|
    /// | v=4, hidden 2560 (the real `dt_rank`) | 103.0 us | 113.0 us | **+9.7%** |
    /// | v=32, hidden 2560 (fixture only) | 295.6 us | 254.1 us | -14.0% |
    ///
    /// At the real shape the hideable window is the 2.1 us factor step against a
    /// 67 us phase 1, while the second submit costs 7-10 us and the phase-2 wait
    /// grows: nothing left to hide, one submit to pay for. The v=32 win is a
    /// shape the checkpoint does not have. So `run_overlapped`, `stage_prefix`,
    /// `run_rest` and the `pending_from` bookkeeping were removed; `run` (one
    /// submit, one wait) and `run_async`/`finish` stay.
    #[test]
    #[ignore = "requires Vulkan hardware"]
    fn overlap_verdict() {
        use std::time::Instant;
        let (dev, queue) = crate::gpu::open().unwrap();
        let iters = 100;
        let us = |ns: u128| ns as f64 / 1e3;
        for (head_dim, k, v, hidden, name) in [
            (128, 2, 4, 2560, "real dt_rank v=4"),
            (128, 2, 4, 4096, "wide hidden"),
            (
                128,
                2,
                32,
                2560,
                "factor-heavy v=32 (absent from the checkpoint)",
            ),
        ] {
            let (c, w) = fixture(head_dim, k, v, hidden);
            let mut d = Delta::new(&c, &w, &dev, &queue).unwrap();
            let x = input(hidden, 1);
            let mut y = vec![0.; hidden];
            for _ in 0..10 {
                assert!(d.run(&w, &x).is_some());
            }
            // One variant per pass: interleaving them lets the previous
            // variant's CPU colour the next one's timing.
            let mut run = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t = Instant::now();
                assert!(d.run(&w, &x).is_some());
                run.push(t.elapsed().as_nanos());
            }
            let mut split = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t = Instant::now();
                assert!(d.run_async(&w, &x));
                assert!(d.finish(&mut y));
                split.push(t.elapsed().as_nanos());
            }
            let (mut fast, mut slow) = (Vec::with_capacity(iters), Vec::with_capacity(iters));
            for _ in 0..iters {
                let t = Instant::now();
                std::hint::black_box(Delta::factors(&w, &x));
                fast.push(t.elapsed().as_nanos());
                let t = Instant::now();
                std::hint::black_box(factors_scalar(&w, &x));
                slow.push(t.elapsed().as_nanos());
            }
            println!(
                "\n== {name}: head_dim {head_dim}, k {k}, v {v}, hidden {hidden}; \
                 median of {iters} =="
            );
            println!(
                "  run()            {:7.1} us   one submit, one wait",
                us(median(run))
            );
            println!(
                "  run_async+finish {:7.1} us   same stream, wait deferred",
                us(median(split))
            );
            println!("  factors (fast)   {:7.1} us", us(median(fast)));
            println!("  factors (scalar) {:7.1} us", us(median(slow)));
        }
    }
}
