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
    /// How many of `plan`'s chunks can run before the CPU factors land: the
    /// qkv projection chunks plus `conv`. `update` is the first kernel that
    /// reads `factors`, so phase 2 starts there.
    split: usize,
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
        // Everything the CPU's beta/alpha factors do not feed is in the first
        // phase: the qkv projection and the causal conv, which only need the
        // activations and `params`. `update` is the first kernel that reads
        // `factors`, so the split point sits between `conv` and `update`.
        let proj = first.chunks.len();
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
        let split = proj + 1;
        first.chunks.extend(last.chunks);
        first.output = last.output;
        first.read = last.read;
        Ok(Self {
            plan: first,
            factors,
            split,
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
    /// The CPU-side factor matvec is the part that can run against the *next*
    /// layer's needs while this layer's kernels are in flight; the wait is
    /// deferred to `finish`, at the point the caller consumes the output.
    pub fn run_async(&mut self, w: &LinearAttn, x: &[f32]) -> bool {
        let ba = Self::factors(w, x);
        self.plan
            .queue
            .write_buffer(&self.factors, 0, bytemuck::cast_slice(&ba));
        self.plan.run_async(x)
    }

    /// `run_async` with the GPU work that does not need the factors moved ahead
    /// of them: phase 1 (qkv projection → conv) is submitted, then the CPU
    /// computes the beta/alpha factors and uploads them, then phase 2 (update →
    /// gate → output projection) is submitted and polled.
    ///
    /// The factor upload is a queue write issued between the two submissions,
    /// so it is ordered after phase 1 and before phase 2 without any extra
    /// synchronisation. Whether this actually hides the CPU time depends on
    /// phase 1 being long enough to cover it; the `overlapped_latency` bench
    /// measures the answer rather than assuming it.
    ///
    /// Results are bit-identical to `run`: same command stream, same order,
    /// only the submission is split. A half-submitted plan is drained by the
    /// next staging, so a failure here cannot poison the sequence.
    #[allow(dead_code)] // opt-in for callers; the shipped path still calls `run`
    pub fn run_overlapped(&mut self, w: &LinearAttn, x: &[f32]) -> Option<Vec<f32>> {
        if !self.plan.stage_prefix(x, self.split) {
            return None;
        }
        let ba = Self::factors(w, x);
        self.plan
            .queue
            .write_buffer(&self.factors, 0, bytemuck::cast_slice(&ba));
        if !self.plan.run_rest() {
            return None;
        }
        let mut y = vec![0.; x.len()];
        self.finish(&mut y).then_some(y)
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

    /// The overlapped path must reproduce `run` exactly: same kernels, same
    /// order, only the submission split and the wait moved.
    #[test]
    #[ignore = "requires Vulkan hardware"]
    fn overlapped_matches_run() {
        let (dev, queue) = crate::gpu::open().unwrap();
        let (c, w) = fixture(128, 2, 4, 2560);
        let mut a = Delta::new(&c, &w, &dev, &queue).unwrap();
        let mut b = Delta::new(&c, &w, &dev, &queue).unwrap();
        for salt in 0..8 {
            let x = input(c.hidden, salt);
            let want = a.run(&w, &x).unwrap();
            let got = b.run_overlapped(&w, &x).unwrap();
            assert_eq!(want.len(), got.len());
            for (i, (l, r)) in want.iter().zip(&got).enumerate() {
                assert!(
                    (l - r).abs() < 1e-6,
                    "token {salt} row {i}: overlapped {r} vs run {l}"
                );
            }
            assert!(got.iter().all(|v| v.is_finite()));
        }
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

    /// Which hypothesis explains the additive `run_overlapped ≈ split + cpu`?
    ///
    /// Per variant, median of 100: total wall time and the `finish` poll wait.
    /// The poll wait is the honest overlap observable — it is the only place a
    /// GPU already busy under the CPU matvec can show up as less waiting.
    ///
    /// - (a) `write_buffer` stalls behind prior GPU work → `upload only` would
    ///   be tens of microseconds, not one.
    /// - (b) the CPU matvec blocks on the GPU → `matvec busy` >> `matvec idle`.
    /// - (c) submit flushes/waits → `stage only` would cost a phase-1's worth of
    ///   GPU time and `poll(stage)` would add nothing.
    /// - (d) the CPU factor time is simply on the critical path and larger than
    ///   the phase-1 GPU work → `poll(run) - poll(ovl) ≈ gpu1 << cpu factors`.
    #[test]
    #[ignore = "requires Vulkan hardware"]
    fn overlap_discriminate() {
        use std::time::Instant;
        let (dev, queue) = crate::gpu::open().unwrap();
        let iters = 100;
        let us = |ns: u128| ns as f64 / 1e3;
        for (v, hidden, name) in [
            (32usize, 2560usize, "factor-heavy v=32"),
            (4usize, 2560usize, "real dt_rank v=4"),
        ] {
            let (c, w) = fixture(128, 2, v, hidden);
            let mut d = Delta::new(&c, &w, &dev, &queue).unwrap();
            let x = input(hidden, 1);
            let mut y = vec![0.; hidden];
            let mut ba = vec![0.; 2 * v];
            w.beta_alpha.matvec(&x, &mut ba);
            for _ in 0..10 {
                assert!(d.run(&w, &x).is_some());
                assert!(d.run_overlapped(&w, &x).is_some());
                assert!(d.plan.stage_prefix(&x, d.split) && d.plan.run_rest());
                assert!(d.finish(&mut y));
            }
            // One variant, `iters` samples: (total wall, finish poll wait).
            // The poll wait is the only honest overlap observable — it is where
            // a phase 1 already running under the CPU matvec shows up as less
            // waiting at the end.
            fn bench(iters: usize, f: &mut dyn FnMut() -> (u128, u128)) -> (u128, u128) {
                let mut t = Vec::with_capacity(iters);
                let mut p = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let (a, b) = f();
                    t.push(a);
                    p.push(b);
                }
                (median(t), median(p))
            }
            let run = bench(iters, &mut || {
                d.plan.split.reset();
                let t = Instant::now();
                assert!(d.run(&w, &x).is_some());
                (t.elapsed().as_nanos(), d.plan.split.poll_ns)
            });
            // The shipped path with the old, generic factor matvec.
            let run_scalar = bench(iters, &mut || {
                d.plan.split.reset();
                let t = Instant::now();
                let ba = factors_scalar(&w, &x);
                d.plan
                    .queue
                    .write_buffer(&d.factors, 0, bytemuck::cast_slice(&ba));
                assert!(d.plan.run_async(&x));
                assert!(d.finish(&mut y));
                (t.elapsed().as_nanos(), d.plan.split.poll_ns)
            });
            // The two-submit machinery with no CPU work between the submits:
            // how much GPU time is there to hide at all.
            let nocpu = bench(iters, &mut || {
                d.plan.split.reset();
                let t = Instant::now();
                assert!(d.plan.stage_prefix(&x, d.split) && d.plan.run_rest());
                assert!(d.finish(&mut y));
                (t.elapsed().as_nanos(), d.plan.split.poll_ns)
            });
            // The overlapped path, old factors (same CPU work as run_scalar).
            let ovl_scalar = bench(iters, &mut || {
                d.plan.split.reset();
                let t = Instant::now();
                assert!(d.plan.stage_prefix(&x, d.split));
                let ba = factors_scalar(&w, &x);
                d.plan
                    .queue
                    .write_buffer(&d.factors, 0, bytemuck::cast_slice(&ba));
                assert!(d.plan.run_rest());
                assert!(d.finish(&mut y));
                (t.elapsed().as_nanos(), d.plan.split.poll_ns)
            });
            let ovl = bench(iters, &mut || {
                d.plan.split.reset();
                let t = Instant::now();
                assert!(d.run_overlapped(&w, &x).is_some());
                (t.elapsed().as_nanos(), d.plan.split.poll_ns)
            });
            // (c) Does `submit` block until the GPU drains? Then phase 1's own
            // call already costs its GPU time and the poll adds nothing.
            let stage_only = bench(iters, &mut || {
                let t = Instant::now();
                assert!(d.plan.stage_prefix(&x, d.split));
                let e = t.elapsed().as_nanos();
                assert!(d.plan.run_rest());
                assert!(d.finish(&mut y));
                (e, 0)
            });
            // Phase 1's GPU time, measured by waiting for just that submit.
            let gpu1 = bench(iters, &mut || {
                assert!(d.plan.stage_prefix(&x, d.split));
                let t = Instant::now();
                let _ = d.plan.device.poll(wgpu::PollType::wait_indefinitely());
                let e = t.elapsed().as_nanos();
                assert!(d.plan.run_rest());
                assert!(d.finish(&mut y));
                (e, e)
            });
            // (a) The factors `write_buffer` issued while phase 1 is in flight:
            // a synchronous staging copy behind GPU work would show up here.
            let upload = bench(iters, &mut || {
                assert!(d.plan.stage_prefix(&x, d.split));
                let t = Instant::now();
                d.plan
                    .queue
                    .write_buffer(&d.factors, 0, bytemuck::cast_slice(&ba));
                let e = t.elapsed().as_nanos();
                assert!(d.plan.run_rest());
                assert!(d.finish(&mut y));
                (e, 0)
            });
            // (b) The matvec with the GPU idle, and with phase 1 in flight.
            let mv_idle = bench(iters, &mut || {
                let t = Instant::now();
                let ba = factors_scalar(&w, &x);
                std::hint::black_box(ba);
                (t.elapsed().as_nanos(), 0)
            });
            let mv_busy = bench(iters, &mut || {
                assert!(d.plan.stage_prefix(&x, d.split));
                let t = Instant::now();
                let ba = factors_scalar(&w, &x);
                std::hint::black_box(ba);
                let e = t.elapsed().as_nanos();
                assert!(d.plan.run_rest());
                assert!(d.finish(&mut y));
                (e, 0)
            });
            let fast = bench(iters, &mut || {
                let t = Instant::now();
                let ba = Delta::factors(&w, &x);
                std::hint::black_box(ba);
                (t.elapsed().as_nanos(), 0)
            });

            println!(
                "\n== {name}: head_dim 128, k 2, v {v}, hidden {hidden}; median of {iters} =="
            );
            let row = |label: &str, (t, p): (u128, u128)| {
                println!(
                    "  {label:<18}{:8.1} us   finish poll {:7.1} us",
                    us(t),
                    us(p)
                )
            };
            row("run()", run);
            row("run(), scalar ba", run_scalar);
            row("split, no cpu", nocpu);
            row("overlapped", ovl);
            row("ovl, scalar ba", ovl_scalar);
            row("stage only", stage_only);
            row("poll after stage", gpu1);
            row("upload in flight", upload);
            row("matvec, gpu idle", mv_idle);
            row("matvec, gpu busy", mv_busy);
            row("factors (new)", fast);
            println!(
                "  -> phase-1 gpu ~{:5.1} us; overlap reclaimed {:5.1} us of wait \
                 (run {} vs ovl {})",
                us(gpu1.1),
                us(run_scalar.1.saturating_sub(ovl_scalar.1)),
                us(run_scalar.1),
                us(ovl_scalar.1)
            );
        }
    }
    ///
    /// Four variants over the same plan, 100 timed iterations each, median
    /// reported: `run()` (factors, then one submit), split-without-CPU (the
    /// two-submit overhead alone), `run_overlapped`, and the standalone factor
    /// matvec. `hidden` is what the restructure bought; `overhead` is what the
    /// extra submit cost.
    #[test]
    #[ignore = "requires Vulkan hardware"]
    fn overlapped_latency() {
        let (dev, queue) = crate::gpu::open().unwrap();
        let iters = 100;
        for (head_dim, k, v, hidden, name) in [
            (128, 2, 4, 2560, "deltanet fixture"),
            (128, 2, 32, 2560, "factor-heavy"),
            (128, 2, 4, 4096, "wide hidden"),
        ] {
            let (c, w) = fixture(head_dim, k, v, hidden);
            let mut d = Delta::new(&c, &w, &dev, &queue).unwrap();
            let x = input(hidden, 1);
            let mut y = vec![0.; hidden];

            let mut run = Vec::new();
            let mut split = Vec::new();
            let mut ovl = Vec::new();
            let mut cpu = Vec::new();
            let mut wonly = Vec::new();
            let mut ba = vec![0.; 2 * w.a.len()];
            w.beta_alpha.matvec(&x, &mut ba);
            let ba = ba.clone();
            for _ in 0..10 {
                assert!(d.run(&w, &x).is_some());
                assert!(d.plan.stage_prefix(&x, d.split) && d.plan.run_rest());
                assert!(d.finish(&mut y));
                assert!(d.run_overlapped(&w, &x).is_some());
            }
            // One variant per loop: interleaving them in the same pass lets the
            // previous variant's CPU threads colour the next one's timing.
            for _ in 0..iters {
                let t = std::time::Instant::now();
                assert!(d.run(&w, &x).is_some());
                run.push(t.elapsed().as_nanos());
            }
            for _ in 0..iters {
                let t = std::time::Instant::now();
                assert!(d.plan.stage_prefix(&x, d.split));
                assert!(d.plan.run_rest());
                assert!(d.finish(&mut y));
                split.push(t.elapsed().as_nanos());
            }
            // The same split, with only the factor *upload* between the two
            // submissions and no CPU matvec: isolates a queue-write stall.
            for _ in 0..iters {
                let t = std::time::Instant::now();
                assert!(d.plan.stage_prefix(&x, d.split));
                d.plan
                    .queue
                    .write_buffer(&d.factors, 0, bytemuck::cast_slice(&ba));
                assert!(d.plan.run_rest());
                assert!(d.finish(&mut y));
                wonly.push(t.elapsed().as_nanos());
            }
            for _ in 0..iters {
                let t = std::time::Instant::now();
                assert!(d.run_overlapped(&w, &x).is_some());
                ovl.push(t.elapsed().as_nanos());
            }
            // Same overlap, plus a non-blocking device poll after phase 1. If the
            // queue only advances when the device is ticked, this is what makes
            // phase 1 actually start under the CPU matvec.
            let mut kicked = Vec::new();
            for _ in 0..iters {
                let t = std::time::Instant::now();
                assert!(d.plan.stage_prefix(&x, d.split));
                let _ = d.plan.device.poll(wgpu::PollType::Poll);
                let ba = Delta::factors(&w, &x);
                d.plan
                    .queue
                    .write_buffer(&d.factors, 0, bytemuck::cast_slice(&ba));
                assert!(d.plan.run_rest());
                assert!(d.finish(&mut y));
                kicked.push(t.elapsed().as_nanos());
            }
            let mut scratch = vec![0.; 2 * w.a.len()];
            for _ in 0..iters {
                let t = std::time::Instant::now();
                w.beta_alpha.matvec(&x, &mut scratch);
                cpu.push(t.elapsed().as_nanos());
            }
            let (run, split, ovl, cpu, wonly) = (
                median(run),
                median(split),
                median(ovl),
                median(cpu),
                median(wonly),
            );
            let kicked = median(kicked);
            let us = |ns: u128| ns as f64 / 1e3;
            let hidden_us = us(run.saturating_sub(ovl));
            println!(
                "\n== {name}: head_dim {head_dim}, k {k}, v {v}, hidden {hidden}; \
                 median of {iters} =="
            );
            println!("  run()            {:7.1} us", us(run));
            println!("  split, no cpu    {:7.1} us", us(split));
            println!("  split + upload   {:7.1} us", us(wonly));
            println!("  run_overlapped   {:7.1} us", us(ovl));
            println!("  ovl + poll kick  {:7.1} us", us(kicked));
            println!("  cpu factors      {:7.1} us", us(cpu));
            println!(
                "  hidden {:6.1} us  ({:5.1}% of run()), split overhead {:+.1} us",
                hidden_us,
                100. * hidden_us / us(run),
                us(split) - us(run)
            );
        }
    }
}
