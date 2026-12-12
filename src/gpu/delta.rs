use super::{DeviceExt, Head, U};
use crate::qwen4::{LinearAttn, Qwen4Config};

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
        for (name, bindings, n) in [
            ("conv", &[0, 1, 2, 3][..], 2 * k + v),
            ("update", &[3, 4, 5, 6][..], v * d),
            ("gate", &[0, 1, 5][..], v),
        ] {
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
        }
        first.chunks.extend(last.chunks);
        first.output = last.output;
        first.read = last.read;
        Ok(Self {
            plan: first,
            factors,
        })
    }
    /// Stage one DeltaNet layer: compute the beta/alpha factors on the CPU,
    /// upload them, and submit the whole chain (projection → conv → update →
    /// gate → projection) without waiting for the GPU.
    ///
    /// The CPU-side factor matvec is the part that can run against the *next*
    /// layer's needs while this layer's kernels are in flight; the wait is
    /// deferred to `finish`, at the point the caller consumes the output.
    pub fn run_async(&mut self, w: &LinearAttn, x: &[f32]) -> bool {
        let n = w.a.len();
        let mut ba = vec![0.; 2 * n];
        w.beta_alpha.matvec(x, &mut ba);
        for h in 0..n {
            ba[h] = 1. / (1. + (-ba[h]).exp());
            let z = ba[n + h] + w.dt_bias[h];
            ba[n + h] = (w.a[h] * if z > 20. { z } else { z.exp().ln_1p() }).exp();
        }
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
