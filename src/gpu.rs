//! Resident output projection. Only activations and logits cross the bus per token.
use crate::{quant::GgmlType, tensor::Qt};
use wgpu::{util::DeviceExt, BufferUsages as U};
mod delta;
pub(crate) use delta::Delta;

pub(crate) fn open() -> Result<(wgpu::Device, wgpu::Queue), String> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|e| e.to_string())?;
    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return Err("software adapter".into());
    }
    eprintln!("Vulkan: {}", info.name);
    pollster::block_on(adapter.request_device(&Default::default())).map_err(|e| e.to_string())
}

#[derive(Debug)]
pub(crate) struct Head {
    device: wgpu::Device,
    queue: wgpu::Queue,
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    read: wgpu::Buffer,
    chunks: Vec<(wgpu::ComputePipeline, wgpu::BindGroup, u32)>,
    failed: bool,
}
impl Head {
    pub fn new(w: &Qt, budget: usize) -> Result<Self, String> {
        let (device, queue) = open()?;
        let result = Self::on(w, budget, &device, &queue)?;
        eprintln!(
            "GPU head: {:?} {}x{}, {} packed bytes",
            w.ty(),
            w.rows(),
            w.cols(),
            w.data().len()
        );
        Ok(result)
    }
    fn on(
        w: &Qt,
        budget: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Self, String> {
        let kind = match w.ty() {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q8_0 => 3,
            GgmlType::Q6_K => 4,
            GgmlType::Q5_K => 5,
            t => return Err(format!("unsupported output type {t:?}")),
        };
        let cols = w.cols();
        let rows = w.rows();
        if cols == 0
            || rows == 0
            || cols.checked_mul(rows).is_none_or(|n| n > u32::MAX as usize)
            || cols > 1 << 20
            || rows > 1 << 22
        {
            return Err("invalid GPU matrix size".into());
        }
        if w.data().len().div_ceil(4) * 4 + 4 * cols + 8 * rows > budget {
            return Err("output exceeds GPU budget".into());
        }

        let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = |n: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (n * 4) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let input = buffer(cols, U::STORAGE | U::COPY_DST);
        let output = buffer(rows, U::STORAGE | U::COPY_SRC);
        let read = buffer(rows, U::MAP_READ | U::COPY_DST);
        let stride = w.data().len() / rows;
        let batch = ((32 << 20) / stride).min(65532) & !3;
        if batch == 0 {
            return Err("row too large".into());
        }
        let mut chunks = Vec::new();
        for (i, data) in w.data().chunks(batch * stride).enumerate() {
            let weights = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: data,
                usage: U::STORAGE,
            });
            let source = format!(
                "const KIND={kind}u; const COLS={cols}u; const BASE={}u;\n{}",
                i * batch,
                include_str!("head.wgsl")
            );
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            let mut binding = 0;
            let entries = [&weights, &input, &output].map(|buf| {
                let entry = wgpu::BindGroupEntry {
                    binding,
                    resource: buf.as_entire_binding(),
                };
                binding += 1;
                entry
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &entries,
            });
            chunks.push((pipe, group, (data.len() / stride) as u32));
        }
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(e.to_string());
        }
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            input,
            output,
            read,
            chunks,
            failed: false,
        })
    }
    pub fn run(&mut self, x: &[f32], y: &mut [f32]) -> bool {
        if self.failed {
            return false;
        }
        self.queue
            .write_buffer(&self.input, 0, bytemuck::cast_slice(x));
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (pipe, group, n) in &self.chunks {
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(*n, 1, 1);
            }
        }
        enc.copy_buffer_to_buffer(&self.output, 0, &self.read, 0, self.read.size());
        self.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        self.read
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        if self
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .is_err()
            || !matches!(rx.recv(), Ok(Ok(())))
        {
            self.failed = true;
            eprintln!("GPU readback failed");
            return false;
        }
        // wgpu panics (rather than returning an error) when the mapped range
        // is unavailable, which happens under device pressure; a sustained
        // run must degrade to the CPU path, not die mid-generation.
        let read = &self.read;
        let copied = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            y.copy_from_slice(bytemuck::cast_slice(&read.slice(..).get_mapped_range()));
            read.unmap();
        }));
        if copied.is_err() {
            self.failed = true;
            eprintln!("GPU readback failed");
            return false;
        }
        true
    }
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn packed_rows() {
    use GgmlType::*;
    for ty in [Q4_0, Q8_0, Q6_K, Q5_K, F16, F32] {
        let n = if ty == F32 { 65537 } else { 17 };
        let cols = if ty == F32 { 7 } else { 512 };
        let mut bytes = vec![0; ty.n_bytes_for(cols).unwrap() * n];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i * 73 + i / 11) as u8;
        }
        for b in bytes.chunks_exact_mut(ty.block().1) {
            let k = if ty == Q6_K { 208 } else { 0 };
            b[k..k + 2].copy_from_slice(&0x2400u16.to_le_bytes());
            if ty == Q5_K {
                b[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
            }
            if ty == F32 {
                b.copy_from_slice(&0.25f32.to_le_bytes())
            }
        }
        let w = Qt::from_parts(ty, n, cols, bytes).unwrap();
        let mut gpu = Head::new(&w, 16 << 20).unwrap();
        for seed in [1, 3] {
            let x: Vec<_> = (0..cols)
                .map(|i| ((i * seed % 13) as f32 - 6.) / 16.)
                .collect();
            let mut y = vec![0.; n];
            assert!(gpu.run(&x, &mut y));
            let mut row = vec![0.; cols];
            for (r, v) in y.iter().enumerate() {
                w.row(r, &mut row);
                let expected: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
                assert!(
                    (v - expected).abs() < 0.002,
                    "{ty:?} row {r}: {v} vs {expected}"
                );
            }
        }
    }
}
