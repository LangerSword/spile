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
    /// The map armed by `run_async`, consumed by `finish`. `None` means no
    /// submission is outstanding on `read`.
    pending: Option<std::sync::mpsc::Receiver<bool>>,
    /// Set by `stage_prefix`: the first `n` chunks have been submitted and
    /// `run_rest` still owes chunks `[n..]` plus the readback. `None` means no
    /// half-submitted plan is in flight.
    pending_from: Option<usize>,
    /// Phase timings for the async split, only compiled into test builds so
    /// the shipped path pays nothing for the instrumentation.
    #[cfg(test)]
    split: Split,
}

/// Where a token's projection time goes, accumulated by `run_async`/`finish`.
#[cfg(test)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Split {
    pub write_ns: u128,
    pub encode_ns: u128,
    pub submit_ns: u128,
    pub arm_ns: u128,
    pub poll_ns: u128,
    pub copy_ns: u128,
    pub calls: u64,
}

#[cfg(test)]
impl Split {
    fn reset(&mut self) {
        *self = Self::default();
    }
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
            pending: None,
            pending_from: None,
            #[cfg(test)]
            split: Split::default(),
        })
    }

    /// Stage one projection: write the activations, record every chunk plus the
    /// readback copy, submit, and arm the map — without waiting for the GPU.
    ///
    /// A caller pairs this with `finish` before touching the plan again. The
    /// win is that the GPU runs while the CPU does the next layer's work: the
    /// wait only has to happen at the point the result is actually consumed.
    pub fn run_async(&mut self, x: &[f32]) -> bool {
        if self.failed {
            return false;
        }
        // A submission that was never finished still owns the readback buffer
        // and its map. Drain it so the next map arms cleanly instead of
        // poisoning the plan; abandoning a staged layer must not break the run.
        self.reap();
        #[cfg(test)]
        let mut split = Split::default();

        #[cfg(test)]
        let t = std::time::Instant::now();
        self.queue
            .write_buffer(&self.input, 0, bytemuck::cast_slice(x));
        #[cfg(test)]
        {
            split.write_ns = t.elapsed().as_nanos();
        }

        #[cfg(test)]
        let t = std::time::Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode(&mut enc, 0, self.chunks.len());
        enc.copy_buffer_to_buffer(&self.output, 0, &self.read, 0, self.read.size());
        #[cfg(test)]
        {
            split.encode_ns = t.elapsed().as_nanos();
        }

        #[cfg(test)]
        let t = std::time::Instant::now();
        self.queue.submit([enc.finish()]);
        #[cfg(test)]
        {
            split.submit_ns = t.elapsed().as_nanos();
        }

        #[cfg(test)]
        let t = std::time::Instant::now();
        let (tx, rx) = std::sync::mpsc::channel();
        self.read
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r.is_ok());
            });
        self.pending = Some(rx);
        #[cfg(test)]
        {
            split.arm_ns = t.elapsed().as_nanos();
            self.split.write_ns += split.write_ns;
            self.split.encode_ns += split.encode_ns;
            self.split.submit_ns += split.submit_ns;
            self.split.arm_ns += split.arm_ns;
            self.split.calls += 1;
        }
        true
    }

    /// Record chunks `[from..to]` into `enc`, one dispatch per chunk.
    fn encode(&self, enc: &mut wgpu::CommandEncoder, from: usize, to: usize) {
        let mut pass = enc.begin_compute_pass(&Default::default());
        for (pipe, group, n) in &self.chunks[from..to] {
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(*n, 1, 1);
        }
    }

    /// Phase 1 of a two-phase submission: upload the activations and submit
    /// only the first `upto` chunks, without arming the readback map.
    ///
    /// This exists so the GPU can start on work that does not depend on the
    /// CPU's factor computation while that computation runs. Anything the CPU
    /// writes to the queue in between is ordered after this submission and
    /// before `run_rest`'s, so phase 2 always sees the fresh data.
    pub fn stage_prefix(&mut self, x: &[f32], upto: usize) -> bool {
        if self.failed {
            return false;
        }
        self.reap();
        let upto = upto.min(self.chunks.len());
        self.queue
            .write_buffer(&self.input, 0, bytemuck::cast_slice(x));
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode(&mut enc, 0, upto);
        self.queue.submit([enc.finish()]);
        self.pending_from = Some(upto);
        true
    }

    /// Phase 2 of a two-phase submission: record the chunks `stage_prefix`
    /// left, copy the rows to the readback buffer, submit, and arm the map.
    /// Pair it with `stage_prefix` and `finish`, in that order.
    pub fn run_rest(&mut self) -> bool {
        if self.failed {
            self.reap();
            return false;
        }
        let Some(from) = self.pending_from.take() else {
            // Nothing was staged in two phases: refuse rather than submit a
            // stream whose prefix never ran.
            return false;
        };
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode(&mut enc, from.min(self.chunks.len()), self.chunks.len());
        enc.copy_buffer_to_buffer(&self.output, 0, &self.read, 0, self.read.size());
        self.queue.submit([enc.finish()]);

        let (tx, rx) = std::sync::mpsc::channel();
        self.read
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r.is_ok());
            });
        self.pending = Some(rx);
        true
    }

    /// Wait for the submission staged by `run_async` and copy the rows out.
    pub fn finish(&mut self, y: &mut [f32]) -> bool {
        if self.failed {
            self.reap();
            return false;
        }
        let Some(rx) = self.pending.take() else {
            // No staged submission: refuse rather than hand back stale rows.
            return false;
        };
        #[cfg(test)]
        let mut split = Split::default();

        #[cfg(test)]
        let t = std::time::Instant::now();
        let polled = self
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .is_ok();
        #[cfg(test)]
        {
            split.poll_ns = t.elapsed().as_nanos();
        }
        if !polled || !matches!(rx.recv(), Ok(true)) {
            self.failed = true;
            eprintln!("GPU readback failed");
            return false;
        }
        #[cfg(test)]
        let t = std::time::Instant::now();
        // wgpu panics (rather than returning an error) when the mapped range
        // is unavailable, which happens under device pressure; a sustained
        // run must degrade to the CPU path, not die mid-generation.
        let read = &self.read;
        let copied = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            y.copy_from_slice(bytemuck::cast_slice(&read.slice(..).get_mapped_range()));
            read.unmap();
        }));
        #[cfg(test)]
        {
            split.copy_ns = t.elapsed().as_nanos();
            self.split.poll_ns += split.poll_ns;
            self.split.copy_ns += split.copy_ns;
        }
        if copied.is_err() {
            self.failed = true;
            eprintln!("GPU readback failed");
            return false;
        }
        true
    }

    /// Drop an outstanding submission without reading it back.
    fn reap(&mut self) {
        if let Some(rx) = self.pending.take() {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let _ = rx.recv();
            self.read.unmap();
        } else if self.pending_from.take().is_some() {
            // A phase-1 submission that never got its `run_rest`: let it
            // retire before the buffers are rewritten under it.
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
    }

    /// Synchronous projection: stage and wait in one call.
    pub fn run(&mut self, x: &[f32], y: &mut [f32]) -> bool {
        self.run_async(x) && self.finish(y)
    }
}

/// A well-formed Q8_0 tensor: constant per-block scale, in-range quants, so
/// rows decode to finite values the CPU reference can be compared against.
#[cfg(test)]
fn q8_tensor(rows: usize, cols: usize) -> Qt {
    use GgmlType::Q8_0;
    let mut bytes = Vec::with_capacity(Q8_0.n_bytes_for(cols).unwrap() * rows);
    let scale = half::f16::from_f32(0.02).to_le_bytes();
    for r in 0..rows {
        for b in 0..cols / 32 {
            bytes.extend_from_slice(&scale);
            for j in 0..32 {
                bytes.push((((r * 7 + b * 3 + j) * 37) % 255) as u8);
            }
        }
    }
    Qt::from_parts(Q8_0, rows, cols, bytes).unwrap()
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn async_matches_sync() {
    // The same Q8_0 shape the packed_rows reference decodes.
    let (n, cols) = (17, 512);
    let w = q8_tensor(n, cols);
    let mut gpu = Head::new(&w, 64 << 20).unwrap();
    for seed in [1, 3] {
        let x: Vec<_> = (0..cols)
            .map(|i| ((i * seed % 13) as f32 - 6.) / 16.)
            .collect();

        // The synchronous path stays the reference for existing callers.
        let mut sync = vec![0.; n];
        assert!(gpu.run(&x, &mut sync));

        // The split path must reproduce it exactly: same command stream, only
        // the wait moved.
        let mut split = vec![0.; n];
        assert!(gpu.run_async(&x));
        assert!(gpu.finish(&mut split));
        for r in 0..n {
            assert!(
                (split[r] - sync[r]).abs() < 1e-6,
                "row {r}: async {} vs sync {}",
                split[r],
                sync[r]
            );
        }

        // Both must still agree with the CPU reference in packed_rows.
        let mut row = vec![0.; cols];
        for (r, v) in split.iter().enumerate() {
            w.row(r, &mut row);
            let expected: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
            assert!((v - expected).abs() < 0.002, "row {r}: {v} vs {expected}");
        }
    }

    // A finish with nothing staged refuses instead of handing back stale rows.
    let mut y = vec![0.; n];
    assert!(!gpu.finish(&mut y));
    // An abandoned staging is drained by the next one, not fatal.
    assert!(gpu.run_async(&[0.5; 512]));
    assert!(gpu.run_async(&[0.25; 512]));
    assert!(gpu.finish(&mut y));
    assert!(y.iter().all(|v| v.is_finite()));
}

/// Where a token's projection time goes: upload, encode, submit, map-arm, the
/// blocking poll, and the readback copy, plus what a deferred wait buys.
#[test]
#[ignore = "requires Vulkan hardware"]
fn submit_breakdown() {
    use std::time::Instant;
    use GgmlType::*;

    // A DeltaNet-sized projection: the qkv_gate row count of a 30-layer model.
    let (rows, cols) = (4096, 2048);
    let mut gpu = Head::new(&q8_tensor(rows, cols), 512 << 20).unwrap();

    let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.) / 16.).collect();
    let mut y = vec![0.; rows];
    let iters = 100u64;

    for _ in 0..10 {
        assert!(gpu.run(&x, &mut y));
    }
    gpu.split.reset();

    let t = Instant::now();
    for _ in 0..iters {
        assert!(gpu.run(&x, &mut y));
    }
    let sync_ns = t.elapsed().as_nanos() / iters as u128;

    for _ in 0..10 {
        assert!(gpu.run_async(&x) && gpu.finish(&mut y));
    }
    gpu.split.reset();
    let t = Instant::now();
    for _ in 0..iters {
        assert!(gpu.run_async(&x));
        assert!(gpu.finish(&mut y));
    }
    let split_ns = t.elapsed().as_nanos() / iters as u128;

    let s = gpu.split;
    let k = s.calls.max(1) as u128;
    let us = |ns: u128| ns as f64 / 1e3;
    let stage = (s.write_ns + s.encode_ns + s.submit_ns + s.arm_ns) / k;
    println!(
        "\n== head projection {}x{} Q8_0, {iters} iters ==",
        rows, cols
    );
    println!("  write     {:8.1} us", us(s.write_ns / k));
    println!("  encode    {:8.1} us", us(s.encode_ns / k));
    println!("  submit    {:8.1} us", us(s.submit_ns / k));
    println!("  map-arm   {:8.1} us", us(s.arm_ns / k));
    println!("  -> stage  {:8.1} us", us(stage));
    println!("  poll-wait {:8.1} us", us(s.poll_ns / k));
    println!("  copy-out  {:8.1} us", us(s.copy_ns / k));
    println!("  -> finish {:8.1} us", us((s.poll_ns + s.copy_ns) / k));
    println!("  run()     {:8.1} us", us(sync_ns));
    println!("  split     {:8.1} us", us(split_ns));
    println!(
        "  poll share {:6.1}% of run()",
        100. * (s.poll_ns / k) as f64 / sync_ns as f64
    );

    // What the parent can hide: a CPU matvec of the beta/alpha shape
    // (2*v rows over hidden) issued between stage and finish.
    let (v, hidden) = (32usize, 2560usize);
    let fb: Vec<u8> = bytemuck::cast_slice(&vec![0.01f32; 2 * hidden * v]).to_vec();
    let fw = Qt::from_parts(F32, 2 * v, hidden, fb).unwrap();
    let fx: Vec<f32> = (0..hidden).map(|i| (i % 7) as f32 * 0.5).collect();
    let mut ba = vec![0.; 2 * v];
    let t = Instant::now();
    for _ in 0..iters {
        fw.matvec(&fx, &mut ba);
    }
    let cpu_ns = t.elapsed().as_nanos() / iters as u128;
    println!("  cpu factors {:6.1} us (2*{v}x{hidden})", us(cpu_ns));

    for _ in 0..10 {
        assert!(gpu.run_async(&x));
        fw.matvec(&fx, &mut ba);
        assert!(gpu.finish(&mut y));
    }
    let t = Instant::now();
    for _ in 0..iters {
        assert!(gpu.run_async(&x));
        fw.matvec(&fx, &mut ba);
        assert!(gpu.finish(&mut y));
    }
    let pipelined_ns = t.elapsed().as_nanos() / iters as u128;
    println!("  overlap   {:8.1} us (stage+cpu+finish)", us(pipelined_ns));
    println!(
        "  hideable  {:8.1} us (min(poll, cpu)), observed {:8.1} us vs serial {:8.1} us",
        us((s.poll_ns / k).min(cpu_ns)),
        us(sync_ns.saturating_sub(pipelined_ns)),
        us(sync_ns + cpu_ns)
    );
    println!(
        "  30-layer token: 30 finishes = {:.0} us of wait, {:.0}% of a {} us/token budget",
        30. * us(s.poll_ns / k),
        100. * 30. * (s.poll_ns / k) as f64 / (30. * sync_ns as f64),
        30. * us(sync_ns)
    );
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
