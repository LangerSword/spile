//! Micro-benchmark for the quantized `matvec` kernels.
//!
//! Builds `Qt` tensors of realistic shapes filled with deterministic
//! pseudo-random data (valid block headers, sane f16 scales), times one
//! matvec per repetition, and prints the median together with the implied
//! throughput. GFLOP/s counts 2*rows*cols floating-point ops per matvec.
//!
//! Run with: `cargo run --release --example bench`

use std::hint::black_box;
use std::time::Instant;

use spile::quant::GgmlType;
use spile::tensor::Qt;

const WARMUPS: usize = 2;
const REPS: usize = 10;

/// f16 bit patterns used for the block header scales: 1.0 and 0.5.
const F16_ONE: u16 = 0x3C00;
const F16_HALF: u16 = 0x3800;

const SHAPES: [(usize, usize); 2] = [(1024, 1024), (4096, 2048)];
const TYPES: [GgmlType; 3] = [GgmlType::Q4_0, GgmlType::Q8_0, GgmlType::Q4_K];

/// SplitMix64: tiny deterministic PRNG so runs are reproducible without a
/// dependency on `rand`.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn byte(&mut self) -> u8 {
        (self.next_u64() >> 24) as u8
    }

    /// Uniform in [-1, 1).
    fn unit_f32(&mut self) -> f32 {
        let v = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        v * 2.0 - 1.0
    }
}

fn build(ty: GgmlType, rows: usize, cols: usize, rng: &mut Rng) -> Qt {
    let (_, block_bytes) = ty.block();
    let row_bytes = ty.n_bytes_for(cols).expect("cols must cover whole blocks");
    let mut data = vec![0u8; row_bytes * rows];
    for block in data.chunks_mut(block_bytes) {
        for b in block.iter_mut() {
            *b = rng.byte();
        }
        // Overwrite the header with a sane scale so the kernels see finite
        // values instead of NaN/Inf from random exponent bits.
        block[0..2].copy_from_slice(&F16_ONE.to_le_bytes()); // d = 1.0
        if ty == GgmlType::Q4_K {
            block[2..4].copy_from_slice(&F16_HALF.to_le_bytes()); // dmin = 0.5
        }
    }
    Qt::from_parts(ty, rows, cols, data).expect("data sized from the type's own block size")
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn bench(ty: GgmlType, rows: usize, cols: usize) -> (f64, f64) {
    let mut rng = Rng(0x5EED_0000 ^ ((rows as u64) << 32) ^ cols as u64);
    let w = build(ty, rows, cols, &mut rng);
    let x: Vec<f32> = (0..cols).map(|_| rng.unit_f32()).collect();
    let mut out = vec![0.0f32; rows];

    for _ in 0..WARMUPS {
        w.matvec(&x, &mut out);
    }

    let mut samples = Vec::with_capacity(REPS);
    for _ in 0..REPS {
        let start = Instant::now();
        w.matvec(&x, &mut out);
        samples.push(start.elapsed().as_secs_f64() * 1e3);
    }
    // Keep the writes alive through the optimiser.
    black_box(&out);

    let ms = median(samples);
    let flops = 2.0 * rows as f64 * cols as f64;
    (ms, flops / (ms * 1e6))
}

fn main() {
    println!("spile matvec micro-benchmark ({WARMUPS} warmups, {REPS} reps, median)");
    println!(
        "{:>6} {:>12} {:>12} {:>10}",
        "type", "shape", "median ms", "GFLOP/s"
    );
    for &(rows, cols) in &SHAPES {
        for &ty in &TYPES {
            let (ms, gflops) = bench(ty, rows, cols);
            println!(
                "{:>6} {:>12} {:>12.3} {:>10.2}",
                ty.name(),
                format!("{rows}x{cols}"),
                ms,
                gflops
            );
        }
    }
}
