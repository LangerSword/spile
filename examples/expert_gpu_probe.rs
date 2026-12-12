//! Spike: can IQ3_XXS and IQ4_XS expert rows run as a GPU dequant-dot kernel?
//!
//! Standalone binary (no `src/` changes). It builds 512x2048 fixtures of
//! randomly packed blocks with a finite f16 scale word (0x2400, as in the
//! `gpu.rs::packed_rows` test), runs one WGSL kernel per quant type with the
//! lookup tables emitted from the Rust constants at runtime, and compares the
//! per-row dot against `spile::quant::dot_row` (AVX2/scalar oracle).
//!
//! Usage:
//!   cargo run --release --example expert_gpu_probe --features gpu -- [type] [--tables storage|const]
//!
//! `type` is `iq3` or `iq4` (default: both).

use std::time::Instant;

use spile::iq_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
use spile::quant::{dot_row, GgmlType};

const COLS: usize = 2048;
const ROWS_PER_WG: u32 = 4;
const WG: u32 = 256;
const LANES_PER_ROW: u32 = 64; // COLS / 32

/// SplitMix64: deterministic fixture bytes, same spirit as `examples/bench.rs`.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Random-packed blocks with a finite f16 scale at offset 0..2.
fn fixture(ty: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let (be, bb) = ty.block();
    assert_eq!(cols % be, 0);
    let mut rng = Rng(seed);
    let mut data = vec![0u8; ty.n_bytes_for(cols).unwrap() * rows];
    for b in data.chunks_mut(8) {
        let w = rng.next().to_le_bytes();
        for (d, s) in b.iter_mut().zip(w) {
            *d = s;
        }
    }
    for blk in data.chunks_exact_mut(bb) {
        blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
    }
    data
}

fn activation(seed: usize, cols: usize) -> Vec<f32> {
    (0..cols)
        .map(|i| ((i * seed % 13) as f32 - 6.) / 16.)
        .collect()
}

/// One u32 table: IQ3 = 256 grid words ++ 128 sign-mask bytes; IQ4 = 16 (i8) codebook values.
fn table_words(ty: GgmlType) -> Vec<u32> {
    match ty {
        GgmlType::IQ3_XXS => {
            let mut v = IQ3XXS_GRID.to_vec();
            v.extend(KSIGNS_IQ2XS.iter().map(|&s| s as u32));
            v
        }
        GgmlType::IQ4_XS => KVALUES_IQ4NL.iter().map(|&v| v as u8 as u32).collect(),
        t => panic!("no table for {t:?}"),
    }
}

const SHADER_TMPL: &str = r#"
const KIND: u32 = @@KIND@@u;
const COLS: u32 = @@COLS@@u;
const BLOCKS: u32 = @@BLOCKS@@u;
const BB: u32 = @@BB@@u;
const ROWS: u32 = @@ROWS@@u;
const RPW: u32 = @@RPW@@u;
const LPR: u32 = @@LPR@@u;

@group(0) @binding(0) var<storage,read> weights: array<u32>;
@group(0) @binding(1) var<storage,read> x: array<f32>;
@group(0) @binding(2) var<storage,read_write> y: array<f32>;
@@TABLE_DECL@@
var<workgroup> partial: array<f32,256>;

fn tblat(i: u32) -> u32 { @@TABLE_GET@@ }
fn byte(i: u32) -> u32 { return (weights[i/4u] >> (8u*(i%4u))) & 255u; }
fn hword(i: u32) -> u32 { return byte(i) | (byte(i+1u) << 8u); }
fn word(i: u32) -> u32 {
    return byte(i) | (byte(i+1u) << 8u) | (byte(i+2u) << 16u) | (byte(i+3u) << 24u);
}
fn half_at(i: u32) -> f32 { return unpack2x16float(weights[i/4u])[(i/2u)%2u]; }
fn sgn(s: u32, m: u32) -> f32 { return select(1.0, -1.0, (s & m) != 0u); }
fn kv(i: u32) -> f32 { return f32((i32(tblat(i)) << 24u) >> 24u); }
fn xv4(b: u32) -> vec4<f32> { return vec4<f32>(x[b], x[b+1u], x[b+2u], x[b+3u]); }

// IQ3_XXS: 256 values per 98-byte block. One lane decodes one 32-value group:
// a 4-byte aux word (4-bit group scale + four 7-bit sign masks) and eight grid
// index bytes, two per 8-value slice.
fn iq3(row: u32, g: u32) -> f32 {
    let blk = g / 8u;
    let ib = g % 8u;
    let base = (row * BLOCKS + blk) * BB;
    let d = half_at(base);
    let aux = word(base + 66u + 4u*ib);
    let db = d * (0.5 + f32(aux >> 28u)) * 0.5;
    let qa = base + 2u + 8u*ib;
    // x is one activation vector shared by every row: the column offset is
    // 32*g only, never row*COLS (that read past the end and returned 0).
    let xb = 32u*g;
    var acc = 0.0;
    for (var l = 0u; l < 4u; l = l + 1u) {
        let signs = tblat(256u + ((aux >> (7u*l)) & 127u));
        let g1 = tblat(byte(qa + 2u*l));
        let g2 = tblat(byte(qa + 2u*l + 1u));
        let lo = vec4<f32>(f32(g1 & 255u), f32((g1 >> 8u) & 255u),
                           f32((g1 >> 16u) & 255u), f32(g1 >> 24u));
        let hi = vec4<f32>(f32(g2 & 255u), f32((g2 >> 8u) & 255u),
                           f32((g2 >> 16u) & 255u), f32(g2 >> 24u));
        let s1 = vec4<f32>(sgn(signs,1u), sgn(signs,2u), sgn(signs,4u), sgn(signs,8u));
        let s2 = vec4<f32>(sgn(signs,16u), sgn(signs,32u), sgn(signs,64u), sgn(signs,128u));
        let xx = xb + l*8u;
        acc += dot(lo*s1, xv4(xx)) + dot(hi*s2, xv4(xx + 4u));
    }
    return acc * db;
}

// IQ4_XS: 256 values per 136-byte block. One lane decodes one 32-value group:
// six bits of group scale (4 low from the packed byte, 2 high from the u16)
// and sixteen nibble bytes through the 16-entry codebook.
fn iq4(row: u32, g: u32) -> f32 {
    let blk = g / 8u;
    let ib = g % 8u;
    let base = (row * BLOCKS + blk) * BB;
    let d = half_at(base);
    let sh = hword(base + 2u);
    let ls = ((byte(base + 4u + ib/2u) >> (4u*(ib%2u))) & 15u) | (((sh >> (2u*ib)) & 3u) << 4u);
    let dl = d * (f32(ls) - 32.0);
    let qa = base + 8u + 16u*ib;
    let xb = 32u*g;
    var acc = 0.0;
    for (var j = 0u; j < 4u; j = j + 1u) {
        // BB is a multiple of 4 and qa is 4-aligned, so one aligned word holds 4 nibble bytes.
        let w = weights[(qa + 4u*j) / 4u];
        let lo = vec4<f32>(kv(w & 15u), kv((w >> 8u) & 15u), kv((w >> 16u) & 15u), kv((w >> 24u) & 15u));
        let hi = vec4<f32>(kv((w >> 4u) & 15u), kv((w >> 12u) & 15u),
                           kv((w >> 20u) & 15u), kv((w >> 28u) & 15u));
        let xx = xb + 4u*j;
        acc += dot(lo, xv4(xx)) + dot(hi, xv4(xx + 16u));
    }
    return acc * dl;
}

@compute @workgroup_size(@@WG@@)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let sub = lid / LPR;
    let lane = lid % LPR;
    let row = wg.x * RPW + sub;
    var s = 0.0;
    if (row < ROWS) {
        if (KIND == 0u) { s = iq3(row, lane); } else { s = iq4(row, lane); }
    }
    partial[lid] = s;
    for (var st = LPR/2u; st > 0u; st = st >> 1u) {
        workgroupBarrier();
        if (lane < st) { partial[lid] = partial[lid] + partial[lid + st]; }
    }
    if (lane == 0u && row < ROWS) { y[row] = partial[lid]; }
}
"#;

fn shader(ty: GgmlType, rows: usize, tables_in_source: bool) -> String {
    let (be, bb) = ty.block();
    let kind = match ty {
        GgmlType::IQ3_XXS => 0,
        GgmlType::IQ4_XS => 1,
        t => panic!("unsupported {t:?}"),
    };
    let (decl, get) = if tables_in_source {
        let words = table_words(ty);
        let mut s = format!(
            "const TBL: array<u32,{}> = array<u32,{}>(\n",
            words.len(),
            words.len()
        );
        for w in &words {
            s.push_str(&format!("0x{w:08x}u,"));
        }
        s.push_str(");\n");
        (s, "return TBL[i];")
    } else {
        (
            "@group(0) @binding(3) var<storage,read> tbl: array<u32>;\n".to_string(),
            "return tbl[i];",
        )
    };
    SHADER_TMPL
        .replace("@@TABLE_DECL@@", &decl)
        .replace("@@TABLE_GET@@", get)
        .replace("@@KIND@@", &kind.to_string())
        .replace("@@COLS@@", &COLS.to_string())
        .replace("@@BLOCKS@@", &(COLS / be).to_string())
        .replace("@@BB@@", &bb.to_string())
        .replace("@@ROWS@@", &rows.to_string())
        .replace("@@RPW@@", &ROWS_PER_WG.to_string())
        .replace("@@LPR@@", &LANES_PER_ROW.to_string())
        .replace("@@WG@@", &WG.to_string())
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    read: wgpu::Buffer,
    pipe: wgpu::ComputePipeline,
    /// Only used to keep the storage-table binding alive across the bind group.
    #[allow(dead_code)]
    tbl: Option<wgpu::Buffer>,
    group: wgpu::BindGroup,
    rows: usize,
}

fn open() -> Result<(wgpu::Device, wgpu::Queue, String), String> {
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
    let name = format!("{} [{:?}]", info.name, info.device_type);
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
        .map_err(|e| e.to_string())?;
    Ok((device, queue, name))
}

impl Gpu {
    fn new(ty: GgmlType, data: &[u8], rows: usize, tables_in_source: bool) -> Result<Self, String> {
        use wgpu::util::DeviceExt;
        use wgpu::BufferUsages as U;
        let (device, queue, name) = open()?;
        eprintln!("adapter: {name}");
        let src = shader(ty, rows, tables_in_source);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("expert_dequant_dot"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let weights = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("weights"),
            contents: data,
            usage: U::STORAGE,
        });
        let input = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("x"),
            size: (COLS * 4) as u64,
            usage: U::STORAGE | U::COPY_DST,
            mapped_at_creation: false,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("y"),
            size: (rows * 4) as u64,
            usage: U::STORAGE | U::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read"),
            size: (rows * 4) as u64,
            usage: U::MAP_READ | U::COPY_DST,
            mapped_at_creation: false,
        });
        // Declared before `entries` so the borrows in the bind-group entries end first.
        let tbl: Option<wgpu::Buffer> = if tables_in_source {
            None
        } else {
            let words = table_words(ty);
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("table"),
                    contents: bytemuck::cast_slice(&words),
                    usage: U::STORAGE,
                }),
            )
        };
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: weights.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output.as_entire_binding(),
            },
        ];
        if let Some(buf) = tbl.as_ref() {
            entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: buf.as_entire_binding(),
            });
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(Self {
            device,
            queue,
            input,
            output,
            read,
            pipe,
            tbl,
            group,
            rows,
        })
    }

    /// One full round trip: upload x, dispatch `rows` rows, copy back, map, wait.
    fn run(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        self.queue
            .write_buffer(&self.input, 0, bytemuck::cast_slice(x));
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups((self.rows as u32).div_ceil(ROWS_PER_WG), 1, 1);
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
            return Err("readback failed".into());
        }
        let out = {
            let view = self.read.slice(..).get_mapped_range();
            bytemuck::cast_slice::<u8, f32>(&view).to_vec()
        };
        self.read.unmap();
        Ok(out)
    }
}

fn cpu_single(ty: GgmlType, data: &[u8], rows: usize, x: &[f32]) -> f32 {
    let (be, bb) = ty.block();
    let stride = COLS / be * bb;
    let mut sum = 0.0;
    for r in 0..rows {
        sum += dot_row(ty, &data[r * stride..(r + 1) * stride], x);
    }
    sum
}

fn cpu_rayon(ty: GgmlType, data: &[u8], rows: usize, x: &[f32]) -> f32 {
    use rayon::prelude::*;
    let (be, bb) = ty.block();
    let stride = COLS / be * bb;
    (0..rows)
        .into_par_iter()
        .map(|r| dot_row(ty, &data[r * stride..(r + 1) * stride], x))
        .sum()
}

fn best<F: FnMut() -> f32>(reps: usize, mut f: F) -> (f64, f32) {
    let mut acc = 0.0;
    let mut t = f64::INFINITY;
    for _ in 0..reps {
        let now = Instant::now();
        acc += f();
        t = t.min(now.elapsed().as_secs_f64());
    }
    (t, acc)
}

fn probe(ty: GgmlType, rows: usize, tables_in_source: bool, reps: usize) {
    println!(
        "\n=== {:?}  {rows} rows x {COLS} cols  (tables: {}) ===",
        ty,
        if tables_in_source {
            "wgsl const array"
        } else {
            "generated storage buffer"
        }
    );
    let data = fixture(ty, rows, COLS, 0x51ED_0000 + rows as u64);
    let x = activation(3, COLS);
    let (be, bb) = ty.block();
    let stride = COLS / be * bb;
    println!(
        "fixture: {:.3} MiB, {} blocks/row x {} B, row stride {} B",
        data.len() as f64 / (1 << 20) as f64,
        COLS / be,
        bb,
        stride
    );

    // CPU oracle, both schedulers.
    let (t_single, sum_single) = best(reps, || cpu_single(ty, &data, rows, &x));
    let (t_ray, sum_ray) = best(reps, || cpu_rayon(ty, &data, rows, &x));
    let expect: Vec<f32> = (0..rows)
        .map(|r| dot_row(ty, &data[r * stride..(r + 1) * stride], &x))
        .collect();

    // GPU.
    let gpu = match Gpu::new(ty, &data, rows, tables_in_source) {
        Ok(g) => g,
        Err(e) => {
            println!("GPU unavailable: {e}");
            return;
        }
    };
    let _ = gpu.run(&x).expect("warmup");
    let mut got = Vec::new();
    let mut t_gpu = f64::INFINITY;
    for _ in 0..reps {
        let now = Instant::now();
        got = gpu.run(&x).expect("run");
        t_gpu = t_gpu.min(now.elapsed().as_secs_f64());
    }

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut worst = 0usize;
    let mut bad = 0usize;
    for r in 0..rows {
        let d = (got[r] - expect[r]).abs();
        let rel = d / expect[r].abs().max(1e-6);
        if d > max_abs {
            max_abs = d;
            worst = r;
        }
        max_rel = max_rel.max(rel);
        if d > 1e-4 * expect[r].abs() + 1e-4 {
            bad += 1;
        }
    }
    println!(
        "gpu vs cpu: max_abs={max_abs:.3e} (row {worst}) max_rel={max_rel:.3e} rows_over_tol={bad}/{rows}"
    );
    println!(
        "sum gpu {:.6} | cpu single {:.6} | cpu rayon {:.6} | delta {:.3e}",
        got.iter().sum::<f32>(),
        sum_single / reps as f32,
        sum_ray / reps as f32,
        (got.iter().sum::<f32>() - sum_single / reps as f32).abs()
    );

    let per_row = |t: f64| t * 1e9 / rows as f64;
    println!(
        "ns/row: gpu_batch={:.1}  cpu_1thread={:.1}  cpu_rayon={:.1}   (speedup vs 1thr: {:.1}x, vs rayon: {:.1}x)",
        per_row(t_gpu), per_row(t_single), per_row(t_ray),
        t_single / t_gpu, t_ray / t_gpu
    );
    println!(
        "batch wall: gpu={:.1}us cpu_1thr={:.1}us cpu_rayon={:.1}us  -> {:.2} GFLOP/s gpu",
        t_gpu * 1e6,
        t_single * 1e6,
        t_ray * 1e6,
        2.0 * rows as f64 * COLS as f64 / t_gpu / 1e9
    );
    if bad > 0 {
        // Pinpoint the first column that diverges on the worst row, using the
        // one-hot trick: dot with e_j is w_j, from both the GPU kernel and dot_row.
        let row = worst;
        let rb = &data[row * stride..(row + 1) * stride];
        let mut onehot = vec![0.0f32; COLS];
        let mut first = None;
        for j in (0..COLS).step_by(1) {
            onehot[j] = 1.0;
            let g = gpu.run(&onehot).expect("probe")[row];
            let c = dot_row(ty, rb, &onehot);
            onehot[j] = 0.0;
            if (g - c).abs() > 1e-4 * c.abs() + 1e-4 {
                first = Some((j, g, c));
                break;
            }
        }
        match first {
            Some((j, g, c)) => println!("first divergence: row {row} col {j}: gpu {g} vs cpu {c}"),
            None => {
                println!("no per-value divergence found on row {row} (accumulation order only)")
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let tables_in_source = !args.iter().any(|a| a == "--tables=storage");
    let which = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .cloned()
        .unwrap_or_default();
    let rows = std::env::var("ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512usize);
    let reps = std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20usize);
    let types: Vec<GgmlType> = match which.as_str() {
        "iq3" => vec![GgmlType::IQ3_XXS],
        "iq4" => vec![GgmlType::IQ4_XS],
        _ => vec![GgmlType::IQ3_XXS, GgmlType::IQ4_XS],
    };
    for ty in types {
        probe(ty, rows, tables_in_source, reps);
    }
}
