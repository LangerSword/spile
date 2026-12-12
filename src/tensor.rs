//! Quantized tensors and the matvec kernels that read them.

use std::sync::Arc;

use memmap2::Mmap;
use rayon::prelude::*;

use crate::quant::{dequantize, dot_row, GgmlType};

/// Where a tensor's bytes live.
#[derive(Clone)]
pub enum Storage {
    /// Copied into memory at load.
    Owned(Vec<u8>),
    /// A window of a mapped file: the OS pages it in on demand and can evict it,
    /// which is what makes a model bigger than RAM runnable.
    Mapped {
        map: Arc<Mmap>,
        start: usize,
        len: usize,
    },
}

impl Storage {
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v,
            Self::Mapped { map, start, len } => &map[*start..*start + *len],
        }
    }
}

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Owned(v) => write!(f, "Owned({} bytes)", v.len()),
            Self::Mapped { start, len, .. } => {
                write!(f, "Mapped({start}..{}, {} bytes)", start + len, len)
            }
        }
    }
}

/// A 2D tensor kept in its quantized form: `rows` output rows of `cols` values each.
///
/// The data is row-major with no padding between rows, so each row is a whole
/// number of quant blocks.
#[derive(Debug, Clone)]
pub struct Qt {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    data: Storage,
    #[cfg(feature = "gpu")]
    gpu: Option<Arc<std::sync::Mutex<crate::gpu::Head>>>,
    #[cfg(feature = "cuda")]
    cuda: Option<Arc<std::sync::Mutex<crate::cuda::CudaHead>>>,
}

impl Qt {
    /// Build from raw bytes. Returns None unless `data` is exactly the size the
    /// shape and type call for.
    pub fn from_parts(ty: GgmlType, rows: usize, cols: usize, data: Vec<u8>) -> Option<Self> {
        let row_bytes = ty.n_bytes_for(cols)?;
        if data.len() != row_bytes.checked_mul(rows)? {
            return None;
        }
        Some(Self {
            ty,
            rows,
            cols,
            data: Storage::Owned(data),
            #[cfg(feature = "gpu")]
            gpu: None,
            #[cfg(feature = "cuda")]
            cuda: None,
        })
    }

    /// Build over a window of a mapped file: no copy, pages read on demand.
    pub fn from_mapped(
        ty: GgmlType,
        rows: usize,
        cols: usize,
        map: Arc<Mmap>,
        start: usize,
    ) -> Option<Self> {
        let row_bytes = ty.n_bytes_for(cols)?;
        let len = row_bytes.checked_mul(rows)?;
        if start.checked_add(len)? > map.len() {
            return None;
        }
        Some(Self {
            ty,
            rows,
            cols,
            data: Storage::Mapped { map, start, len },
            #[cfg(feature = "gpu")]
            gpu: None,
            #[cfg(feature = "cuda")]
            cuda: None,
        })
    }

    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn data(&self) -> &[u8] {
        self.data.as_slice()
    }

    /// Dequantize one row into `out` (`out.len() == cols`).
    pub fn row(&self, r: usize, out: &mut [f32]) {
        assert!(r < self.rows, "row out of range");
        assert_eq!(out.len(), self.cols, "row buffer has the wrong length");
        let (block_elems, block_bytes) = self.ty.block();
        let blocks = self.cols / block_elems;
        let data = self.data.as_slice();
        let row = &data[r * blocks * block_bytes..(r + 1) * blocks * block_bytes];
        for b in 0..blocks {
            dequantize(
                self.ty,
                &row[b * block_bytes..(b + 1) * block_bytes],
                &mut out[b * block_elems..(b + 1) * block_elems],
            )
            .expect("row data validated at construction");
        }
    }

    /// Try to keep this projection on Vulkan within a buffer budget in bytes.
    pub fn offload(&mut self, budget: usize) -> Result<(), String> {
        #[cfg(feature = "gpu")]
        {
            self.gpu = Some(Arc::new(std::sync::Mutex::new(crate::gpu::Head::new(
                self, budget,
            )?)));
            Ok(())
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = budget;
            Err("build with --features gpu".into())
        }
    }

    /// Try to keep this projection on CUDA within a buffer budget in bytes.
    pub fn offload_cuda(&mut self, budget: usize) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        {
            self.cuda = Some(Arc::new(std::sync::Mutex::new(crate::cuda::CudaHead::new(
                self, budget,
            )?)));
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = budget;
            Err("build with --features cuda".into())
        }
    }

    /// `out[r] = dot(row r, x)` for a single token vector.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            if x.len() == self.cols
                && out.len() == self.rows
                && gpu.lock().is_ok_and(|mut g| g.run(x, out))
            {
                return;
            }
        }
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda {
            if x.len() == self.cols
                && out.len() == self.rows
                && cuda.lock().is_ok_and(|mut c| c.run(x, out))
            {
                return;
            }
        }
        self.matvec_rows(0, x, out);
    }

    /// `out[r] = dot(row start + r, x)`: one matvec over a window of rows, for
    /// tensors that stack several matrices (experts) along the row axis.
    pub fn matvec_rows(&self, start: usize, x: &[f32], out: &mut [f32]) {
        /// Below this row count the thread hand-off costs more than it saves.
        const PAR_MIN_ROWS: usize = 256;
        assert_eq!(x.len(), self.cols, "matvec input has the wrong length");
        assert!(
            start + out.len() <= self.rows,
            "matvec row window out of range"
        );
        let (block_elems, block_bytes) = self.ty.block();
        let blocks_per_row = self.cols / block_elems;
        let row_bytes = blocks_per_row * block_bytes;
        let data = self.data.as_slice();
        let ty = self.ty;
        static INT8: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("SPILE_INT8").as_deref() == Ok("1"));
        if ty == GgmlType::Q8_0
            && out.len() >= PAR_MIN_ROWS
            && *INT8
            && crate::q8::matvec(
                &data[start * row_bytes..(start + out.len()) * row_bytes],
                x,
                out,
            )
        {
            return;
        }
        let dot = |r: usize| {
            dot_row(
                ty,
                &data[(start + r) * row_bytes..(start + r + 1) * row_bytes],
                x,
            )
        };
        if out.len() >= PAR_MIN_ROWS {
            out.par_iter_mut()
                .enumerate()
                .for_each(|(r, o)| *o = dot(r));
        } else {
            for (r, o) in out.iter_mut().enumerate() {
                *o = dot(r);
            }
        }
    }

    /// Batched matvec: `out[t * rows + r] = dot(row start + r, xs[t])` for every
    /// chunk row `t`.
    ///
    /// This is chunked prefill's whole point: each weight row is dequantized
    /// once and dotted against every token of the chunk, so the projection's
    /// bytes are read from the page cache once per chunk instead of once per
    /// token. Every value is still a `dot_row` in the same order as
    /// [`Qt::matvec_rows`], so the result is bit-identical to looping the
    /// matvec over the chunk's rows.
    pub fn matmul_rows(
        &self,
        start: usize,
        rows: usize,
        xs: &[f32],
        tokens: usize,
        out: &mut [f32],
    ) {
        assert!(tokens > 0, "matmul needs at least one row");
        assert_eq!(
            xs.len(),
            tokens * self.cols,
            "matmul input has the wrong length"
        );
        assert_eq!(
            out.len(),
            tokens * rows,
            "matmul output has the wrong length"
        );
        assert!(start + rows <= self.rows, "matmul row window out of range");
        let (block_elems, block_bytes) = self.ty.block();
        let blocks_per_row = self.cols / block_elems;
        let row_bytes = blocks_per_row * block_bytes;
        let data = self.data.as_slice();
        let ty = self.ty;
        let cols = self.cols;
        let window = &data[start * row_bytes..(start + rows) * row_bytes];
        // Row-major scratch: one weight row's dots for the whole chunk are
        // contiguous, so the parallel worker owns a whole row's output and the
        // row's bytes are read once for every token in the chunk.
        let mut tmp = vec![0.0f32; rows * tokens];
        // Fast path: decode each row's blocks into the exact per-element
        // lattice plus its group scales once, then dot every token of the
        // chunk against that buffer. Reproduces `dot_row`'s per-output
        // summation order exactly (see [`lattice`]).
        if lattice::supported(ty) {
            let mut deq = lattice::Decoded::new(cols);
            if rows * tokens >= 4096 {
                tmp.par_chunks_mut(tokens).enumerate().for_each_init(
                    || lattice::Decoded::new(cols),
                    |deq, (r, slot)| {
                        deq.decode(ty, &window[r * row_bytes..(r + 1) * row_bytes]);
                        deq.dot_chunk(xs, cols, slot);
                    },
                );
            } else {
                for (r, slot) in tmp.chunks_exact_mut(tokens).enumerate() {
                    deq.decode(ty, &window[r * row_bytes..(r + 1) * row_bytes]);
                    deq.dot_chunk(xs, cols, slot);
                }
            }
            transpose_token_major(&tmp, tokens, rows, out);
            return;
        }
        let run = |r: usize, slot: &mut [f32]| {
            let row = &window[r * row_bytes..(r + 1) * row_bytes];
            for (t, o) in slot.iter_mut().enumerate() {
                *o = dot_row(ty, row, &xs[t * cols..(t + 1) * cols]);
            }
        };
        if rows * tokens >= 4096 {
            tmp.par_chunks_mut(tokens)
                .enumerate()
                .for_each(|(r, slot)| run(r, slot));
        } else {
            for (r, slot) in tmp.chunks_exact_mut(tokens).enumerate() {
                run(r, slot);
            }
        }
        // Transpose into the token-major layout the callers read.
        transpose_token_major(&tmp, tokens, rows, out);
    }

    /// Batched matvec over the whole tensor ([`Qt::matmul_rows`] from row 0).
    pub fn matmul(&self, xs: &[f32], tokens: usize, out: &mut [f32]) {
        self.matmul_rows(0, self.rows, xs, tokens, out);
    }
}

/// Copy `rows x tokens` row-major scratch into the token-major layout callers read.
fn transpose_token_major(tmp: &[f32], tokens: usize, rows: usize, out: &mut [f32]) {
    for (t, row) in out.chunks_exact_mut(rows).enumerate() {
        for (r, o) in row.iter_mut().enumerate() {
            *o = tmp[r * tokens + t];
        }
    }
}

/// Dequantize-once batched projection kernels.
///
/// `dot_row` re-decodes a weight row's blocks for every token it dots. For a
/// chunk of `T` tokens that is `T` decodes of the same bytes. These kernels
/// decode a row ONCE into
///
/// * `vals` — the exact per-element lattice value `dot_row` multiplies `x` by
///   (an integer grid value times +/-1, both exact in `f32`), and
/// * `scales` — the one scale factor `dot_row` applies to a whole 32-value
///   group after summing that group's products,
///
/// then run the chunk's tokens against that buffer. Because `dot_row`'s AVX2
/// kernels accumulate per 32-value group in eight lanes, `hsum` the lanes with
/// `(a0+a4 + a1+a5) + (a2+a6 + a3+a7)`, multiply by the group scale and add
/// that to the running total, this reproduces the same rounding decisions in
/// the same order — so results are bit-identical to looping `dot_row`, not
/// merely close.
///
/// Types whose kernels fold a scale into each element (Q4_K, Q5_K, Q6_K,
/// IQ4_XS) or use a different reduction (F32/F16/BF16's eight unrolled
/// accumulators) are not handled here; `matmul_rows` keeps the `dot_row` loop
/// for them, which is exact by construction.
mod lattice {
    use crate::quant::GgmlType;

    /// Values per group the scale is applied to.
    const GROUP: usize = 32;

    /// Types with a `dot_row` path this module reproduces exactly.
    pub fn supported(ty: GgmlType) -> bool {
        matches!(ty, GgmlType::Q8_0 | GgmlType::IQ3_XXS)
    }

    /// One decoded weight row: lattice values plus one scale per 32 values.
    pub struct Decoded {
        pub vals: Vec<f32>,
        pub scales: Vec<f32>,
    }

    /// `dot_row`'s eight-lane horizontal sum, in the same tree order:
    /// `hadd(hadd(add(lo,hi),..))` = `(a0+a4 + a1+a5) + (a2+a6 + a3+a7)`.
    #[inline]
    fn hsum8(a: &[f32; 8]) -> f32 {
        let s0 = a[0] + a[4];
        let s1 = a[1] + a[5];
        let s2 = a[2] + a[6];
        let s3 = a[3] + a[7];
        (s0 + s1) + (s2 + s3)
    }

    /// Scalar group dot: eight lanes accumulated over the group's 8-value
    /// chunks, then `hsum8` — the exact per-group arithmetic `dot_row` runs.
    fn group_dot(v: &[f32], x: &[f32]) -> f32 {
        let mut acc = [0.0f32; 8];
        for c in 0..GROUP / 8 {
            for k in 0..8 {
                acc[k] += v[c * 8 + k] * x[c * 8 + k];
            }
        }
        hsum8(&acc)
    }

    /// AVX2 group dot: same lane assignment, same `hsum` tree, so bit-identical
    /// to [`group_dot`] — only wider.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn group_dot_avx2(v: &[f32], x: &[f32]) -> f32 {
        use std::arch::x86_64::*;
        let mut acc = _mm256_setzero_ps();
        for c in 0..GROUP / 8 {
            acc = _mm256_add_ps(
                acc,
                _mm256_mul_ps(
                    _mm256_loadu_ps(v.as_ptr().add(c * 8)),
                    _mm256_loadu_ps(x.as_ptr().add(c * 8)),
                ),
            );
        }
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }

    #[cfg(target_arch = "x86_64")]
    fn avx2() -> bool {
        use std::sync::OnceLock;
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| std::is_x86_feature_detected!("avx2"))
    }

    impl Decoded {
        pub fn new(cols: usize) -> Self {
            Self {
                vals: vec![0.0; cols],
                scales: Vec::new(),
            }
        }

        /// Fill `vals`/`scales` from one quantized row.
        pub fn decode(&mut self, ty: GgmlType, row: &[u8]) {
            self.scales.clear();
            match ty {
                GgmlType::Q8_0 => {
                    let (blocks, _) = row.as_chunks::<34>();
                    for (b, block) in blocks.iter().enumerate() {
                        let d =
                            half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                        for (i, &q) in block[2..34].iter().enumerate() {
                            self.vals[b * 32 + i] = (q as i8) as f32;
                        }
                        self.scales.push(d);
                    }
                }
                GgmlType::IQ3_XXS => {
                    use crate::iq_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS};
                    let (blocks, _) = row.as_chunks::<98>();
                    for (b, block) in blocks.iter().enumerate() {
                        let d =
                            half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                        let qs = &block[2..66];
                        let signs_all = &block[66..98];
                        for ib32 in 0..8usize {
                            let aux = u32::from_le_bytes(
                                signs_all[4 * ib32..4 * ib32 + 4].try_into().unwrap(),
                            );
                            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                            for l in 0..4usize {
                                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] as i32;
                                let g1 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize];
                                let g2 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize];
                                let bytes = (g1 as u64) | ((g2 as u64) << 32);
                                let base = b * 256 + ib32 * 32 + l * 8;
                                for k in 0..8usize {
                                    let mag = ((bytes >> (8 * k)) & 0xFF) as f32;
                                    let sgn = if (signs >> k) & 1 != 0 { -1.0 } else { 1.0 };
                                    self.vals[base + k] = mag * sgn;
                                }
                            }
                            self.scales.push(db);
                        }
                    }
                }
                _ => unreachable!("lattice::Decoded::decode called for an unsupported type"),
            }
        }

        /// `slot[t] = dot(row, xs[t])` for every token, in `dot_row`'s order.
        pub fn dot_chunk(&self, xs: &[f32], cols: usize, slot: &mut [f32]) {
            let groups = cols / GROUP;
            debug_assert_eq!(self.scales.len(), groups);
            #[cfg(target_arch = "x86_64")]
            let wide = avx2();
            #[cfg(not(target_arch = "x86_64"))]
            let wide = false;
            for (t, o) in slot.iter_mut().enumerate() {
                let x = &xs[t * cols..(t + 1) * cols];
                let mut total = 0.0f32;
                for g in 0..groups {
                    let v = &self.vals[g * GROUP..(g + 1) * GROUP];
                    let xg = &x[g * GROUP..(g + 1) * GROUP];
                    let sum = {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if wide {
                                unsafe { group_dot_avx2(v, xg) }
                            } else {
                                group_dot(v, xg)
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let _ = wide;
                            group_dot(v, xg)
                        }
                    };
                    total += sum * self.scales[g];
                }
                *o = total;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use half::f16;

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    #[test]
    fn f32_matvec_matches_a_hand_product() {
        let w = Qt::from_parts(
            GgmlType::F32,
            2,
            3,
            f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        )
        .unwrap();
        let mut out = [0.0; 2];
        w.matvec(&[1.0, 1.0, 1.0], &mut out);
        assert_eq!(out, [6.0, 15.0]);
        w.matvec(&[1.0, 0.0, 0.0], &mut out);
        assert_eq!(out, [1.0, 4.0]);
    }

    #[test]
    fn f16_matvec_dequantizes_on_the_fly() {
        let data: Vec<u8> = [0.5f32, -1.0, 2.0]
            .iter()
            .flat_map(|f| f16::from_f32(*f).to_bits().to_le_bytes())
            .collect();
        let w = Qt::from_parts(GgmlType::F16, 1, 3, data).unwrap();
        let mut out = [0.0; 1];
        w.matvec(&[2.0, 2.0, 1.0], &mut out);
        assert_eq!(out, [1.0 - 2.0 + 2.0]);
    }

    #[test]
    fn q8_0_matvec_dots_each_block() {
        // one row of 32 values: d = 1.0, q = 1..=32
        let mut data = Vec::new();
        data.extend_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
        for i in 1..=32i8 {
            data.push(i as u8);
        }
        let w = Qt::from_parts(GgmlType::Q8_0, 1, 32, data).unwrap();
        let mut out = [0.0; 1];
        w.matvec(&[1.0; 32], &mut out);
        assert_eq!(out[0], (1..=32).map(|i| i as f32).sum::<f32>());
    }

    #[test]
    fn q4_k_matvec_reads_the_right_sub_block() {
        // same block as the q4_k dequant test: sub-block 0 values are
        // 1*3 - 0.5*2 = 2.0, sub-block 1 values are 1*2*5 = 10.0, rest 0.
        let mut block = vec![0u8; 144];
        block[0..2].copy_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        block[4] = 1;
        block[5] = 2;
        block[8] = 2;
        for q in &mut block[16..48] {
            *q = 0x53;
        }
        let w = Qt::from_parts(GgmlType::Q4_K, 1, 256, block).unwrap();
        let mut out = [0.0; 1];
        w.matvec(&[1.0; 256], &mut out);
        assert_eq!(out[0], 32.0 * 2.0 + 32.0 * 10.0);
    }

    #[test]
    fn row_dequantizes_one_row_only() {
        let w = Qt::from_parts(
            GgmlType::F32,
            2,
            3,
            f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        )
        .unwrap();
        let mut out = [0.0; 3];
        w.row(1, &mut out);
        assert_eq!(out, [4.0, 5.0, 6.0]);
    }

    #[test]
    fn matvec_rows_reads_a_window_of_rows() {
        let w = Qt::from_parts(
            GgmlType::F32,
            3,
            2,
            f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        )
        .unwrap();
        let mut out = [0.0; 2];
        w.matvec_rows(1, &[1.0, 1.0], &mut out);
        assert_eq!(out, [7.0, 11.0]);
    }

    /// The batched projection must be the per-row matvec, row for row: chunked
    /// prefill relies on that being exact, not approximate.
    #[test]
    fn matmul_matches_a_loop_of_matvecs() {
        let w = Qt::from_parts(
            GgmlType::F32,
            3,
            2,
            f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        )
        .unwrap();
        let xs = [1.0f32, 1.0, 2.0, 0.0, 0.0, 3.0];
        let mut batched = [0.0f32; 9];
        w.matmul(&xs, 3, &mut batched);
        let mut one = [0.0f32; 3];
        for t in 0..3 {
            w.matvec(&xs[2 * t..2 * t + 2], &mut one);
            for r in 0..3 {
                assert_eq!(batched[t * 3 + r], one[r], "row {r} of token {t}");
            }
        }
    }

    /// A row window of the batched projection matches the same window of the
    /// per-row matvec (the expert-stacked layout reads through it).
    #[test]
    fn matmul_rows_window_matches_matvec_rows() {
        let w = Qt::from_parts(
            GgmlType::F32,
            3,
            2,
            f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        )
        .unwrap();
        let xs = [1.0f32, 1.0, 0.0, 2.0];
        let mut batched = [0.0f32; 4];
        w.matmul_rows(1, 2, &xs, 2, &mut batched);
        let mut one = [0.0f32; 2];
        for t in 0..2 {
            w.matvec_rows(1, &xs[2 * t..2 * t + 2], &mut one);
            assert_eq!(&batched[2 * t..2 * t + 2], &one[..]);
        }
    }

    #[test]
    fn rejects_data_of_the_wrong_size() {
        assert!(Qt::from_parts(GgmlType::Q8_0, 1, 32, vec![0; 33]).is_none());
    }

    /// Deterministic pseudo-random bytes: every value is a legal encoding for
    /// the block formats under test (all of them decode any byte pattern).
    fn noise(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as u8
            })
            .collect()
    }

    /// Kernel-level equivalence gate for the dequantize-once batched kernel:
    /// `matmul_rows` must equal a loop of `matvec_rows` bit for bit, for every
    /// chunk size including ragged ones, over a row window.
    #[test]
    fn dequant_once_matmul_matches_a_loop_of_matvecs() {
        let cols = 256usize;
        let rows = 3usize;
        for (ty, seed) in [
            (GgmlType::IQ3_XXS, 7u32),
            (GgmlType::Q8_0, 11),
            (GgmlType::Q5_K, 13),
            (GgmlType::Q6_K, 17),
            (GgmlType::IQ4_XS, 19),
            (GgmlType::F32, 23),
        ] {
            let (be, bb) = ty.block();
            assert_eq!(cols % be, 0);
            let row_bytes = (cols / be) * bb;
            let w = Qt::from_parts(ty, rows, cols, noise(row_bytes * rows, seed)).unwrap();
            for tokens in 1..=5usize {
                let xs: Vec<f32> = (0..tokens * cols)
                    .map(|i| ((i * 37 + 11) % 29) as f32 * 0.0625 - 0.5)
                    .collect();
                let mut batched = vec![0.0f32; tokens * 2];
                w.matmul_rows(1, 2, &xs, tokens, &mut batched);
                let mut one = vec![0.0f32; 2];
                for t in 0..tokens {
                    w.matvec_rows(1, &xs[t * cols..(t + 1) * cols], &mut one);
                    for r in 0..2 {
                        assert_eq!(
                            batched[t * 2 + r].to_bits(),
                            one[r].to_bits(),
                            "{ty:?} row {r} of token {t} of {tokens}"
                        );
                    }
                }
            }
        }
    }

    /// The lattice fast path must actually be taken for the types it claims:
    /// decoding a row and dotting it from the buffer has to match `dot_row`
    /// exactly, including the group-scale boundary.
    #[test]
    fn lattice_matches_dot_row() {
        let cols = 512usize;
        for (ty, seed) in [(GgmlType::IQ3_XXS, 29u32), (GgmlType::Q8_0, 31)] {
            assert!(lattice::supported(ty));
            let (be, bb) = ty.block();
            let row_bytes = (cols / be) * bb;
            let row = noise(row_bytes, seed);
            let mut deq = lattice::Decoded::new(cols);
            deq.decode(ty, &row);
            for tokens in [1usize, 3] {
                let xs: Vec<f32> = (0..tokens * cols)
                    .map(|i| ((i * 53 + 7) % 31) as f32 * 0.03125 - 0.25)
                    .collect();
                let mut got = vec![0.0f32; tokens];
                deq.dot_chunk(&xs, cols, &mut got);
                for t in 0..tokens {
                    let want = dot_row(ty, &row, &xs[t * cols..(t + 1) * cols]);
                    assert_eq!(
                        got[t].to_bits(),
                        want.to_bits(),
                        "{ty:?} token {t} of {tokens}"
                    );
                }
            }
        }
    }

    /// Kernel-level check that the batched projection really shares the weight
    /// row across the chunk: time one matvec per chunk row versus one matmul
    /// over the chunk, on the same tensor.
    ///
    /// ```text
    /// cargo test --release --lib matmul_bench -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "timing probe, not a correctness gate"]
    fn matmul_bench() {
        // 4096 x 4096 Q8_0: 16 MiB of weights, the size of a small projection.
        let rows = 4096;
        let cols = 4096;
        let blocks = cols / 32;
        let mut data = Vec::with_capacity(rows * blocks * 34);
        for r in 0..rows {
            for b in 0..blocks {
                let d = f16::from_f32(0.01 + (r % 7) as f32 * 0.001);
                data.extend_from_slice(&d.to_bits().to_le_bytes());
                for i in 0..32u8 {
                    data.push((i as i32 - 16 + (b % 5) as i32) as u8);
                }
            }
        }
        let w = Qt::from_parts(GgmlType::Q8_0, rows, cols, data).unwrap();
        let tokens = 64;
        let xs: Vec<f32> = (0..tokens * cols)
            .map(|i| ((i * 37) % 19) as f32 * 0.01)
            .collect();

        let mut out = vec![0.0f32; tokens * rows];
        let t0 = std::time::Instant::now();
        for t in 0..tokens {
            w.matvec_rows(
                0,
                &xs[t * cols..(t + 1) * cols],
                &mut out[t * rows..(t + 1) * rows],
            );
        }
        let looped = t0.elapsed().as_secs_f64();

        let mut batched = vec![0.0f32; tokens * rows];
        let t1 = std::time::Instant::now();
        w.matmul(&xs, tokens, &mut batched);
        let one = t1.elapsed().as_secs_f64();

        assert_eq!(out, batched, "the two paths must agree exactly");
        println!(
            "{tokens} rows x {rows}x{cols} Q8_0: {} matvecs {looped:.3}s ({:.1} MB/s), \
             one matmul {one:.3}s ({:.1} MB/s), speedup {:.2}x",
            tokens,
            tokens as f64 * 16.0 / looped,
            tokens as f64 * 16.0 / one,
            looped / one
        );
    }
}
