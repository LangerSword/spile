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
        for (t, row) in out.chunks_exact_mut(rows).enumerate() {
            for (r, o) in row.iter_mut().enumerate() {
                *o = tmp[r * tokens + t];
            }
        }
    }

    /// Batched matvec over the whole tensor ([`Qt::matmul_rows`] from row 0).
    pub fn matmul(&self, xs: &[f32], tokens: usize, out: &mut [f32]) {
        self.matmul_rows(0, self.rows, xs, tokens, out);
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
