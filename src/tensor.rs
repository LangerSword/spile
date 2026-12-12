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

    #[test]
    fn rejects_data_of_the_wrong_size() {
        assert!(Qt::from_parts(GgmlType::Q8_0, 1, 32, vec![0; 33]).is_none());
    }
}
