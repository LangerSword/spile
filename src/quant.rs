//! Quantized tensor formats and dequantizers.

use half::f16;

use crate::iq_tables::KVALUES_IQ4NL;

/// The GGML tensor types this engine understands, by their on-disk id.
#[allow(non_camel_case_types)] // names follow ggml's own type names
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ3_XXS,
    IQ4_NL,
    IQ4_XS,
}

impl GgmlType {
    pub fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            18 => Self::IQ3_XXS,
            20 => Self::IQ4_NL,
            23 => Self::IQ4_XS,
            30 => Self::BF16,
            _ => return None,
        })
    }

    /// Parse a type name such as "Q8_0" or "iq3_xxs".
    pub fn from_name(name: &str) -> Option<Self> {
        let want = name.trim().to_ascii_uppercase();
        (0..=64)
            .filter_map(Self::from_id)
            .find(|t| t.name().eq_ignore_ascii_case(&want))
    }

    pub fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::IQ3_XXS => 18,
            Self::IQ4_NL => 20,
            Self::IQ4_XS => 23,
            Self::BF16 => 30,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q8_0 => "Q8_0",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ4_XS => "IQ4_XS",
            Self::BF16 => "BF16",
        }
    }

    /// (elements, bytes) of one storage block.
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 => (1, 2),
            Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q8_0 => (32, 34),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
            Self::IQ3_XXS => (256, 98),
            Self::IQ4_NL => (32, 18),
            Self::IQ4_XS => (256, 136),
        }
    }

    /// Bytes needed for `n` elements, when `n` covers whole blocks.
    pub fn n_bytes_for(self, n: usize) -> Option<usize> {
        let (be, bb) = self.block();
        if !n.is_multiple_of(be) {
            return None;
        }
        Some(n / be * bb)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum QuantError {
    UnsupportedType(u32),
    BadLength { expected: usize, got: usize },
}

impl std::fmt::Display for QuantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedType(id) => write!(f, "unsupported tensor type id {id}"),
            Self::BadLength { expected, got } => {
                write!(f, "tensor data is {got} bytes, expected {expected}")
            }
        }
    }
}

impl std::error::Error for QuantError {}

/// Dequantize `src` (whole blocks of `ty`) into `dst` as f32.
pub fn dequantize(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    let (be, bb) = ty.block();
    if !dst.len().is_multiple_of(be) || src.len() != dst.len() / be * bb {
        return Err(QuantError::BadLength {
            expected: dst.len() / be * bb,
            got: src.len(),
        });
    }
    match ty {
        GgmlType::F32 => {
            let (words, rem) = src.as_chunks::<4>();
            debug_assert!(rem.is_empty());
            for (o, c) in dst.iter_mut().zip(words) {
                *o = f32::from_le_bytes(*c);
            }
        }
        GgmlType::F16 => {
            let (words, rem) = src.as_chunks::<2>();
            debug_assert!(rem.is_empty());
            for (o, c) in dst.iter_mut().zip(words) {
                *o = f16::from_bits(u16::from_le_bytes(*c)).to_f32();
            }
        }
        GgmlType::BF16 => {
            let (words, rem) = src.as_chunks::<2>();
            debug_assert!(rem.is_empty());
            for (o, c) in dst.iter_mut().zip(words) {
                *o = f32::from_bits((u16::from_le_bytes(*c) as u32) << 16);
            }
        }
        GgmlType::Q4_0 => dequant_q4_0(src, dst),
        GgmlType::Q8_0 => dequant_q8_0(src, dst),
        GgmlType::Q4_K => dequant_q4_k(src, dst),
        GgmlType::Q5_K => dequant_q5_k(src, dst),
        GgmlType::Q6_K => dequant_q6_k(src, dst),
        GgmlType::IQ3_XXS => dequant_iq3_xxs(src, dst),
        GgmlType::IQ4_NL => dequant_iq4_nl(src, dst),
        GgmlType::IQ4_XS => dequant_iq4_xs(src, dst),
    }
    Ok(())
}

/// Dot product of one block (`src`) with `x`, without materializing the
/// dequantized values. The arithmetic per block is the same as `dequantize`
/// followed by a dot product.
pub fn dot(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    let (be, bb) = ty.block();
    assert_eq!(src.len(), bb);
    assert_eq!(x.len(), be);
    match ty {
        GgmlType::F32 => src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(x)
            .map(|(c, v)| f32::from_le_bytes(*c) * v)
            .sum(),
        GgmlType::F16 => src
            .as_chunks::<2>()
            .0
            .iter()
            .zip(x)
            .map(|(c, v)| f16::from_bits(u16::from_le_bytes(*c)).to_f32() * v)
            .sum(),
        GgmlType::BF16 => src
            .as_chunks::<2>()
            .0
            .iter()
            .zip(x)
            .map(|(c, v)| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16) * v)
            .sum(),
        GgmlType::Q4_0 => {
            let d = f16::from_bits(u16::from_le_bytes([src[0], src[1]])).to_f32();
            let mut sum = 0.0;
            for (j, &q) in src[2..18].iter().enumerate() {
                sum += (d * ((q & 0xF) as i32 - 8) as f32) * x[j];
            }
            for (j, &q) in src[2..18].iter().enumerate() {
                sum += (d * ((q >> 4) as i32 - 8) as f32) * x[j + 16];
            }
            sum
        }
        GgmlType::Q8_0 => {
            let d = f16::from_bits(u16::from_le_bytes([src[0], src[1]])).to_f32();
            let mut sum = 0.0;
            for (j, &q) in src[2..34].iter().enumerate() {
                sum += (d * (q as i8) as f32) * x[j];
            }
            sum
        }
        GgmlType::Q4_K => {
            let d = f16::from_bits(u16::from_le_bytes([src[0], src[1]])).to_f32();
            let dmin = f16::from_bits(u16::from_le_bytes([src[2], src[3]])).to_f32();
            let scales = &src[4..16];
            let qs = &src[16..144];
            let mut sum = 0.0;
            let mut is = 0usize;
            for (g, j) in (0..256).step_by(64).enumerate() {
                let (sc0, m0) = get_scale_min_k4(is, scales);
                let (sc1, m1) = get_scale_min_k4(is + 1, scales);
                let d1 = d * sc0 as f32;
                let n1 = dmin * m0 as f32;
                let d2 = d * sc1 as f32;
                let n2 = dmin * m1 as f32;
                let q = &qs[g * 32..g * 32 + 32];
                for l in 0..32 {
                    sum += (d1 * (q[l] & 0xF) as f32 - n1) * x[j + l];
                }
                for l in 0..32 {
                    sum += (d2 * (q[l] >> 4) as f32 - n2) * x[j + 32 + l];
                }
                is += 2;
            }
            sum
        }
        GgmlType::Q5_K => {
            let mut scratch = [0.0f32; 256];
            dequant_q5_k(src, &mut scratch);
            let mut sum = 0.0;
            for (w, v) in scratch.iter().zip(x) {
                sum += w * v;
            }
            sum
        }
        GgmlType::Q6_K => {
            // No SIMD path: dequantize in place order, then dot, so this is
            // exactly the dequantize-then-dot result.
            let mut scratch = [0.0f32; 256];
            dequant_q6_k(src, &mut scratch);
            let mut sum = 0.0;
            for (w, v) in scratch.iter().zip(x) {
                sum += w * v;
            }
            sum
        }
        GgmlType::IQ3_XXS => {
            let mut scratch = [0.0f32; 256];
            dequant_iq3_xxs(src, &mut scratch);
            let mut sum = 0.0;
            for (w, v) in scratch.iter().zip(x) {
                sum += w * v;
            }
            sum
        }
        GgmlType::IQ4_NL => {
            let d = f16::from_bits(u16::from_le_bytes([src[0], src[1]])).to_f32();
            let mut sum = 0.0;
            for (j, &q) in src[2..18].iter().enumerate() {
                sum += (d * KVALUES_IQ4NL[(q & 0xF) as usize] as f32) * x[j];
            }
            for (j, &q) in src[2..18].iter().enumerate() {
                sum += (d * KVALUES_IQ4NL[(q >> 4) as usize] as f32) * x[j + 16];
            }
            sum
        }
        GgmlType::IQ4_XS => {
            let mut scratch = [0.0f32; 256];
            dequant_iq4_xs(src, &mut scratch);
            let mut sum = 0.0;
            for (w, v) in scratch.iter().zip(x) {
                sum += w * v;
            }
            sum
        }
    }
}

/// Whole-row dot: uses AVX2 kernels when the CPU has them, else [`dot_row_scalar`].
/// `row` is one row of a tensor of type `ty`; `x` has one value per column.
pub fn dot_row(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        match ty {
            GgmlType::Q8_0 => return unsafe { dot_q8_0_avx2(row, x) },
            GgmlType::Q4_0 => return unsafe { dot_q4_0_avx2(row, x) },
            GgmlType::Q4_K => return unsafe { dot_q4_k_avx2(row, x) },
            GgmlType::IQ3_XXS => return unsafe { dot_iq3_xxs_avx2(row, x) },
            GgmlType::IQ4_XS => return unsafe { dot_iq4_xs_avx2(row, x) },
            GgmlType::Q5_K => return unsafe { dot_q5_k_avx2(row, x) },
            GgmlType::Q6_K => return unsafe { dot_q6_k_avx2(row, x) },
            _ => {}
        }
    }
    dot_row_scalar(ty, row, x)
}

thread_local! {
    /// Decode buffer for [`dot_row_scalar`], so the portable path does not
    /// allocate one entry per row.
    static LATTICE_SCRATCH:
        std::cell::RefCell<Option<crate::tensor::lattice::Decoded>> =
        const { std::cell::RefCell::new(None) };
}

/// One row through the lattice plan, reusing this thread's decode buffer.
fn lattice_dot_row(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
    LATTICE_SCRATCH.with(|cell| {
        let mut cell = cell.borrow_mut();
        let slot = match cell.as_mut() {
            Some(d) if d.vals.len() == x.len() => d,
            _ => {
                *cell = Some(crate::tensor::lattice::Decoded::new(x.len()));
                cell.as_mut().expect("just filled")
            }
        };
        slot.decode(ty, row);
        let mut out = [0.0f32; 1];
        slot.dot_chunk(x, x.len(), &mut out);
        out[0]
    })
}

/// [`dot_row`] without the AVX2 kernels: the portable path.
///
/// The six types whose reduction plan lives in [`crate::tensor::lattice`] go
/// through that plan instead of a second, independently-written scalar decoder.
/// The lattice decode is the bit-exact model of the AVX2 kernels, so a host
/// without AVX2 now returns the bits the AVX2 path would, not merely a close
/// value - one decoder for the type, not two that can drift apart.
pub(crate) fn dot_row_scalar(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
    if crate::tensor::lattice::supported(ty) {
        return lattice_dot_row(ty, row, x);
    }
    // One-element blocks (F32/F16/BF16) would otherwise pay a dequantize
    // call plus bounds checks per multiply -- the beta_alpha and router
    // matvecs measured 47x slower that way. Unroll eight at a time.
    if matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
        let conv = |bytes: &[u8]| -> f32 {
            match ty {
                GgmlType::F32 => f32::from_le_bytes(bytes.try_into().unwrap()),
                GgmlType::F16 => half::f16::from_le_bytes(bytes.try_into().unwrap()).to_f32(),
                _ => f32::from_bits((u16::from_le_bytes(bytes.try_into().unwrap()) as u32) << 16),
            }
        };
        let step = ty.block().1;
        let mut acc = [0f32; 8];
        let mut done = 0;
        for (wb, xb) in row.chunks_exact(step * 8).zip(x.as_chunks::<8>().0.iter()) {
            for k in 0..8 {
                acc[k] += conv(&wb[k * step..(k + 1) * step]) * xb[k];
            }
            done += 8;
        }
        let mut sum: f32 = acc.iter().sum();
        for (i, &xv) in x[done..].iter().enumerate() {
            sum += conv(&row[(done + i) * step..(done + i + 1) * step]) * xv;
        }
        return sum;
    }
    let (be, bb) = ty.block();
    let mut sum = 0.0;
    for b in 0..x.len() / be {
        sum += dot(ty, &row[b * bb..(b + 1) * bb], &x[b * be..(b + 1) * be]);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
fn avx2_available() -> bool {
    use std::sync::OnceLock;
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| std::is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q8_0_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
    let mut total = 0.0;
    let (blocks, _) = row.as_chunks::<34>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let xs = &x[b * 32..(b + 1) * 32];
        let mut acc = _mm256_setzero_ps();
        for j in (0..32).step_by(8) {
            let q = _mm_loadl_epi64(block[2 + j..].as_ptr() as *const __m128i);
            let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
            let xv = _mm256_loadu_ps(xs[j..].as_ptr());
            acc = _mm256_add_ps(acc, _mm256_mul_ps(qf, xv));
        }
        total += hsum(acc) * d;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4_0_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
    let eight = _mm256_set1_ps(8.0);
    let mut total = 0.0;
    let (blocks, _) = row.as_chunks::<18>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let xs = &x[b * 32..(b + 1) * 32];
        let qs = _mm_loadu_si128(block[2..].as_ptr() as *const __m128i);
        let lo = _mm_and_si128(qs, _mm_set1_epi8(0x0F));
        let hi = _mm_and_si128(_mm_srli_epi16(qs, 4), _mm_set1_epi8(0x0F));
        // Two 8-value halves per nibble plane, kept in registers: converting
        // them straight from the 128-bit value avoids a store-forward stall.
        let mut acc = _mm256_setzero_ps();
        for (j, (lv, hv)) in [(lo, hi), (_mm_srli_si128(lo, 8), _mm_srli_si128(hi, 8))]
            .into_iter()
            .enumerate()
        {
            let lf = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lv)), eight);
            let xv = _mm256_loadu_ps(xs[j * 8..].as_ptr());
            acc = _mm256_add_ps(acc, _mm256_mul_ps(lf, xv));
            let hf = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hv)), eight);
            let xv = _mm256_loadu_ps(xs[16 + j * 8..].as_ptr());
            acc = _mm256_add_ps(acc, _mm256_mul_ps(hf, xv));
        }
        total += hsum(acc) * d;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4_k_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
    let low_mask = _mm_set1_epi8(0x0F);
    let mut total = 0.0;
    let (blocks, _) = row.as_chunks::<144>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
        let scales = &block[4..16];
        let qs = &block[16..144];
        let xs = &x[b * 256..(b + 1) * 256];
        let mut is = 0usize;
        for (g, j) in (0..256).step_by(64).enumerate() {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            let d1 = _mm256_set1_ps(d * sc0 as f32);
            let n1 = _mm256_set1_ps(dmin * m0 as f32);
            let d2 = _mm256_set1_ps(d * sc1 as f32);
            let n2 = _mm256_set1_ps(dmin * m1 as f32);
            let q = &qs[g * 32..g * 32 + 32];
            let mut acc_lo = _mm256_setzero_ps();
            let mut acc_hi = _mm256_setzero_ps();
            for l in (0..32).step_by(8) {
                let qv = _mm_loadl_epi64(q.as_ptr().add(l) as *const __m128i);
                let lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(qv, low_mask)));
                let hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(
                    _mm_srli_epi16(qv, 4),
                    low_mask,
                )));
                let xl = _mm256_loadu_ps(xs[j + l..].as_ptr());
                let xh = _mm256_loadu_ps(xs[j + 32 + l..].as_ptr());
                acc_lo = _mm256_add_ps(
                    acc_lo,
                    _mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(d1, lo), n1), xl),
                );
                acc_hi = _mm256_add_ps(
                    acc_hi,
                    _mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(d2, hi), n2), xh),
                );
            }
            total += hsum(_mm256_add_ps(acc_lo, acc_hi));
            is += 2;
        }
    }
    total
}

/// IQ3_XXS: 256 values per 98-byte block. Per 32-value group the scalar path
/// unpacks a 4-bit group scale and four 7-bit sign masks, then multiplies the
/// 4-byte grid entry of two index bytes by the signs. The grid lookups stay
/// scalar (each byte pair indexes a 256-entry table), but the sign
/// application, the group scale and the dot with `x` run 8 lanes at a time:
/// the two grid words of an 8-value slice assemble into one vector, masked
/// lane-wise by +-1 built from the sign byte.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_iq3_xxs_avx2(row: &[u8], x: &[f32]) -> f32 {
    use crate::iq_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS};
    use std::arch::x86_64::*;
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
    // The grid table pre-widened to f32 lanes and the 256 sign masks as
    // lane-wise +-1: a chunk goes straight from three loads into the multiply.
    // A +-1.0 multiply is exact, so the f32 products and the summation tree
    // are unchanged; this replaces the compare/blend/multiply sign path.
    const fn grid_f32() -> [[f32; 4]; 256] {
        let mut t = [[0.0f32; 4]; 256];
        let mut i = 0;
        while i < 256 {
            let b = IQ3XXS_GRID[i].to_le_bytes();
            t[i] = [b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32];
            i += 1;
        }
        t
    }
    const fn sign_f32() -> [[f32; 8]; 256] {
        let mut t = [[1.0f32; 8]; 256];
        let mut c = 0;
        while c < 256 {
            let mut j = 0;
            while j < 8 {
                if (c >> j) & 1 != 0 {
                    t[c][j] = -1.0;
                }
                j += 1;
            }
            c += 1;
        }
        t
    }
    static GRID: [[f32; 4]; 256] = grid_f32();
    static SIGNS: [[f32; 8]; 256] = sign_f32();
    let mut total = 0.0;
    let (blocks, _) = row.as_chunks::<98>();
    let nblocks = blocks.len();
    for (b, block) in blocks.iter().enumerate() {
        if b + 2 < nblocks {
            _mm_prefetch(row.as_ptr().add((b + 2) * 98) as *const i8, _MM_HINT_T0);
        }
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let qp = block.as_ptr().add(2);
        let sp = block.as_ptr().add(66);
        let xb = x.as_ptr().add(b * 256);
        for ib32 in 0..8usize {
            let aux = i32::from_le_bytes(*sp.add(4 * ib32).cast::<[u8; 4]>()) as u32;
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            let qs = qp.add(ib32 * 8);
            let mut acc = _mm256_setzero_ps();
            for l in 0..4usize {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let i1 = *qs.add(2 * l) as usize;
                let i2 = *qs.add(2 * l + 1) as usize;
                let q = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_loadu_ps(GRID[i1].as_ptr())),
                    _mm_loadu_ps(GRID[i2].as_ptr()),
                    1,
                );
                let sg = _mm256_loadu_ps(SIGNS[signs as usize].as_ptr());
                let qf = _mm256_mul_ps(q, sg);
                let xv = _mm256_loadu_ps(xb.add(ib32 * 32 + l * 8));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(qf, xv));
            }
            total += hsum(acc) * db;
        }
    }
    total
}

/// IQ4_XS: 256 values per 136-byte block. The eight group scales are unpacked
/// 8-wide in one go (low nibbles from the packed bytes, 2 high bits each from
/// the u16), then each 16-byte group of nibbles is decoded through the 16-entry
/// codebook with a byte shuffle and accumulated 8 lanes at a time - low
/// nibbles first, then high, in the scalar path's order.
///
/// The accumulator is a 16-add serial chain per block (each 8-lane add rounds),
/// so a single block leaves the FP pipes idle waiting on that chain. Two
/// adjacent blocks are therefore decoded side by side and the two independent
/// chains are interleaved in the instruction stream; `total` still takes the
/// per-block partial sums in block order, so the f32 summation tree - and the
/// bits - are exactly the single-block kernel's. (Four blocks were measured
/// too - see `tests::iq4_variants::four_block` - and came out neutral, so the
/// shipped width stays at two.)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_iq4_xs_avx2(row: &[u8], x: &[f32]) -> f32 {
    use crate::iq_tables::KVALUES_IQ4NL;
    use std::arch::x86_64::*;
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
    let mut kv = [0u8; 16];
    for (k, v) in kv.iter_mut().zip(KVALUES_IQ4NL) {
        *k = v as u8;
    }
    let table = _mm_loadu_si128(kv.as_ptr() as *const __m128i);
    let low_mask = _mm_set1_epi8(0x0F);

    // One block's 256 products folded into the two 8-lane accumulators, in the
    // scalar order: per 32-value group the low nibbles (values 0..16) then the
    // high nibbles (16..32), 8 lanes at a time, low half before high half.
    macro_rules! block_accs {
        ($block:expr, $xp:expr) => {{
            let block: &[u8] = $block;
            let xp: *const f32 = $xp;
            let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            let scales_h = u16::from_le_bytes([block[2], block[3]]) as i32;
            let scales_l = u32::from_le_bytes(block[4..8].try_into().unwrap()) as i32;
            let qp = block.as_ptr().add(8);
            // One 8-lane unpack: lane ib is the full 6-bit scale of group ib.
            let sl = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(scales_l));
            let lo = _mm_and_si128(sl, _mm_set1_epi32(0x0F));
            let hi = _mm_and_si128(_mm_srli_epi32(sl, 4), _mm_set1_epi32(0x0F));
            let sh = _mm_and_si128(
                _mm_srlv_epi32(_mm_set1_epi32(scales_h), _mm_setr_epi32(0, 4, 8, 12)),
                _mm_set1_epi32(0x0F),
            );
            let evens = _mm_or_si128(lo, _mm_slli_epi32(_mm_and_si128(sh, _mm_set1_epi32(3)), 4));
            let odds = _mm_or_si128(
                hi,
                _mm_slli_epi32(_mm_and_si128(_mm_srli_epi32(sh, 2), _mm_set1_epi32(3)), 4),
            );
            let ls = _mm256_set_m128i(
                _mm_unpackhi_epi32(evens, odds),
                _mm_unpacklo_epi32(evens, odds),
            );
            let dlv = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_sub_epi32(ls, _mm256_set1_epi32(32))),
                _mm256_set1_ps(d),
            );
            let mut dl = [0.0f32; 8];
            _mm256_storeu_ps(dl.as_mut_ptr(), dlv);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            for ib in 0..8usize {
                let dlb = _mm256_set1_ps(dl[ib]);
                let qv = _mm_loadu_si128(qp.add(ib * 16) as *const __m128i);
                let vl = _mm_shuffle_epi8(table, _mm_and_si128(qv, low_mask));
                let vh = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(qv, 4), low_mask));
                let xb = xp.add(ib * 32);
                let a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vl));
                let b2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vl, 8)));
                let c = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vh));
                let e = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vh, 8)));
                acc0 = _mm256_add_ps(
                    acc0,
                    _mm256_mul_ps(_mm256_mul_ps(a, dlb), _mm256_loadu_ps(xb)),
                );
                acc0 = _mm256_add_ps(
                    acc0,
                    _mm256_mul_ps(_mm256_mul_ps(b2, dlb), _mm256_loadu_ps(xb.add(8))),
                );
                acc1 = _mm256_add_ps(
                    acc1,
                    _mm256_mul_ps(_mm256_mul_ps(c, dlb), _mm256_loadu_ps(xb.add(16))),
                );
                acc1 = _mm256_add_ps(
                    acc1,
                    _mm256_mul_ps(_mm256_mul_ps(e, dlb), _mm256_loadu_ps(xb.add(24))),
                );
            }
            (acc0, acc1)
        }};
    }

    let mut total = 0.0;
    let (blocks, _) = row.as_chunks::<136>();
    let n = blocks.len();
    let xp = x.as_ptr();
    let mut b = 0;
    while b + 1 < n {
        if b + 8 < n {
            _mm_prefetch(row.as_ptr().add((b + 8) * 136) as *const i8, _MM_HINT_T0);
        }
        // Two independent chains, decoded together.
        let (a0, a1) = block_accs!(&blocks[b], xp.add(b * 256));
        let (c0, c1) = block_accs!(&blocks[b + 1], xp.add(b * 256 + 256));
        total += hsum(_mm256_add_ps(a0, a1));
        total += hsum(_mm256_add_ps(c0, c1));
        b += 2;
    }
    if b < n {
        let (a0, a1) = block_accs!(&blocks[b], xp.add(b * 256));
        total += hsum(_mm256_add_ps(a0, a1));
    }
    total
}

// ---------------------------------------------------------------------------
// Quantized activations (Q8_0 x) with int8 dot kernels.
//
// The shipped kernels keep `x` in f32 and multiply dequantized weights by it,
// one f32 multiply per value. Quantizing `x` to Q8_0 the way llama.cpp does
// (32-value blocks, one f32 scale per block, i8 quants) lets the per-value work
// become an 8-bit integer multiply-add: `psignb` + `maddubs_epi16` for the
// IQ3_XXS lattice, `madd_epi16` for the signed-codebook types. The block scale
// is applied once per 32 values in f32 afterwards.
//
// This is deliberately *not* bit-identical to `dot_row`: the integer path
// rounds `x` to 8 bits, so each element is off by at most half a quantum of
// `max|x_block|/127`, and the summation order differs. Callers opt in.
// ---------------------------------------------------------------------------

/// An activation vector quantized to Q8_0: 32 values per block, one f32 scale
/// per block, quants clamped to `[-127, 127]` so negation stays representable.
///
/// Build one per matvec ([`Q8Act::quantize`]) and reuse it across every row of
/// the matrix: the quantization cost is then amortized over the whole matvec,
/// which is the entire point of the trick.
#[derive(Clone, Debug)]
pub struct Q8Act {
    quants: Vec<i8>,
    scales: Vec<f32>,
    len: usize,
}

impl Q8Act {
    /// Quantize `x` into 32-value Q8_0 blocks. A trailing partial block is
    /// zero-padded, which cannot change a dot product.
    pub fn quantize(x: &[f32]) -> Self {
        let nblocks = x.len().div_ceil(32);
        let mut quants = vec![0i8; nblocks * 32];
        let mut scales = vec![0.0f32; nblocks];
        for (b, sc) in scales.iter_mut().enumerate() {
            let lo = b * 32;
            let hi = (lo + 32).min(x.len());
            let block = &x[lo..hi];
            let absmax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            // Same guard as ggml's quantize_row_q8_0: an all-zero block gets a
            // zero scale and zero quants rather than a NaN from 0 * inf.
            let d = absmax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            for (q, &v) in quants[lo..hi].iter_mut().zip(block) {
                *q = (v * id).round().clamp(-127.0, 127.0) as i8;
            }
            *sc = d;
        }
        Self {
            quants,
            scales,
            len: x.len(),
        }
    }

    /// Number of f32 values this activation represents.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of 32-value blocks (padded).
    pub fn blocks(&self) -> usize {
        self.scales.len()
    }

    pub fn quants(&self) -> &[i8] {
        &self.quants
    }

    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// The reconstructed f32 vector, i.e. what the integer kernels see.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.len];
        for (b, &d) in self.scales.iter().enumerate() {
            let lo = b * 32;
            let hi = (lo + 32).min(self.len);
            for (o, &q) in out[lo..hi].iter_mut().zip(&self.quants[lo..hi]) {
                *o = q as f32 * d;
            }
        }
        out
    }

    /// Largest per-element quantization error in the vector.
    pub fn max_abs_error(&self, x: &[f32]) -> f32 {
        let dq = self.dequantize();
        dq.iter()
            .zip(x)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()))
    }
}

/// Dot `row` (a tensor row of type `ty`) against a pre-quantized activation.
///
/// `None` when the type has no integer kernel or the shapes disagree, so a
/// caller can fall back to [`dot_row`].
pub fn dot_row_q8_act(ty: GgmlType, row: &[u8], act: &Q8Act) -> Option<f32> {
    let (be, bb) = ty.block();
    if !row.len().is_multiple_of(bb) || act.len() != row.len() / bb * be {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if avx512_q8_act_available() {
        return Some(unsafe {
            match ty {
                GgmlType::IQ3_XXS => q8_act_dot_iq3_xxs_avx512(row, act),
                GgmlType::IQ4_XS => q8_act_dot_iq4_xs_avx512(row, act),
                GgmlType::Q8_0 => q8_act_dot_q8_0_avx512(row, act),
                GgmlType::Q6_K => q8_act_dot_q6_k_avx512(row, act),
                GgmlType::Q5_K => q8_act_dot_q5_k_avx512(row, act),
                _ => return None,
            }
        });
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        return Some(unsafe {
            match ty {
                GgmlType::IQ3_XXS => q8_act_dot_iq3_xxs(row, act),
                GgmlType::IQ4_XS => q8_act_dot_iq4_xs(row, act),
                GgmlType::Q8_0 => q8_act_dot_q8_0(row, act),
                GgmlType::Q6_K => q8_act_dot_q6_k(row, act),
                GgmlType::Q5_K => q8_act_dot_q5_k(row, act),
                GgmlType::Q4_K => q8_act_dot_q4_k(row, act),
                _ => return None,
            }
        });
    }
    // Portable path: dequantize the activation and reuse the exact kernels.
    Some(dot_row(ty, row, &act.dequantize()))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

// The three kernels below share one shape: the integer madd produces an
// 8-lane i32 vector of partial sums over a 32-value group, that vector is
// converted to f32 and scaled by `weight_scale * act_scale` for the group,
// and it is folded into an f32 accumulator vector. Only the very last
// reduction is horizontal (one `hsum_ps` per row), so a group costs
// `cvtepi32_ps + mul + add` instead of a serial `vextracti128/hadd/hadd/
// cvtsi128` chain plus three scalar ops - the old shape spent more cycles
// reducing the group than computing it.

/// The 8-lane integer dot of one 32-value IQ3_XXS group.
///
/// `grid` bytes are magnitudes 0..62 (unsigned) and the sign mask comes from
/// the 7-bit code, so the mask goes on `x` via `psignb` and the magnitudes
/// stay the usable `maddubs` operand.
///
/// # Safety
/// AVX2; `qs` must point at this group's 8 grid indices and `xq` at its 32
/// activation quants.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn iq3_group_dots(
    sign: &[u64; 256],
    aux: u32,
    qs: *const u8,
    xq: *const i8,
) -> std::arch::x86_64::__m256i {
    use crate::iq_tables::IQ3XXS_GRID;
    use std::arch::x86_64::*;
    // Grid word `k` occupies bytes 4k..4k+4 of the 32-value vector, so the
    // eight words load straight into consecutive 32-bit lanes.
    let w = _mm256_setr_epi32(
        IQ3XXS_GRID[*qs as usize] as i32,
        IQ3XXS_GRID[*qs.add(1) as usize] as i32,
        IQ3XXS_GRID[*qs.add(2) as usize] as i32,
        IQ3XXS_GRID[*qs.add(3) as usize] as i32,
        IQ3XXS_GRID[*qs.add(4) as usize] as i32,
        IQ3XXS_GRID[*qs.add(5) as usize] as i32,
        IQ3XXS_GRID[*qs.add(6) as usize] as i32,
        IQ3XXS_GRID[*qs.add(7) as usize] as i32,
    );
    let sg = _mm256_setr_epi64x(
        sign[(aux & 127) as usize] as i64,
        sign[((aux >> 7) & 127) as usize] as i64,
        sign[((aux >> 14) & 127) as usize] as i64,
        sign[((aux >> 21) & 127) as usize] as i64,
    );
    let x = _mm256_loadu_si256(xq as *const __m256i);
    // grid is 0..62 and x is -127..127, so a pair sums to at most
    // 2*62*127 = 15748: `maddubs` cannot saturate i16 here.
    let pairs = _mm256_maddubs_epi16(w, _mm256_sign_epi8(x, sg));
    _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
}

/// The 32 signed codebook values of one IQ4_XS group, as an i8 vector.
///
/// Low nibbles (values 0..16) fill the low lane and high nibbles (16..32) the
/// high lane, so byte `i` of the result multiplies activation quant `i`.
///
/// # Safety
/// AVX2; `qp` must point at this group's 16 packed bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn iq4_group_values(
    qp: *const u8,
    table: std::arch::x86_64::__m256i,
    low_mask: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // One broadcast load feeds both nibble planes; the blend drops the low
    // nibbles into lane 0 and the high nibbles into lane 1, which is the
    // "values 0..16 then 16..32" order the dequantizer uses.
    let q = _mm256_broadcastsi128_si256(_mm_loadu_si128(qp as *const __m128i));
    let lo = _mm256_and_si256(q, low_mask);
    let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), low_mask);
    _mm256_shuffle_epi8(table, _mm256_blend_epi32(lo, hi, 0b1111_0000))
}

/// IQ3_XXS against a Q8_0 activation: 256 values per 98-byte block, eight
/// 32-value groups, one lattice scale `db` and one activation scale per group.
///
/// The lattice magnitudes are unsigned (0..62), so they go in as the u8
/// operand of `maddubs_epi16` while the sign mask is applied to the i8
/// activation with `psignb` - the sign of a product is symmetric, so flipping
/// x instead of w is free and keeps the madd usable. The 7-bit mask semantics
/// (bit j negates lattice byte j) are reproduced here, not copied as a table.
///
/// # Safety
/// The CPU must support AVX2 and `act` must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn q8_act_dot_iq3_xxs(row: &[u8], act: &Q8Act) -> f32 {
    use crate::iq_tables::KSIGNS_IQ2XS;
    use std::arch::x86_64::*;
    // 8 bytes of 0x01/0xff per 7-bit sign group: the byte form `psignb` wants.
    // The sign byte must come from `KSIGNS_IQ2XS`, which is a scatter table
    // (bit j of the index is *not* bit j of the mask), so the table is built
    // over the post-scatter byte: bit j still means "negate value j".
    const fn sign_bytes() -> [u64; 256] {
        let mut t = [0u64; 256];
        let mut c = 0;
        while c < 256 {
            let mask = if c < 128 { KSIGNS_IQ2XS[c] } else { 0 };
            let mut b = [1u8; 8];
            let mut j = 0;
            while j < 8 {
                if (mask >> j) & 1 != 0 {
                    b[j] = 0xff;
                }
                j += 1;
            }
            t[c] = u64::from_le_bytes(b);
            c += 1;
        }
        t
    }
    static SIGN: [u64; 256] = sign_bytes();
    let aq = act.quants().as_ptr();
    let ad = act.scales().as_ptr();
    let mut acc = _mm256_setzero_ps();
    let (blocks, _) = row.as_chunks::<98>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let qp = block.as_ptr().add(2);
        let sp = block.as_ptr().add(66);
        let xb = aq.add(b * 256);
        for ib32 in 0..8usize {
            let aux = u32::from_le_bytes(*sp.add(4 * ib32).cast::<[u8; 4]>());
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            let g = b * 8 + ib32;
            let dots = iq3_group_dots(&SIGN, aux, qp.add(ib32 * 8), xb.add(ib32 * 32));
            let scale = _mm256_set1_ps(db * *ad.add(g));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scale));
        }
    }
    hsum_ps(acc)
}

/// IQ4_XS against a Q8_0 activation: 136 bytes per block, 8 groups of 32 with
/// a 6-bit group scale `d*(ls-32)`. The 16-entry codebook is signed, so it goes
/// in as its magnitude (`abs_epi8`, <= 127) with the sign applied to the
/// activation, letting one `maddubs` cover a whole group; low nibbles
/// (values 0..16) fill the low lane and high nibbles (16..32) the high lane, as
/// in the dequantizer.
///
/// # Safety
/// The CPU must support AVX2 and `act` must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn q8_act_dot_iq4_xs(row: &[u8], act: &Q8Act) -> f32 {
    use crate::iq_tables::KVALUES_IQ4NL;
    use std::arch::x86_64::*;
    let mut kv = [0u8; 16];
    for (k, v) in kv.iter_mut().zip(KVALUES_IQ4NL) {
        *k = v as u8;
    }
    // The 16-entry codebook in both lanes, so a single 256-bit shuffle decodes
    // a whole group's 32 nibbles.
    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(kv.as_ptr() as *const __m128i));
    let low_mask = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let aq = act.quants().as_ptr();
    let ad = act.scales().as_ptr();
    let mut acc = _mm256_setzero_ps();
    let (blocks, _) = row.as_chunks::<136>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let scales_h = u16::from_le_bytes([block[2], block[3]]) as u32;
        let scales_l = u32::from_le_bytes(block[4..8].try_into().unwrap());
        let qp = block.as_ptr().add(8);
        for ib in 0..8usize {
            // Group scale: low nibble from scales_l byte ib/2, two high bits
            // from scales_h; both collapse to a shift by 4*ib and 2*ib.
            let ls = ((scales_l >> (4 * ib)) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            let g = b * 8 + ib;
            let w = iq4_group_values(qp.add(ib * 16), table, low_mask);
            let x = _mm256_loadu_si256(aq.add(g * 32) as *const __m256i);
            // The codebook is signed, so its magnitude is the unsigned operand
            // (`maddubs` wants u8 x i8) and its sign rides on `x` through
            // `psignb`: |codebook| <= 127 and |x| <= 127, so a pair sums to at
            // most 2*127*127 = 32258 and cannot saturate i16.
            let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
            let dots = _mm256_madd_epi16(pairs, ones);
            let scale = _mm256_set1_ps(dl * *ad.add(g));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scale));
        }
    }
    hsum_ps(acc)
}

/// Q8_0 weights against a Q8_0 activation: 34 bytes per block, one integer
/// dot per 32 values scaled by `d_w * d_act` (the delta/head path shape).
///
/// # Safety
/// The CPU must support AVX2 and `act` must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn q8_act_dot_q8_0(row: &[u8], act: &Q8Act) -> f32 {
    use std::arch::x86_64::*;
    let aq = act.quants().as_ptr();
    let ad = act.scales().as_ptr();
    let ones = _mm256_set1_epi16(1);
    // Two accumulators: the single `acc` chain would serialise one f32 add
    // (3 cycles) per 32 values, which is the whole budget for a block.
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (blocks, _) = row.as_chunks::<34>();
    let n = blocks.len();
    let mut b = 0;
    while b + 1 < n {
        // 32 quants per block: -128 is valid in the weights (never in the
        // activation), so the magnitude is the unsigned `maddubs` operand and
        // the weight's sign is applied to `x` - a pair of the extremes is
        // 2*128*127 = 32512, inside i16.
        let blk0 = &blocks[b];
        let blk1 = &blocks[b + 1];
        let d0 = f16::from_bits(u16::from_le_bytes([blk0[0], blk0[1]])).to_f32();
        let d1 = f16::from_bits(u16::from_le_bytes([blk1[0], blk1[1]])).to_f32();
        let w0 = _mm256_loadu_si256(blk0.as_ptr().add(2).cast::<__m256i>());
        let w1 = _mm256_loadu_si256(blk1.as_ptr().add(2).cast::<__m256i>());
        let x0 = _mm256_loadu_si256(aq.add(b * 32) as *const __m256i);
        let x1 = _mm256_loadu_si256(aq.add((b + 1) * 32) as *const __m256i);
        let p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x0, w0));
        let p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x1, w1));
        let s0 = _mm256_madd_epi16(p0, ones);
        let s1 = _mm256_madd_epi16(p1, ones);
        let k0 = _mm256_set1_ps(d0 * *ad.add(b));
        let k1 = _mm256_set1_ps(d1 * *ad.add(b + 1));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_cvtepi32_ps(s0), k0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_cvtepi32_ps(s1), k1));
        b += 2;
    }
    if b < n {
        let blk = &blocks[b];
        let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
        let w = _mm256_loadu_si256(blk.as_ptr().add(2).cast::<__m256i>());
        let x = _mm256_loadu_si256(aq.add(b * 32) as *const __m256i);
        let p = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
        let s = _mm256_madd_epi16(p, ones);
        let k = _mm256_set1_ps(d * *ad.add(b));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_cvtepi32_ps(s), k));
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

/// Q6_K against a Q8_0 activation: 210 bytes per block, 256 values in 16
/// signed subblocks of 16 (`q` in `[-32, 31]`, scale `d*sc_i`).
///
/// Every 32-value group is exactly one Q8_0 activation block and splits into
/// two subblocks: `maddubs` lanes 0..4 cover the first and lanes 4..8 the
/// second, so a two-broadcast scale vector applies both subblock scales in one
/// multiply and no subblock needs a horizontal reduction.
///
/// # Safety
/// The CPU must support AVX2 and `act` must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn q8_act_dot_q6_k(row: &[u8], act: &Q8Act) -> f32 {
    use std::arch::x86_64::*;
    let aq = act.quants().as_ptr();
    let ad = act.scales().as_ptr();
    let ones = _mm256_set1_epi16(1);
    let low4 = _mm256_set1_epi8(0x0F);
    let high2 = _mm256_set1_epi8(0x30);
    let c32 = _mm256_set1_epi8(32);
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (blocks, _) = row.as_chunks::<210>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[208], block[209]])).to_f32();
        let ql = block.as_ptr();
        let qh = block.as_ptr().add(128);
        let sc = block.as_ptr().add(192);
        for n in 0..2usize {
            let hw = _mm256_loadu_si256(qh.add(n * 32).cast::<__m256i>());
            // The two high quants bits of quarter q are bits 2q..2q+1 of
            // `qh[l]` and belong at bits 4..5 of the six-bit code, so a 16-bit
            // shift by `4-2q` parks them there (q=3 needs the mirror, `>>2`).
            // `high2` selects bits 4..5 only, which no shifted neighbouring
            // byte can reach.
            let h = [
                _mm256_and_si256(_mm256_slli_epi16(hw, 4), high2),
                _mm256_and_si256(_mm256_slli_epi16(hw, 2), high2),
                _mm256_and_si256(hw, high2),
                _mm256_and_si256(_mm256_srli_epi16(hw, 2), high2),
            ];
            for (q, hv) in h.iter().enumerate() {
                let lw = _mm256_loadu_si256(ql.add(n * 64 + (q & 1) * 32).cast::<__m256i>());
                let nib = if q < 2 {
                    _mm256_and_si256(lw, low4)
                } else {
                    _mm256_and_si256(_mm256_srli_epi16(lw, 4), low4)
                };
                // 0..63 then centred: Q6_K stores q-32 in six bits.
                let qu = _mm256_or_si256(nib, *hv);
                let qs = _mm256_sub_epi8(qu, c32);
                let g = b * 8 + n * 4 + q;
                let x = _mm256_loadu_si256(aq.add(g * 32).cast::<__m256i>());
                // |q| <= 32 and |x| <= 127, so a pair sums to <= 8128: no i16
                // saturation. The sign rides on `x` so `maddubs` stays exact.
                let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(qs), _mm256_sign_epi8(x, qs));
                let s = _mm256_madd_epi16(pairs, ones);
                let base = n * 8 + 2 * q;
                let k0 = d * (*sc.add(base) as i8) as f32 * *ad.add(g);
                let k1 = d * (*sc.add(base + 1) as i8) as f32 * *ad.add(g);
                let lo = _mm_set1_ps(k0);
                let k = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), _mm_set1_ps(k1), 1);
                let term = _mm256_mul_ps(_mm256_cvtepi32_ps(s), k);
                if q & 1 == 0 {
                    acc0 = _mm256_add_ps(acc0, term);
                } else {
                    acc1 = _mm256_add_ps(acc1, term);
                }
            }
        }
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

/// Q5_K against a Q8_0 activation: 176 bytes per block, 256 values in 8
/// unsigned subblocks of 32 (`q` in `[0, 31]`), each with a 6-bit scale and a
/// 6-bit min: `value = d*sc*q - dmin*m`.
///
/// The min term is `-dmin*m*Σx` over the subblock, so the kernel carries a
/// second integer dot of the activation against all-ones. Because `dmin*m` is
/// constant per 32-value subblock that correction stays vectorised - one
/// multiply per lane group, folded by the same final horizontal sum - so no
/// subblock needs its own reduction.
///
/// # Safety
/// The CPU must support AVX2 and `act` must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn q8_act_dot_q5_k(row: &[u8], act: &Q8Act) -> f32 {
    use std::arch::x86_64::*;
    let aq = act.quants().as_ptr();
    let ad = act.scales().as_ptr();
    let ones = _mm256_set1_epi16(1);
    let ones8 = _mm256_set1_epi8(1);
    let low4 = _mm256_set1_epi8(0x0F);
    let c16 = _mm256_set1_epi8(16);
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (blocks, _) = row.as_chunks::<176>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
        let scales = &block[4..16];
        let qh = block.as_ptr().add(16);
        let qs = block.as_ptr().add(48);
        let hw = _mm256_loadu_si256(qh.cast::<__m256i>());
        for g in 0..4usize {
            let (sc0, m0) = get_scale_min_k4(2 * g, scales);
            let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
            let ql = _mm256_loadu_si256(qs.add(g * 32).cast::<__m256i>());
            // The fifth bit of each value sits at bit 2g (low nibbles) or
            // 2g+1 (high nibbles) of `qh[l]`, worth 16 in the 5-bit code.
            let bit0 = _mm256_set1_epi8((1u8 << (2 * g)) as i8);
            let bit1 = _mm256_set1_epi8((2u8 << (2 * g)) as i8);
            let hi0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hw, bit0), bit0), c16);
            let hi1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hw, bit1), bit1), c16);
            let q0 = _mm256_or_si256(_mm256_and_si256(ql, low4), hi0);
            let q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), low4), hi1);
            for (qi, q) in [q0, q1].into_iter().enumerate() {
                let gi = b * 8 + 2 * g + qi;
                let adg = *ad.add(gi);
                let (sc, m) = if qi == 0 { (sc0, m0) } else { (sc1, m1) };
                let x = _mm256_loadu_si256(aq.add(gi * 32).cast::<__m256i>());
                // q is 0..31 unsigned and x is signed: `maddubs` takes it
                // directly, and a pair sums to <= 2*31*127 = 7874.
                let sq = _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), ones);
                // Lane sums of 4 activation values; `dmin*m` is uniform per
                // subblock, so the min term folds into the same 8 lanes.
                let sx = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x), ones);
                let kq = _mm256_set1_ps(d * sc as f32 * adg);
                let km = _mm256_set1_ps(dmin * m as f32 * adg);
                let term = _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(sq), kq),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(sx), km),
                );
                if qi == 0 {
                    acc0 = _mm256_add_ps(acc0, term);
                } else {
                    acc1 = _mm256_add_ps(acc1, term);
                }
            }
        }
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

/// Q4_K against a Q8_0 activation: 144 bytes per block, 256 values in eight
/// 32-value subblocks (`q` in `[0, 15]`, scale `d*sc_g`, min `dmin*m_g`).
///
/// Structurally [`q8_act_dot_q5_k`] without the high-bit plane: the two nibble
/// planes of a 64-value group are subblocks `2g` and `2g+1`, and every subblock
/// needs the same one-lane-wide correction for its min. Subblocks alternate
/// between `acc0` and `acc1` by parity and the result is `hsum(acc0 + acc1)`,
/// so a multi-activation kernel can mirror this chain exactly.
///
/// # Safety
/// The CPU must support AVX2 and `act` must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn q8_act_dot_q4_k(row: &[u8], act: &Q8Act) -> f32 {
    use std::arch::x86_64::*;
    let aq = act.quants().as_ptr();
    let ad = act.scales().as_ptr();
    let ones = _mm256_set1_epi16(1);
    let ones8 = _mm256_set1_epi8(1);
    let low4 = _mm256_set1_epi8(0x0F);
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (blocks, _) = row.as_chunks::<144>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
        let scales = &block[4..16];
        let qs = block.as_ptr().add(16);
        for g in 0..4usize {
            let (sc0, m0) = get_scale_min_k4(2 * g, scales);
            let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
            let ql = _mm256_loadu_si256(qs.add(g * 32).cast::<__m256i>());
            let q0 = _mm256_and_si256(ql, low4);
            let q1 = _mm256_and_si256(_mm256_srli_epi16(ql, 4), low4);
            for (qi, q) in [q0, q1].into_iter().enumerate() {
                let gi = b * 8 + 2 * g + qi;
                let adg = *ad.add(gi);
                let (sc, m) = if qi == 0 { (sc0, m0) } else { (sc1, m1) };
                let x = _mm256_loadu_si256(aq.add(gi * 32).cast::<__m256i>());
                // q is 0..15 unsigned and x is signed: `maddubs` takes it
                // directly, and a pair sums to <= 2*15*127 = 3810.
                let sq = _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), ones);
                let sx = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x), ones);
                let kq = _mm256_set1_ps(d * sc as f32 * adg);
                let km = _mm256_set1_ps(dmin * m as f32 * adg);
                let term = _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(sq), kq),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(sx), km),
                );
                if qi == 0 {
                    acc0 = _mm256_add_ps(acc0, term);
                } else {
                    acc1 = _mm256_add_ps(acc1, term);
                }
            }
        }
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

// ---------------------------------------------------------------------------
// AVX-512 + VNNI int8 kernels (`SPILE_QUANT_ACT=1` fast path).
//
// These are bit-exact with the AVX2 kernels above *by construction*:
//
// * Integer side: `vpdpbusd` accumulates four u8*i8 products straight into an
//   i32 lane - exactly the value `maddubs`+`madd` produce here, because no
//   pair sum in any of these kernels reaches the i16 limit (the tightest is
//   IQ4_XS at 2*127*127 = 32258 < 32767), so the saturating 16-bit step the
//   AVX2 path takes is a no-op. Every product still lands in the same i32 lane
//   for the same 4 activation values.
// * Float side: unchanged shape. A 512-bit register holds two consecutive
//   groups (lanes 0..7 = group 2k's eight i32 partial sums, 8..15 = group
//   2k+1's); the halves are split back out *before* the float math, so the
//   kernels keep the same 8-lane f32 accumulator(s), the same
//   `scale = weight_scale * act_scale` per group, the same add order and the
//   same final `hsum_ps` tree as AVX2. Adding the two groups into one 16-lane
//   accumulator instead would reorder the float adds and change the result.
// ---------------------------------------------------------------------------

/// True when the CPU itself has the AVX-512 int8 subset: F + BW + VL + VNNI.
///
/// This is a hardware question only; [`avx512_q8_act_available`] adds the
/// opt-in.
#[cfg(target_arch = "x86_64")]
fn avx512_q8_act_hw() -> bool {
    use std::sync::OnceLock;
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
    })
}

/// True when the AVX-512 int8 kernels should actually be used.
///
/// Opt-in via `SPILE_AVX512=1`, because on the target part (Tiger Lake i5-11400H)
/// the 512-bit path is not a win: measured single-thread GMAC/s AVX2 -> AVX-512
/// is IQ3_XXS 3.31 -> 3.56, IQ4_XS 14.99 -> 15.08, Q8_0 14.82 -> 15.80, Q6_K
/// 17.96 -> 17.82, Q5_K 13.33 -> 13.43, i.e. noise around parity. The default
/// therefore stays on AVX2 until a part where 512-bit pays for itself shows up.
/// `SPILE_AVX512=1` on hardware without AVX-512 still selects AVX2 rather than
/// taking a SIGILL.
#[cfg(target_arch = "x86_64")]
fn avx512_q8_act_available() -> bool {
    // Cached: `dot_row_q8_act` calls this per weight row, and an env lookup
    // there costs more than the dot itself.
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| avx512_q8_act_hw() && std::env::var("SPILE_AVX512").is_ok_and(|v| v == "1"))
}

/// The activation half of the [`dpbusd_precharge`] bias trick: a signed `i8`
/// activation as the *unsigned* operand `x + 128` (one `xor`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn act_biased(x: std::arch::x86_64::__m512i) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    _mm512_xor_si512(x, _mm512_set1_epi8(0x80u8 as i8))
}

/// `vpdpbusd` multiplies an **unsigned** first operand by a signed second one,
/// and these rows' weight operands are signed. Biasing the activations by +128
/// (`xor 0x80`, exact in u8) makes them unsigned, at the price of `128 * Σw`
/// added to every i32 lane. This is that correction *negated*, ready to be the
/// accumulator the dot starts from, so the lane sum is exactly `Σ x*w` - the
/// same i32 `maddubs` + `madd` produce - and it is paid once per weight operand
/// instead of once per activation (the sign trick's `vpmovb2m` + masked
/// `vpsubb` had to run per token, because `psignb` has no 512-bit form).
///
/// # Safety
/// AVX512F + BW; `w` is a full 64-byte weight vector (magnitudes <= 127).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dpbusd_precharge(w: std::arch::x86_64::__m512i) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let ones = _mm512_set1_epi16(1);
    let ones8 = _mm512_set1_epi8(1);
    // A four-value lane sum of signed weights is <= 508 in magnitude, so the
    // saturating `maddubs` step is exact here too.
    let s = _mm512_madd_epi16(_mm512_maddubs_epi16(ones8, w), ones);
    _mm512_slli_epi32(_mm512_sub_epi32(_mm512_setzero_si512(), s), 7)
}

/// 256-bit [`dpbusd_precharge`], for a kernel's odd tail block.
///
/// # Safety
/// AVX2 + AVX512VL/VNNI; `w` is a full 32-byte weight vector.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512vl,avx512vnni")]
unsafe fn dpbusd_precharge256(w: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let ones8 = _mm256_set1_epi8(1);
    let s = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, w), ones);
    _mm256_slli_epi32(_mm256_sub_epi32(_mm256_setzero_si256(), s), 7)
}

/// The 7-bit IQ3 sign codes as 0xff/0x00 bytes: `(mag ^ mask) - mask` is `-mag`
/// where the mask is 0xff and `mag` where it is 0x00, which turns a gathered
/// grid *magnitude* into the signed weight `vpdpbusd` wants, once per group.
#[cfg(target_arch = "x86_64")]
const fn iq3_neg_masks() -> [u64; 256] {
    use crate::iq_tables::KSIGNS_IQ2XS;
    let mut t = [0u64; 256];
    let mut c = 0;
    while c < 256 {
        let mask = if c < 128 { KSIGNS_IQ2XS[c] } else { 0 };
        let mut b = [0u8; 8];
        let mut j = 0;
        while j < 8 {
            if (mask >> j) & 1 != 0 {
                b[j] = 0xff;
            }
            j += 1;
        }
        t[c] = u64::from_le_bytes(b);
        c += 1;
    }
    t
}

/// Two 256-bit integer vectors into one 512-bit register (low half, high half).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn join512(
    lo: std::arch::x86_64::__m256i,
    hi: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1)
}

/// The high 256-bit half of a 512-bit register (AVX512F only, no DQ needed).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hi256(v: std::arch::x86_64::__m512i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    _mm512_extracti64x4_epi64(v, 1)
}

/// The high 256-bit half of a 512-bit float vector (via the integer cast so the
/// kernel set stays at AVX512F/BW/VL/VNNI).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn hi256_ps(v: std::arch::x86_64::__m512) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    _mm256_castsi256_ps(_mm512_extracti64x4_epi64(_mm512_castps_si512(v), 1))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn lo256_ps(v: std::arch::x86_64::__m512) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    _mm256_castsi256_ps(_mm512_castsi512_si256(_mm512_castps_si512(v)))
}

/// The AVX2 kernel's 8-byte sign mask table, rebuilt here so the AVX-512 kernel
/// does not have to reach into the AVX2 kernel's body.
#[cfg(target_arch = "x86_64")]
const fn iq3_sign_bytes() -> [u64; 256] {
    use crate::iq_tables::KSIGNS_IQ2XS;
    let mut t = [0u64; 256];
    let mut c = 0;
    while c < 256 {
        let mask = if c < 128 { KSIGNS_IQ2XS[c] } else { 0 };
        let mut b = [1u8; 8];
        let mut j = 0;
        while j < 8 {
            if (mask >> j) & 1 != 0 {
                b[j] = 0xff;
            }
            j += 1;
        }
        t[c] = u64::from_le_bytes(b);
        c += 1;
    }
    t
}

/// `psignb(x, w)` without VPSIGNB - AVX-512 has no 512-bit byte-sign op.
///
/// `x * sign(w)` is `(x ^ 0xff) - 0xff = -x` where `w < 0` and `x` otherwise, so
/// the sign mask only has to become 0xff/0x00 bytes. Exactly `psignb` when `w`
/// is never zero, which holds for the IQ3 sign masks (0x01/0xff) and for the
/// IQ4 codebook (no zero entry).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn signb_nonzero(
    x: std::arch::x86_64::__m512i,
    w: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    // The sign mask only has to become a `k` register: `mask_sub(0, x)` is
    // `-x`, so two ops (vpmovb2m + masked vpsubb) beat building 0xff bytes and
    // xor/subtracting them.
    let neg = _mm512_movepi8_mask(w);
    _mm512_mask_sub_epi8(x, neg, _mm512_setzero_si512(), x)
}

/// Full `psignb` semantics, including "0 where `w == 0`": Q8_0 weights and Q6_K
/// quants do contain zeros, and a zero weight must contribute nothing.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn signb(
    x: std::arch::x86_64::__m512i,
    w: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let s = signb_nonzero(x, w);
    let z = _mm512_cmpeq_epi8_mask(w, _mm512_setzero_si512());
    if z == 0 {
        return s;
    }
    _mm512_maskz_mov_epi8(!z, s)
}

/// IQ3_XXS against a Q8_0 activation, AVX-512 + VNNI: two 32-value groups per
/// iteration (grid gather + `vpdpbusd`), same scale/accumulate order as AVX2.
///
/// # Safety
/// The CPU must support AVX512F/BW/VL/VNNI and `act` must match this row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn q8_act_dot_iq3_xxs_avx512(row: &[u8], act: &Q8Act) -> f32 {
    use crate::iq_tables::IQ3XXS_GRID;
    use std::arch::x86_64::*;
    static SIGN: [u64; 256] = iq3_sign_bytes();
    let aq = act.quants().as_ptr();
    let ad = act.scales().as_ptr();
    let grid = IQ3XXS_GRID.as_ptr() as *const i32;
    let mut acc = _mm256_setzero_ps();
    let (blocks, _) = row.as_chunks::<98>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let qp = block.as_ptr().add(2);
        let sp = block.as_ptr().add(66);
        let xb = aq.add(b * 256);
        for ib in 0..4usize {
            let aux0 = u32::from_le_bytes(*sp.add(8 * ib).cast::<[u8; 4]>());
            let aux1 = u32::from_le_bytes(*sp.add(8 * ib + 4).cast::<[u8; 4]>());
            let db0 = d * (0.5 + (aux0 >> 28) as f32) * 0.5;
            let db1 = d * (0.5 + (aux1 >> 28) as f32) * 0.5;
            // 16 grid indices (two groups) are contiguous: one byte load, one
            // gather of the 32-bit lattice words.
            let idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(qp.add(16 * ib) as *const __m128i));
            let w = _mm512_i32gather_epi32::<4>(idx, grid);
            let sg = _mm512_setr_epi64(
                SIGN[(aux0 & 127) as usize] as i64,
                SIGN[((aux0 >> 7) & 127) as usize] as i64,
                SIGN[((aux0 >> 14) & 127) as usize] as i64,
                SIGN[((aux0 >> 21) & 127) as usize] as i64,
                SIGN[(aux1 & 127) as usize] as i64,
                SIGN[((aux1 >> 7) & 127) as usize] as i64,
                SIGN[((aux1 >> 14) & 127) as usize] as i64,
                SIGN[((aux1 >> 21) & 127) as usize] as i64,
            );
            let x = _mm512_loadu_si512(xb.add(64 * ib) as *const __m512i);
            let dots = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, signb_nonzero(x, sg));
            let g0 = b * 8 + 2 * ib;
            let s0 = _mm256_set1_ps(db0 * *ad.add(g0));
            let s1 = _mm256_set1_ps(db1 * *ad.add(g0 + 1));
            acc = _mm256_add_ps(
                acc,
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(dots)), s0),
            );
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtepi32_ps(hi256(dots)), s1));
        }
    }
    hsum_ps(acc)
}

/// IQ4_XS against a Q8_0 activation, AVX-512 + VNNI: two groups per iteration.
///
/// # Safety
/// The CPU must support AVX512F/BW/VL/VNNI and `act` must match this row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn q8_act_dot_iq4_xs_avx512(row: &[u8], act: &Q8Act) -> f32 {
    use crate::iq_tables::KVALUES_IQ4NL;
    use std::arch::x86_64::*;
    let mut kv = [0u8; 16];
    for (k, v) in kv.iter_mut().zip(KVALUES_IQ4NL) {
        *k = v as u8;
    }
    // The 16-entry codebook, replicated into all four 128-bit lanes.
    let table = _mm512_broadcast_i32x4(_mm_loadu_si128(kv.as_ptr() as *const __m128i));
    let low4 = _mm512_set1_epi8(0x0F);
    let aq = act.quants().as_ptr();
    let ad = act.scales().as_ptr();
    let mut acc = _mm256_setzero_ps();
    let (blocks, _) = row.as_chunks::<136>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let scales_h = u16::from_le_bytes([block[2], block[3]]) as u32;
        let scales_l = u32::from_le_bytes(block[4..8].try_into().unwrap());
        let qp = block.as_ptr().add(8);
        for ib in 0..4usize {
            // Group 2*ib lives in bytes 32*ib.., group 2*ib+1 in the next 16:
            // lane0 = low nibbles of A, lane1 = high nibbles of A, then B.
            let la = _mm_loadu_si128(qp.add(32 * ib) as *const __m128i);
            let lb = _mm_loadu_si128(qp.add(32 * ib + 16) as *const __m128i);
            let q = _mm512_mask_blend_epi32(
                0xFF00,
                _mm512_broadcast_i32x4(la),
                _mm512_broadcast_i32x4(lb),
            );
            let lo = _mm512_and_si512(q, low4);
            let hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), low4);
            let nib = _mm512_mask_blend_epi32(0xF0F0, lo, hi);
            let w = _mm512_shuffle_epi8(table, nib);
            let g0 = b * 8 + 2 * ib;
            let ls0 =
                ((scales_l >> (4 * (2 * ib))) & 0xF) | (((scales_h >> (2 * (2 * ib))) & 3) << 4);
            let ls1 = ((scales_l >> (4 * (2 * ib + 1))) & 0xF)
                | (((scales_h >> (2 * (2 * ib + 1))) & 3) << 4);
            let dl0 = d * (ls0 as i32 - 32) as f32;
            let dl1 = d * (ls1 as i32 - 32) as f32;
            let x = _mm512_loadu_si512(aq.add(g0 * 32) as *const __m512i);
            let dots = _mm512_dpbusd_epi32(
                _mm512_setzero_si512(),
                _mm512_abs_epi8(w),
                signb_nonzero(x, w),
            );
            let s0 = _mm256_set1_ps(dl0 * *ad.add(g0));
            let s1 = _mm256_set1_ps(dl1 * *ad.add(g0 + 1));
            acc = _mm256_add_ps(
                acc,
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(dots)), s0),
            );
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtepi32_ps(hi256(dots)), s1));
        }
    }
    hsum_ps(acc)
}

/// Q8_0 weights against a Q8_0 activation, AVX-512 + VNNI: two blocks per
/// iteration, still alternating between the two AVX2 accumulators.
///
/// # Safety
/// The CPU must support AVX512F/BW/VL/VNNI and `act` must match this row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn q8_act_dot_q8_0_avx512(row: &[u8], act: &Q8Act) -> f32 {
    use std::arch::x86_64::*;
    let aq = act.quants().as_ptr();
    let ad = act.scales().as_ptr();
    let zero = _mm512_setzero_si512();
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (blocks, _) = row.as_chunks::<34>();
    let n = blocks.len();
    let mut b = 0;
    while b + 1 < n {
        let blk0 = &blocks[b];
        let blk1 = &blocks[b + 1];
        let d0 = f16::from_bits(u16::from_le_bytes([blk0[0], blk0[1]])).to_f32();
        let d1 = f16::from_bits(u16::from_le_bytes([blk1[0], blk1[1]])).to_f32();
        let w = join512(
            _mm256_loadu_si256(blk0.as_ptr().add(2).cast::<__m256i>()),
            _mm256_loadu_si256(blk1.as_ptr().add(2).cast::<__m256i>()),
        );
        let x = _mm512_loadu_si512(aq.add(b * 32) as *const __m512i);
        let dots = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(w), signb(x, w));
        let k0 = _mm256_set1_ps(d0 * *ad.add(b));
        let k1 = _mm256_set1_ps(d1 * *ad.add(b + 1));
        acc0 = _mm256_add_ps(
            acc0,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(dots)), k0),
        );
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_cvtepi32_ps(hi256(dots)), k1));
        b += 2;
    }
    if b < n {
        let blk = &blocks[b];
        let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
        let w = _mm256_loadu_si256(blk.as_ptr().add(2).cast::<__m256i>());
        let x = _mm256_loadu_si256(aq.add(b * 32) as *const __m256i);
        let s = _mm256_dpbusd_epi32(
            _mm256_setzero_si256(),
            _mm256_abs_epi8(w),
            _mm256_sign_epi8(x, w),
        );
        let k = _mm256_set1_ps(d * *ad.add(b));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_cvtepi32_ps(s), k));
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

// ---------------------------------------------------------------------------
// Multi-activation row kernels: one weight row decoded once, N activations.
//
// Every batched prefill path (`Qt::matmul_rows*`) walks one weight row and,
// for each token of the chunk, calls `dot_row` / `dot_row_q8_act`. Each of
// those calls re-reads the same row's block headers, grid indices and group
// scales out of the page cache, so a row's bytes and its decode work are paid
// once per token. These kernels hoist the decode out of the token loop: one
// 32-value group's weight operand is materialised once and dotted against
// `MULTI_TILE` activations before the loop advances.
//
// Bit-exactness: inside a group the integer sums are exact and associative, so
// sharing one decoded weight across tokens cannot change them. What must not
// move is the per-token *float* accumulation, and it does not - every token
// keeps exactly the accumulator set and combine tree its single-token kernel
// uses (each kernel below names the one it mirrors), and blocks and groups are
// still visited in ascending order. So `out[t].to_bits()` equals the
// single-token kernel's bits for every `t`.
//
// The AVX-512 activation kernels are a separate, opt-in lane width
// (`SPILE_AVX512=1`); these multi kernels are AVX2, so they decline to run
// when that path is armed rather than return different bits.
// ---------------------------------------------------------------------------

/// Tokens per tile in the multi-activation kernels. Four keeps the running
/// per-token accumulators (one or two `__m256` each) in registers while still
/// amortising a decoded group over four dots. Two accumulators per token
/// (Q8_0's `acc0`/`acc1`) is what caps this at four - eight tiles would spill.
pub const MULTI_TILE: usize = 4;

/// Tokens per tile for the single-accumulator IQ kernels. One `__m256`
/// accumulator per token leaves room for eight tiles plus the decoded weight
/// operand and the loop temporaries, and the wider tile covers the per-group
/// decode latency with more independent float chains.
pub const MULTI_TILE_IQ: usize = 8;

/// Fewest tokens a window needs before the multi-activation kernels are worth
/// their tile setup. Below this the per-token loop is unchanged.
pub const MULTI_ACT_MIN_TOKENS: usize = 4;

/// The chunk's activations for a multi-activation row dot: `acts`, optionally
/// permuted by `order` (the grouped-MoE path names each output row's activation
/// by index instead of cloning a `Q8Act` per `(token, expert)` pair).
#[derive(Clone, Copy)]
pub struct ActSel<'a> {
    pub acts: &'a [Q8Act],
    pub order: Option<&'a [usize]>,
}

impl<'a> ActSel<'a> {
    #[inline]
    fn get(&self, t: usize) -> &'a Q8Act {
        &self.acts[match self.order {
            Some(o) => o[t],
            None => t,
        }]
    }
}

/// Whether [`dot_row_q8_act_multi`] has a kernel for `ty` on this host.
///
/// Independent of `SPILE_AVX512`: that env var only selects the *single-act*
/// lane width, and a multi-token window must stay on the multi-act kernels
/// either way (they are bit-exact to both single-act paths, and the per-token
/// loop would re-decode the row once per token).
pub fn multi_q8_act_supported(ty: GgmlType) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        matches!(
            ty,
            GgmlType::Q8_0
                | GgmlType::IQ3_XXS
                | GgmlType::IQ4_XS
                | GgmlType::Q6_K
                | GgmlType::Q5_K
                | GgmlType::Q4_K
        ) && avx2_available()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ty;
        false
    }
}

/// Whether [`dot_row_multi`] has a kernel for `ty` on this host.
pub fn multi_f32_supported(ty: GgmlType) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        matches!(ty, GgmlType::Q8_0 | GgmlType::IQ3_XXS | GgmlType::IQ4_XS) && avx2_available()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ty;
        false
    }
}

/// A resolved multi-activation row kernel: the type/lane decision made once, so
/// a window that dots thousands of rows does not re-resolve it per row (the
/// AVX-512 choice reads `SPILE_MULTI_AVX512`, and `std::env::var` allocates and
/// takes the environment lock -- measurable when paid once per row).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MultiActKernel {
    #[cfg(target_arch = "x86_64")]
    Q8Avx512,
    #[cfg(target_arch = "x86_64")]
    Iq4Avx512,
    #[cfg(target_arch = "x86_64")]
    Iq3Avx512,
    #[cfg(target_arch = "x86_64")]
    Q8Avx2,
    #[cfg(target_arch = "x86_64")]
    Iq3Avx2,
    #[cfg(target_arch = "x86_64")]
    Iq4Avx2,
    #[cfg(target_arch = "x86_64")]
    Q6KAvx2,
    #[cfg(target_arch = "x86_64")]
    Q5KAvx2,
    #[cfg(target_arch = "x86_64")]
    Q4KAvx2,
    /// Placeholder so the enum exists on non-x86 targets.
    #[cfg(not(target_arch = "x86_64"))]
    None,
}

/// Resolve the multi-activation kernel for `ty` on this host, once per window.
/// `None` = no kernel, keep the per-token loop.
pub fn multi_act_kernel(ty: GgmlType) -> Option<MultiActKernel> {
    if !multi_q8_act_supported(ty) {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let wide = multi_avx512_q8_act(ty);
        let forced = multi_avx512_forced();
        Some(match ty {
            GgmlType::Q8_0 if wide => MultiActKernel::Q8Avx512,
            GgmlType::IQ4_XS if wide => MultiActKernel::Iq4Avx512,
            GgmlType::IQ3_XXS if forced => MultiActKernel::Iq3Avx512,
            GgmlType::Q8_0 => MultiActKernel::Q8Avx2,
            GgmlType::IQ3_XXS => MultiActKernel::Iq3Avx2,
            GgmlType::IQ4_XS => MultiActKernel::Iq4Avx2,
            GgmlType::Q6_K => MultiActKernel::Q6KAvx2,
            GgmlType::Q5_K => MultiActKernel::Q5KAvx2,
            GgmlType::Q4_K => MultiActKernel::Q4KAvx2,
            _ => return None,
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ty;
        None
    }
}

/// [`dot_row_q8_act_multi`] with the kernel already resolved and no per-row
/// shape validation (the caller's window asserts cover it).
///
/// The dots and their float order are the kernel's own, so a value written here
/// is bit-identical to the safe entry.
///
/// # Panics (debug only)
/// Debug builds assert the shapes the safe entry would have returned `false`
/// for; release builds trust the caller.
pub fn dot_row_q8_act_multi_k(k: MultiActKernel, row: &[u8], sel: ActSel<'_>, out: &mut [f32]) {
    #[cfg(debug_assertions)]
    {
        let (be, bb) = multi_act_kernel_block(k);
        assert!(!out.is_empty(), "multi dot needs at least one activation");
        assert!(
            row.len().is_multiple_of(bb) && row.len() / bb * be > 0,
            "multi dot row is not a whole number of blocks"
        );
        for t in 0..out.len() {
            assert_eq!(
                sel.get(t).len(),
                row.len() / bb * be,
                "activation width does not match the weight row"
            );
        }
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        match k {
            MultiActKernel::Q8Avx512 => multi_q8_act_q8_0_avx512(row, sel, out),
            MultiActKernel::Iq4Avx512 => multi_q8_act_iq4_xs_avx512(row, sel, out),
            MultiActKernel::Iq3Avx512 => multi_q8_act_iq3_xxs_avx512(row, sel, out),
            MultiActKernel::Q8Avx2 => multi_q8_act_q8_0(row, sel, out),
            MultiActKernel::Iq3Avx2 => multi_q8_act_iq3_xxs(row, sel, out),
            MultiActKernel::Iq4Avx2 => multi_q8_act_iq4_xs(row, sel, out),
            MultiActKernel::Q6KAvx2 => multi_q8_act_q6_k(row, sel, out),
            MultiActKernel::Q5KAvx2 => multi_q8_act_q5_k(row, sel, out),
            MultiActKernel::Q4KAvx2 => multi_q8_act_q4_k(row, sel, out),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (k, row, sel, out);
    }
}

/// Block (elements, bytes) of the type a resolved kernel encodes: Q8_0 = 34,
/// IQ3_XXS = 98, IQ4_XS = 50. Only used to keep the debug asserts honest.
#[cfg(debug_assertions)]
fn multi_act_kernel_block(k: MultiActKernel) -> (usize, usize) {
    #[cfg(target_arch = "x86_64")]
    {
        match k {
            MultiActKernel::Q8Avx512 | MultiActKernel::Q8Avx2 => GgmlType::Q8_0.block(),
            MultiActKernel::Iq3Avx512 | MultiActKernel::Iq3Avx2 => GgmlType::IQ3_XXS.block(),
            MultiActKernel::Iq4Avx512 | MultiActKernel::Iq4Avx2 => GgmlType::IQ4_XS.block(),
            MultiActKernel::Q6KAvx2 => GgmlType::Q6_K.block(),
            MultiActKernel::Q5KAvx2 => GgmlType::Q5_K.block(),
            MultiActKernel::Q4KAvx2 => GgmlType::Q4_K.block(),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = k;
        (0, 1)
    }
}

/// Dot one weight row of type `ty` against every activation in `sel`,
/// writing `out[t]` in the activations' order.
///
/// Returns `false` (leaving `out` untouched) when the type has no multi kernel
/// or the shapes disagree, so a caller keeps its per-token loop as fallback.
/// A caller that dots many rows of one window should resolve the kernel once
/// with [`multi_act_kernel`] and then call [`dot_row_q8_act_multi_k`], which is
/// this function minus the per-row validation and env resolution.
pub fn dot_row_q8_act_multi(ty: GgmlType, row: &[u8], sel: ActSel<'_>, out: &mut [f32]) -> bool {
    let (be, bb) = ty.block();
    let ntok = out.len();
    if ntok == 0
        || !row.len().is_multiple_of(bb)
        || row.len() / bb * be == 0
        || !multi_q8_act_supported(ty)
    {
        return false;
    }
    for t in 0..ntok {
        if sel.get(t).len() != row.len() / bb * be {
            return false;
        }
    }
    let Some(k) = multi_act_kernel(ty) else {
        return false;
    };
    dot_row_q8_act_multi_k(k, row, sel, out);
    true
}

/// Dot one weight row of type `ty` against every row of `xs` (token-major,
/// `cols` values per row), writing `out[t]`. `false` = no kernel, unchanged.
pub fn dot_row_multi(ty: GgmlType, row: &[u8], xs: &[f32], cols: usize, out: &mut [f32]) -> bool {
    let (be, bb) = ty.block();
    let tokens = out.len();
    if tokens == 0
        || !row.len().is_multiple_of(bb)
        || row.len() / bb * be != cols
        || xs.len() < tokens * cols
        || !multi_f32_supported(ty)
    {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let wide = multi_avx512_f32(ty);
        match ty {
            GgmlType::Q8_0 if wide => multi_f32_q8_0_avx512(row, xs, cols, out),
            GgmlType::IQ4_XS if wide => multi_f32_iq4_xs_avx512(row, xs, cols, out),
            GgmlType::Q8_0 => multi_f32_q8_0(row, xs, cols, out),
            GgmlType::IQ3_XXS => multi_f32_iq3_xxs(row, xs, cols, out),
            GgmlType::IQ4_XS => multi_f32_iq4_xs(row, xs, cols, out),
            _ => return false,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (xs, cols, out);
    true
}

/// Q8_0 weights against `MULTI_TILE` Q8_0 activations at a time.
/// Mirrors [`q8_act_dot_q8_0`]: whole blocks alternate between `acc0` and
/// `acc1`, and the result is `hsum(acc0 + acc1)`.
///
/// # Safety
/// AVX2; every activation must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_q8_act_q8_0(row: &[u8], sel: ActSel<'_>, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let (blocks, _) = row.as_chunks::<34>();
    let n = blocks.len();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE).min(ntok);
        let tile = hi - lo;
        // Decode the activation operand once per tile: the block loop below
        // touches only these per-token base pointers, so no ActSel/order
        // indexing or Q8Act field loads sit in the group inner loop.
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc0 = [_mm256_setzero_ps(); MULTI_TILE];
        let mut acc1 = [_mm256_setzero_ps(); MULTI_TILE];
        let mut b = 0;
        while b + 1 < n {
            let blk0 = &blocks[b];
            let blk1 = &blocks[b + 1];
            let d0 = f16::from_bits(u16::from_le_bytes([blk0[0], blk0[1]])).to_f32();
            let d1 = f16::from_bits(u16::from_le_bytes([blk1[0], blk1[1]])).to_f32();
            let w0 = _mm256_loadu_si256(blk0.as_ptr().add(2).cast::<__m256i>());
            let w1 = _mm256_loadu_si256(blk1.as_ptr().add(2).cast::<__m256i>());
            let aw0 = _mm256_abs_epi8(w0);
            let aw1 = _mm256_abs_epi8(w1);
            for t in 0..tile {
                let x0 = _mm256_loadu_si256(aq[t].add(b * 32) as *const __m256i);
                let x1 = _mm256_loadu_si256(aq[t].add((b + 1) * 32) as *const __m256i);
                let p0 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x0, w0));
                let p1 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x1, w1));
                let s0 = _mm256_madd_epi16(p0, ones);
                let s1 = _mm256_madd_epi16(p1, ones);
                let k0 = _mm256_set1_ps(d0 * *ad[t].add(b));
                let k1 = _mm256_set1_ps(d1 * *ad[t].add(b + 1));
                acc0[t] = _mm256_add_ps(acc0[t], _mm256_mul_ps(_mm256_cvtepi32_ps(s0), k0));
                acc1[t] = _mm256_add_ps(acc1[t], _mm256_mul_ps(_mm256_cvtepi32_ps(s1), k1));
            }
            b += 2;
        }
        if b < n {
            let blk = &blocks[b];
            let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
            let w = _mm256_loadu_si256(blk.as_ptr().add(2).cast::<__m256i>());
            let aw = _mm256_abs_epi8(w);
            for (t, a0) in acc0[..tile].iter_mut().enumerate() {
                let x = _mm256_loadu_si256(aq[t].add(b * 32) as *const __m256i);
                let p = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x, w));
                let s = _mm256_madd_epi16(p, ones);
                let k = _mm256_set1_ps(d * *ad[t].add(b));
                *a0 = _mm256_add_ps(*a0, _mm256_mul_ps(_mm256_cvtepi32_ps(s), k));
            }
        }
        for t in 0..tile {
            out[lo + t] = hsum_ps(_mm256_add_ps(acc0[t], acc1[t]));
        }
        lo = hi;
    }
}

/// The 7-bit IQ3_XXS sign codes as `psignb` byte masks, computed at compile
/// time from the scatter table the scalar path uses.
#[cfg(target_arch = "x86_64")]
const fn multi_iq3_sign_bytes() -> [u64; 256] {
    use crate::iq_tables::KSIGNS_IQ2XS;
    let mut t = [0u64; 256];
    let mut c = 0;
    while c < 256 {
        let mask = if c < 128 { KSIGNS_IQ2XS[c] } else { 0 };
        let mut b = [1u8; 8];
        let mut j = 0;
        while j < 8 {
            if (mask >> j) & 1 != 0 {
                b[j] = 0xff;
            }
            j += 1;
        }
        t[c] = u64::from_le_bytes(b);
        c += 1;
    }
    t
}

/// IQ3_XXS weights against `MULTI_TILE` Q8_0 activations.
/// Mirrors [`q8_act_dot_iq3_xxs`]: one `acc` per token across every block and
/// group, `hsum` once at the end; the grid word and sign bytes of a group are
/// decoded once and the sign is applied to each token's activation.
///
/// # Safety
/// AVX2; every activation must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_q8_act_iq3_xxs(row: &[u8], sel: ActSel<'_>, out: &mut [f32]) {
    use crate::iq_tables::IQ3XXS_GRID;
    use std::arch::x86_64::*;
    static SIGN: [u64; 256] = multi_iq3_sign_bytes();
    let ones = _mm256_set1_epi16(1);
    let grid = IQ3XXS_GRID.as_ptr() as *const i32;
    let (blocks, _) = row.as_chunks::<98>();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE_IQ).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE_IQ];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE_IQ];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); MULTI_TILE_IQ];
        for (b, block) in blocks.iter().enumerate() {
            let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            let qp = block.as_ptr().add(2);
            let sp = block.as_ptr().add(66);
            // Two groups per step: both lattice words and sign masks decode
            // first, then each token adds group g and g+1 to its one
            // accumulator in that order (same float chain as the per-token
            // kernel, so the bits do not move).
            let mut ib = 0;
            while ib < 8 {
                let aux0 = u32::from_le_bytes(*sp.add(4 * ib).cast::<[u8; 4]>());
                let aux1 = u32::from_le_bytes(*sp.add(4 * ib + 4).cast::<[u8; 4]>());
                let db0 = d * (0.5 + (aux0 >> 28) as f32) * 0.5;
                let db1 = d * (0.5 + (aux1 >> 28) as f32) * 0.5;
                // 16 grid indices are contiguous; one byte load feeds two
                // 8-lane gathers of the 32-bit lattice words.
                let idx = _mm_loadu_si128(qp.add(ib * 8) as *const __m128i);
                let w0 = _mm256_i32gather_epi32::<4>(grid, _mm256_cvtepu8_epi32(idx));
                let w1 =
                    _mm256_i32gather_epi32::<4>(grid, _mm256_cvtepu8_epi32(_mm_srli_si128(idx, 8)));
                let sg0 = _mm256_setr_epi64x(
                    SIGN[(aux0 & 127) as usize] as i64,
                    SIGN[((aux0 >> 7) & 127) as usize] as i64,
                    SIGN[((aux0 >> 14) & 127) as usize] as i64,
                    SIGN[((aux0 >> 21) & 127) as usize] as i64,
                );
                let sg1 = _mm256_setr_epi64x(
                    SIGN[(aux1 & 127) as usize] as i64,
                    SIGN[((aux1 >> 7) & 127) as usize] as i64,
                    SIGN[((aux1 >> 14) & 127) as usize] as i64,
                    SIGN[((aux1 >> 21) & 127) as usize] as i64,
                );
                let g = b * 8 + ib;
                for (t, a) in acc[..tile].iter_mut().enumerate() {
                    let x0 = _mm256_loadu_si256(aq[t].add(g * 32) as *const __m256i);
                    let p0 = _mm256_maddubs_epi16(w0, _mm256_sign_epi8(x0, sg0));
                    let s0 = _mm256_madd_epi16(p0, ones);
                    let k0 = _mm256_set1_ps(db0 * *ad[t].add(g));
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(_mm256_cvtepi32_ps(s0), k0));
                    let x1 = _mm256_loadu_si256(aq[t].add((g + 1) * 32) as *const __m256i);
                    let p1 = _mm256_maddubs_epi16(w1, _mm256_sign_epi8(x1, sg1));
                    let s1 = _mm256_madd_epi16(p1, ones);
                    let k1 = _mm256_set1_ps(db1 * *ad[t].add(g + 1));
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(_mm256_cvtepi32_ps(s1), k1));
                }
                ib += 2;
            }
        }
        for (o, a) in out[lo..lo + tile].iter_mut().zip(acc[..tile].iter()) {
            *o = hsum_ps(*a);
        }
        lo = hi;
    }
}

/// IQ4_XS weights against `MULTI_TILE` Q8_0 activations.
/// Mirrors [`q8_act_dot_iq4_xs`]: one `acc` per token across blocks and groups,
/// with each group's 32 codebook values decoded once.
///
/// # Safety
/// AVX2; every activation must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_q8_act_iq4_xs(row: &[u8], sel: ActSel<'_>, out: &mut [f32]) {
    use crate::iq_tables::KVALUES_IQ4NL;
    use std::arch::x86_64::*;
    let mut kv = [0u8; 16];
    for (k, v) in kv.iter_mut().zip(KVALUES_IQ4NL) {
        *k = v as u8;
    }
    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(kv.as_ptr() as *const __m128i));
    let low_mask = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let (blocks, _) = row.as_chunks::<136>();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE_IQ).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE_IQ];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE_IQ];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); MULTI_TILE_IQ];
        for (b, block) in blocks.iter().enumerate() {
            let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            let scales_h = u16::from_le_bytes([block[2], block[3]]) as u32;
            let scales_l = u32::from_le_bytes(block[4..8].try_into().unwrap());
            let qp = block.as_ptr().add(8);
            // Two groups per step, each token adding g then g+1 (the
            // per-token kernel's order).
            let mut ib = 0;
            while ib < 8 {
                let ls0 = ((scales_l >> (4 * ib)) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
                let ls1 = ((scales_l >> (4 * (ib + 1))) & 0xF)
                    | (((scales_h >> (2 * (ib + 1))) & 3) << 4);
                let dl0 = d * (ls0 as i32 - 32) as f32;
                let dl1 = d * (ls1 as i32 - 32) as f32;
                let w0 = iq4_group_values(qp.add(ib * 16), table, low_mask);
                let w1 = iq4_group_values(qp.add((ib + 1) * 16), table, low_mask);
                let aw0 = _mm256_abs_epi8(w0);
                let aw1 = _mm256_abs_epi8(w1);
                let g = b * 8 + ib;
                for (t, a) in acc[..tile].iter_mut().enumerate() {
                    let x0 = _mm256_loadu_si256(aq[t].add(g * 32) as *const __m256i);
                    let p0 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x0, w0));
                    let s0 = _mm256_madd_epi16(p0, ones);
                    let k0 = _mm256_set1_ps(dl0 * *ad[t].add(g));
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(_mm256_cvtepi32_ps(s0), k0));
                    let x1 = _mm256_loadu_si256(aq[t].add((g + 1) * 32) as *const __m256i);
                    let p1 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x1, w1));
                    let s1 = _mm256_madd_epi16(p1, ones);
                    let k1 = _mm256_set1_ps(dl1 * *ad[t].add(g + 1));
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(_mm256_cvtepi32_ps(s1), k1));
                }
                ib += 2;
            }
        }
        for (o, a) in out[lo..lo + tile].iter_mut().zip(acc[..tile].iter()) {
            *o = hsum_ps(*a);
        }
        lo = hi;
    }
}

/// Q6_K weights against `MULTI_TILE` Q8_0 activations.
///
/// Mirrors [`q8_act_dot_q6_k`] block for block: the block's `ql`/`qh`/`sc`
/// bytes are decoded once per tile (the per-token kernel decodes them again for
/// every token), then each token adds its own group terms to its own
/// `acc0`/`acc1` (even/odd 16-value group of a 32-value group), and the tile
/// ends with one `hsum(acc0 + acc1)`. Per token the values and the order of the
/// float operations are the ones the per-token kernel runs, so every output is
/// bit-identical to `dot_row_q8_act`.
///
/// # Safety
/// AVX2; every activation must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_q8_act_q6_k(row: &[u8], sel: ActSel<'_>, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let low4 = _mm256_set1_epi8(0x0F);
    let high2 = _mm256_set1_epi8(0x30);
    let c32 = _mm256_set1_epi8(32);
    let (blocks, _) = row.as_chunks::<210>();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc0 = [_mm256_setzero_ps(); MULTI_TILE];
        let mut acc1 = [_mm256_setzero_ps(); MULTI_TILE];
        for (b, block) in blocks.iter().enumerate() {
            let d = f16::from_bits(u16::from_le_bytes([block[208], block[209]])).to_f32();
            let ql = block.as_ptr();
            let qh = block.as_ptr().add(128);
            let sc = block.as_ptr().add(192);
            for n in 0..2usize {
                let hw = _mm256_loadu_si256(qh.add(n * 32).cast::<__m256i>());
                let h = [
                    _mm256_and_si256(_mm256_slli_epi16(hw, 4), high2),
                    _mm256_and_si256(_mm256_slli_epi16(hw, 2), high2),
                    _mm256_and_si256(hw, high2),
                    _mm256_and_si256(_mm256_srli_epi16(hw, 2), high2),
                ];
                for (q, hv) in h.iter().enumerate() {
                    let lw = _mm256_loadu_si256(ql.add(n * 64 + (q & 1) * 32).cast::<__m256i>());
                    let nib = if q < 2 {
                        _mm256_and_si256(lw, low4)
                    } else {
                        _mm256_and_si256(_mm256_srli_epi16(lw, 4), low4)
                    };
                    let qu = _mm256_or_si256(nib, *hv);
                    let qs = _mm256_sub_epi8(qu, c32);
                    let base = n * 8 + 2 * q;
                    // `d * sc` is constant for the group: the per-token kernel
                    // multiplies it by the token's own group scale `ad[g]`,
                    // which is exactly this product's second factor.
                    let k0 = d * (*sc.add(base) as i8) as f32;
                    let k1 = d * (*sc.add(base + 1) as i8) as f32;
                    let kv = _mm256_insertf128_ps(
                        _mm256_castps128_ps256(_mm_set1_ps(k0)),
                        _mm_set1_ps(k1),
                        1,
                    );
                    let g = b * 8 + n * 4 + q;
                    for t in 0..tile {
                        let x = _mm256_loadu_si256(aq[t].add(g * 32) as *const __m256i);
                        let pairs =
                            _mm256_maddubs_epi16(_mm256_abs_epi8(qs), _mm256_sign_epi8(x, qs));
                        let s = _mm256_madd_epi16(pairs, ones);
                        let k = _mm256_mul_ps(kv, _mm256_set1_ps(*ad[t].add(g)));
                        let term = _mm256_mul_ps(_mm256_cvtepi32_ps(s), k);
                        if q & 1 == 0 {
                            acc0[t] = _mm256_add_ps(acc0[t], term);
                        } else {
                            acc1[t] = _mm256_add_ps(acc1[t], term);
                        }
                    }
                }
            }
        }
        for (t, o) in out[lo..hi].iter_mut().enumerate() {
            *o = hsum_ps(_mm256_add_ps(acc0[t], acc1[t]));
        }
        lo = hi;
    }
}

/// Q5_K weights against `MULTI_TILE` Q8_0 activations.
///
/// Mirrors [`q8_act_dot_q5_k`]: the high-bit plane, the two six-bit scale/min
/// pairs and the low nibbles of a 64-value group are decoded once per tile, and
/// every token adds `term = sq*(d*sc*ad[g]) - sx*(dmin*m*ad[g])` to its own
/// `acc0`/`acc1` (subblock parity), with one `hsum(acc0 + acc1)` per tile. The
/// per-token integer sums, their lane placement and the float order are the
/// per-token kernel's, so the values are bit-identical to `dot_row_q8_act`.
///
/// # Safety
/// AVX2; every activation must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_q8_act_q5_k(row: &[u8], sel: ActSel<'_>, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let ones8 = _mm256_set1_epi8(1);
    let low4 = _mm256_set1_epi8(0x0F);
    let c16 = _mm256_set1_epi8(16);
    let (blocks, _) = row.as_chunks::<176>();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc0 = [_mm256_setzero_ps(); MULTI_TILE];
        let mut acc1 = [_mm256_setzero_ps(); MULTI_TILE];
        for (b, block) in blocks.iter().enumerate() {
            let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
            let scales = &block[4..16];
            let qh = block.as_ptr().add(16);
            let qs = block.as_ptr().add(48);
            let hw = _mm256_loadu_si256(qh.cast::<__m256i>());
            for g in 0..4usize {
                let (sc0, m0) = get_scale_min_k4(2 * g, scales);
                let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
                let ql = _mm256_loadu_si256(qs.add(g * 32).cast::<__m256i>());
                let bit0 = _mm256_set1_epi8((1u8 << (2 * g)) as i8);
                let bit1 = _mm256_set1_epi8((2u8 << (2 * g)) as i8);
                let hi0 =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hw, bit0), bit0), c16);
                let hi1 =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hw, bit1), bit1), c16);
                let q0 = _mm256_or_si256(_mm256_and_si256(ql, low4), hi0);
                let q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), low4), hi1);
                for (qi, q) in [q0, q1].into_iter().enumerate() {
                    let gi = b * 8 + 2 * g + qi;
                    let (sc, m) = if qi == 0 { (sc0, m0) } else { (sc1, m1) };
                    let kq0 = d * sc as f32;
                    let km0 = dmin * m as f32;
                    for t in 0..tile {
                        let adg = *ad[t].add(gi);
                        let x = _mm256_loadu_si256(aq[t].add(gi * 32) as *const __m256i);
                        let sq = _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), ones);
                        let sx = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x), ones);
                        let kq = _mm256_set1_ps(kq0 * adg);
                        let km = _mm256_set1_ps(km0 * adg);
                        let term = _mm256_sub_ps(
                            _mm256_mul_ps(_mm256_cvtepi32_ps(sq), kq),
                            _mm256_mul_ps(_mm256_cvtepi32_ps(sx), km),
                        );
                        if qi == 0 {
                            acc0[t] = _mm256_add_ps(acc0[t], term);
                        } else {
                            acc1[t] = _mm256_add_ps(acc1[t], term);
                        }
                    }
                }
            }
        }
        for (t, o) in out[lo..hi].iter_mut().enumerate() {
            *o = hsum_ps(_mm256_add_ps(acc0[t], acc1[t]));
        }
        lo = hi;
    }
}

/// Q4_K weights against `MULTI_TILE` Q8_0 activations.
///
/// Mirrors [`q8_act_dot_q4_k`]: the two six-bit scale/min pairs and the two
/// nibble planes of a 64-value group are decoded once per tile, and every token
/// adds `sq*(d*sc*ad[g]) - sx*(dmin*m*ad[g])` to its own `acc0`/`acc1` (subblock
/// parity), with one `hsum(acc0 + acc1)` per tile. Layer 39's experts are Q4_K
/// and used to fall back to the per-token loop on every chunk; the integer sums,
/// their lane placement and the float order are the per-token kernel's, so the
/// values are bit-identical to `dot_row_q8_act`.
///
/// # Safety
/// AVX2; every activation must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_q8_act_q4_k(row: &[u8], sel: ActSel<'_>, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let ones8 = _mm256_set1_epi8(1);
    let low4 = _mm256_set1_epi8(0x0F);
    let (blocks, _) = row.as_chunks::<144>();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc0 = [_mm256_setzero_ps(); MULTI_TILE];
        let mut acc1 = [_mm256_setzero_ps(); MULTI_TILE];
        for (b, block) in blocks.iter().enumerate() {
            let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
            let scales = &block[4..16];
            let qs = block.as_ptr().add(16);
            for g in 0..4usize {
                let (sc0, m0) = get_scale_min_k4(2 * g, scales);
                let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
                let ql = _mm256_loadu_si256(qs.add(g * 32).cast::<__m256i>());
                let q0 = _mm256_and_si256(ql, low4);
                let q1 = _mm256_and_si256(_mm256_srli_epi16(ql, 4), low4);
                for (qi, q) in [q0, q1].into_iter().enumerate() {
                    let gi = b * 8 + 2 * g + qi;
                    let (sc, m) = if qi == 0 { (sc0, m0) } else { (sc1, m1) };
                    let kq0 = d * sc as f32;
                    let km0 = dmin * m as f32;
                    for t in 0..tile {
                        let adg = *ad[t].add(gi);
                        let x = _mm256_loadu_si256(aq[t].add(gi * 32) as *const __m256i);
                        let sq = _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), ones);
                        let sx = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x), ones);
                        let kq = _mm256_set1_ps(kq0 * adg);
                        let km = _mm256_set1_ps(km0 * adg);
                        let term = _mm256_sub_ps(
                            _mm256_mul_ps(_mm256_cvtepi32_ps(sq), kq),
                            _mm256_mul_ps(_mm256_cvtepi32_ps(sx), km),
                        );
                        if qi == 0 {
                            acc0[t] = _mm256_add_ps(acc0[t], term);
                        } else {
                            acc1[t] = _mm256_add_ps(acc1[t], term);
                        }
                    }
                }
            }
        }
        for (t, o) in out[lo..hi].iter_mut().enumerate() {
            *o = hsum_ps(_mm256_add_ps(acc0[t], acc1[t]));
        }
        lo = hi;
    }
}

/// Whether [`dot_row_pair_q8_act_multi_k`] has a two-row kernel for the
/// resolved kernel `k` (the IQ types only: their per-group decode leaves room
/// for a second row's operand next to two tiles of accumulators).
pub fn multi_act_rowpair_supported(k: MultiActKernel) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        matches!(
            k,
            MultiActKernel::Iq3Avx2
                | MultiActKernel::Iq4Avx2
                | MultiActKernel::Q8Avx2
                | MultiActKernel::Q8Avx512
                | MultiActKernel::Q6KAvx2
                | MultiActKernel::Q5KAvx2
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = k;
        false
    }
}

/// Two weight rows against every activation in `sel` in one pass: each
/// token's activation bytes and activation scale are loaded once and dotted
/// against both rows, and the two rows' accumulator chains interleave so the
/// gather/decode latency of one row overlaps the other's dot work.
///
/// `out0[t]` / `out1[t]` hold row 0's / row 1's dot with `sel.get(t)`. Each
/// row keeps its own single accumulator per token and visits blocks and groups
/// in the same ascending order as [`dot_row_q8_act_multi_k`], so both outputs
/// are bit-identical to two single-row calls.
///
/// Falls back to two single-row calls for a kernel with no pair body.
///
/// # Panics (debug only)
/// Debug builds assert the shapes the single-row entry would validate.
pub fn dot_row_pair_q8_act_multi_k(
    k: MultiActKernel,
    row0: &[u8],
    row1: &[u8],
    sel: ActSel<'_>,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    #[cfg(debug_assertions)]
    {
        let (be, bb) = multi_act_kernel_block(k);
        assert_eq!(out0.len(), out1.len(), "row pair needs equal token counts");
        assert!(!out0.is_empty(), "multi dot needs at least one activation");
        assert!(
            row0.len().is_multiple_of(bb) && row0.len() / bb * be > 0,
            "multi dot row is not a whole number of blocks"
        );
        assert_eq!(row0.len(), row1.len(), "row pair needs equal row widths");
        for t in 0..out0.len() {
            assert_eq!(
                sel.get(t).len(),
                row0.len() / bb * be,
                "activation width does not match the weight row"
            );
        }
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        match k {
            MultiActKernel::Iq3Avx2 => multi_q8_act_iq3_xxs_rowpair(row0, row1, sel, out0, out1),
            MultiActKernel::Iq4Avx2 => multi_q8_act_iq4_xs_rowpair(row0, row1, sel, out0, out1),
            MultiActKernel::Q8Avx512 => multi_q8_act_q8_0_pair_avx512(row0, row1, sel, out0, out1),
            MultiActKernel::Q8Avx2 => multi_q8_act_q8_0_pair(row0, row1, sel, out0, out1),
            MultiActKernel::Q6KAvx2 => multi_q8_act_q6_k_pair(row0, row1, sel, out0, out1),
            MultiActKernel::Q5KAvx2 => multi_q8_act_q5_k_pair(row0, row1, sel, out0, out1),
            other => {
                dot_row_q8_act_multi_k(other, row0, sel, out0);
                dot_row_q8_act_multi_k(other, row1, sel, out1);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (k, row0, row1, sel);
        let _ = (out0, out1);
    }
}

/// Tokens per tile in the row-pair kernels: half [`MULTI_TILE_IQ`], because a
/// pair holds two rows' single-vector accumulators (`2 * tile` `__m256`) and
/// the two decoded weight operands and their sign masks alongside them.
pub const MULTI_TILE_IQ_PAIR: usize = 4;

/// IQ3_XXS: two rows against `MULTI_TILE_IQ_PAIR` activations.
/// Mirrors [`multi_q8_act_iq3_xxs`] per row: one `acc` per token per row, `hsum`
/// once at the end, blocks and groups ascending. The difference is that a
/// group's 32 activation bytes are loaded once for both rows, and one group
/// (not a group pair) is decoded per step so both rows' lattice words and sign
/// bytes fit in registers next to the two tiles of accumulators.
///
/// # Safety
/// AVX2; every activation must match both rows' length, and both rows must be
/// the same width.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_q8_act_iq3_xxs_rowpair(
    r0: &[u8],
    r1: &[u8],
    sel: ActSel<'_>,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    use crate::iq_tables::IQ3XXS_GRID;
    use std::arch::x86_64::*;
    static SIGN: [u64; 256] = multi_iq3_sign_bytes();
    let ones = _mm256_set1_epi16(1);
    let grid = IQ3XXS_GRID.as_ptr() as *const i32;
    let (b0, _) = r0.as_chunks::<98>();
    let (b1, _) = r1.as_chunks::<98>();
    let ntok = out0.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE_IQ_PAIR).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE_IQ_PAIR];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE_IQ_PAIR];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc0 = [_mm256_setzero_ps(); MULTI_TILE_IQ_PAIR];
        let mut acc1 = [_mm256_setzero_ps(); MULTI_TILE_IQ_PAIR];
        for (b, (blk0, blk1)) in b0.iter().zip(b1.iter()).enumerate() {
            let d0 = f16::from_bits(u16::from_le_bytes([blk0[0], blk0[1]])).to_f32();
            let d1 = f16::from_bits(u16::from_le_bytes([blk1[0], blk1[1]])).to_f32();
            let qp0 = blk0.as_ptr().add(2);
            let qp1 = blk1.as_ptr().add(2);
            let sp0 = blk0.as_ptr().add(66);
            let sp1 = blk1.as_ptr().add(66);
            for ib in 0..8usize {
                let aux0 = u32::from_le_bytes(*sp0.add(4 * ib).cast::<[u8; 4]>());
                let aux1 = u32::from_le_bytes(*sp1.add(4 * ib).cast::<[u8; 4]>());
                let db0 = d0 * (0.5 + (aux0 >> 28) as f32) * 0.5;
                let db1 = d1 * (0.5 + (aux1 >> 28) as f32) * 0.5;
                let w0 = _mm256_i32gather_epi32::<4>(
                    grid,
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(qp0.add(ib * 8) as *const __m128i)),
                );
                let w1 = _mm256_i32gather_epi32::<4>(
                    grid,
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(qp1.add(ib * 8) as *const __m128i)),
                );
                let sg0 = iq3_sign_pair(SIGN.as_ptr(), aux0);
                let sg1 = iq3_sign_pair(SIGN.as_ptr(), aux1);
                let g = b * 8 + ib;
                for (t, (a0, a1)) in acc0[..tile]
                    .iter_mut()
                    .zip(acc1[..tile].iter_mut())
                    .enumerate()
                {
                    // One activation load for two rows: this is the reuse the
                    // pair exists for.
                    let x = _mm256_loadu_si256(aq[t].add(g * 32) as *const __m256i);
                    let p0 = _mm256_maddubs_epi16(w0, _mm256_sign_epi8(x, sg0));
                    let s0 = _mm256_madd_epi16(p0, ones);
                    let k0 = _mm256_set1_ps(db0 * *ad[t].add(g));
                    *a0 = _mm256_add_ps(*a0, _mm256_mul_ps(_mm256_cvtepi32_ps(s0), k0));
                    let p1 = _mm256_maddubs_epi16(w1, _mm256_sign_epi8(x, sg1));
                    let s1 = _mm256_madd_epi16(p1, ones);
                    let k1 = _mm256_set1_ps(db1 * *ad[t].add(g));
                    *a1 = _mm256_add_ps(*a1, _mm256_mul_ps(_mm256_cvtepi32_ps(s1), k1));
                }
            }
        }
        for t in 0..tile {
            out0[lo + t] = hsum_ps(acc0[t]);
            out1[lo + t] = hsum_ps(acc1[t]);
        }
        lo = hi;
    }
}

/// The four 8-byte `psignb` masks of one IQ3_XXS group, packed from the aux
/// word's four 7-bit sign codes.
///
/// # Safety
/// `sign` must point at the 256-entry code table.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq3_sign_pair(sign: *const u64, aux: u32) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    _mm256_setr_epi64x(
        *sign.add((aux & 127) as usize) as i64,
        *sign.add(((aux >> 7) & 127) as usize) as i64,
        *sign.add(((aux >> 14) & 127) as usize) as i64,
        *sign.add(((aux >> 21) & 127) as usize) as i64,
    )
}

/// IQ4_XS: two rows against `MULTI_TILE_IQ_PAIR` activations.
/// Mirrors [`multi_q8_act_iq4_xs`] per row; a group's 32 codebook values are
/// decoded once per row and dotted against one shared activation load, with
/// blocks and groups ascending so each row's float chain is unchanged.
///
/// # Safety
/// AVX2; every activation must match both rows' length, and both rows must be
/// the same width.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_q8_act_iq4_xs_rowpair(
    r0: &[u8],
    r1: &[u8],
    sel: ActSel<'_>,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    use crate::iq_tables::KVALUES_IQ4NL;
    use std::arch::x86_64::*;
    let mut kv = [0u8; 16];
    for (k, v) in kv.iter_mut().zip(KVALUES_IQ4NL) {
        *k = v as u8;
    }
    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(kv.as_ptr() as *const __m128i));
    let low_mask = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let (b0, _) = r0.as_chunks::<136>();
    let (b1, _) = r1.as_chunks::<136>();
    let ntok = out0.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE_IQ_PAIR).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE_IQ_PAIR];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE_IQ_PAIR];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc0 = [_mm256_setzero_ps(); MULTI_TILE_IQ_PAIR];
        let mut acc1 = [_mm256_setzero_ps(); MULTI_TILE_IQ_PAIR];
        for (b, (blk0, blk1)) in b0.iter().zip(b1.iter()).enumerate() {
            let h0 = (
                f16::from_bits(u16::from_le_bytes([blk0[0], blk0[1]])).to_f32(),
                u16::from_le_bytes([blk0[2], blk0[3]]) as u32,
                u32::from_le_bytes(blk0[4..8].try_into().unwrap()),
                blk0.as_ptr().add(8),
            );
            let h1 = (
                f16::from_bits(u16::from_le_bytes([blk1[0], blk1[1]])).to_f32(),
                u16::from_le_bytes([blk1[2], blk1[3]]) as u32,
                u32::from_le_bytes(blk1[4..8].try_into().unwrap()),
                blk1.as_ptr().add(8),
            );
            for ib in 0..8usize {
                let ls0 = ((h0.2 >> (4 * ib)) & 0xF) | (((h0.1 >> (2 * ib)) & 3) << 4);
                let ls1 = ((h1.2 >> (4 * ib)) & 0xF) | (((h1.1 >> (2 * ib)) & 3) << 4);
                let dl0 = h0.0 * (ls0 as i32 - 32) as f32;
                let dl1 = h1.0 * (ls1 as i32 - 32) as f32;
                let w0 = iq4_group_values(h0.3.add(ib * 16), table, low_mask);
                let w1 = iq4_group_values(h1.3.add(ib * 16), table, low_mask);
                let aw0 = _mm256_abs_epi8(w0);
                let aw1 = _mm256_abs_epi8(w1);
                let g = b * 8 + ib;
                for (t, (a0, a1)) in acc0[..tile]
                    .iter_mut()
                    .zip(acc1[..tile].iter_mut())
                    .enumerate()
                {
                    let x = _mm256_loadu_si256(aq[t].add(g * 32) as *const __m256i);
                    let p0 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x, w0));
                    let s0 = _mm256_madd_epi16(p0, ones);
                    let k0 = _mm256_set1_ps(dl0 * *ad[t].add(g));
                    *a0 = _mm256_add_ps(*a0, _mm256_mul_ps(_mm256_cvtepi32_ps(s0), k0));
                    let p1 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x, w1));
                    let s1 = _mm256_madd_epi16(p1, ones);
                    let k1 = _mm256_set1_ps(dl1 * *ad[t].add(g));
                    *a1 = _mm256_add_ps(*a1, _mm256_mul_ps(_mm256_cvtepi32_ps(s1), k1));
                }
            }
        }
        for t in 0..tile {
            out0[lo + t] = hsum_ps(acc0[t]);
            out1[lo + t] = hsum_ps(acc1[t]);
        }
        lo = hi;
    }
}

/// Tokens per tile in the AVX2 two-row K-quant/Q8_0 kernels: half
/// [`MULTI_TILE`], because a pair holds `2 rows * tile * 2` parity accumulators
/// (`8` `__m256`) and the two rows' decoded weight operands beside them.
pub const MULTI_TILE_KPAIR: usize = 2;

/// Q8_0: two rows against every activation in `sel`, one tile of
/// [`MULTI_TILE_KPAIR`] tokens per pass. The activation bytes of a token are
/// loaded once and dotted against both rows, which halves the shared activation
/// read traffic of a 6-thread prefill (each row keeps its own `acc0`/`acc1`
/// parity chain over ascending blocks, exactly as [`multi_q8_act_q8_0`] does),
/// so both outputs are bit-identical to two single-row calls.
///
/// # Safety
/// AVX2; both rows the same width, every activation matching it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_q8_act_q8_0_pair(
    r0: &[u8],
    r1: &[u8],
    sel: ActSel<'_>,
    o0: &mut [f32],
    o1: &mut [f32],
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let (b0, _) = r0.as_chunks::<34>();
    let (b1, _) = r1.as_chunks::<34>();
    let n = b0.len().min(b1.len());
    let ntok = o0.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE_KPAIR).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE_KPAIR];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE_KPAIR];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        // [row][token][parity]
        let mut acc = [[[_mm256_setzero_ps(); 2]; MULTI_TILE_KPAIR]; 2];
        let mut b = 0;
        while b + 1 < n {
            let (x0, x1) = (&b0[b], &b0[b + 1]);
            let (y0, y1) = (&b1[b], &b1[b + 1]);
            let d = [
                [
                    f16::from_bits(u16::from_le_bytes([x0[0], x0[1]])).to_f32(),
                    f16::from_bits(u16::from_le_bytes([x1[0], x1[1]])).to_f32(),
                ],
                [
                    f16::from_bits(u16::from_le_bytes([y0[0], y0[1]])).to_f32(),
                    f16::from_bits(u16::from_le_bytes([y1[0], y1[1]])).to_f32(),
                ],
            ];
            let w = [
                [
                    _mm256_loadu_si256(x0.as_ptr().add(2).cast::<__m256i>()),
                    _mm256_loadu_si256(x1.as_ptr().add(2).cast::<__m256i>()),
                ],
                [
                    _mm256_loadu_si256(y0.as_ptr().add(2).cast::<__m256i>()),
                    _mm256_loadu_si256(y1.as_ptr().add(2).cast::<__m256i>()),
                ],
            ];
            for t in 0..tile {
                // The reuse the pair exists for: two activation loads feed four
                // maddubs (two rows x two blocks).
                let xa = _mm256_loadu_si256(aq[t].add(b * 32) as *const __m256i);
                let xb = _mm256_loadu_si256(aq[t].add((b + 1) * 32) as *const __m256i);
                for r in 0..2 {
                    for p in 0..2 {
                        let xv = if p == 0 { xa } else { xb };
                        let s = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(
                                _mm256_abs_epi8(w[r][p]),
                                _mm256_sign_epi8(xv, w[r][p]),
                            ),
                            ones,
                        );
                        let k = _mm256_set1_ps(d[r][p] * *ad[t].add(b + p));
                        acc[r][t][p] =
                            _mm256_add_ps(acc[r][t][p], _mm256_mul_ps(_mm256_cvtepi32_ps(s), k));
                    }
                }
            }
            b += 2;
        }
        if b < n {
            let (x0, y0) = (&b0[b], &b1[b]);
            let d0 = f16::from_bits(u16::from_le_bytes([x0[0], x0[1]])).to_f32();
            let d1 = f16::from_bits(u16::from_le_bytes([y0[0], y0[1]])).to_f32();
            let w0 = _mm256_loadu_si256(x0.as_ptr().add(2).cast::<__m256i>());
            let w1 = _mm256_loadu_si256(y0.as_ptr().add(2).cast::<__m256i>());
            for t in 0..tile {
                let x = _mm256_loadu_si256(aq[t].add(b * 32) as *const __m256i);
                let s0 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x, w0)),
                    ones,
                );
                let s1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x, w1)),
                    ones,
                );
                let a = *ad[t].add(b);
                let k0 = _mm256_set1_ps(d0 * a);
                let k1 = _mm256_set1_ps(d1 * a);
                acc[0][t][0] =
                    _mm256_add_ps(acc[0][t][0], _mm256_mul_ps(_mm256_cvtepi32_ps(s0), k0));
                acc[1][t][0] =
                    _mm256_add_ps(acc[1][t][0], _mm256_mul_ps(_mm256_cvtepi32_ps(s1), k1));
            }
        }
        for t in 0..tile {
            o0[lo + t] = hsum_ps(_mm256_add_ps(acc[0][t][0], acc[0][t][1]));
            o1[lo + t] = hsum_ps(_mm256_add_ps(acc[1][t][0], acc[1][t][1]));
        }
        lo = hi;
    }
}

/// Q8_0: two rows against [`MULTI_TILE`] activations, AVX-512 + VNNI.
///
/// The 32-register file leaves room for the full token tile *and* a second
/// weight row: `2 rows * 4 tokens * 2` parity accumulators (`16` `__m256`) sit
/// beside the two 512-bit weight operands and their absolutes. One 512-bit
/// activation load per token therefore feeds four `vpdpbusd` (two rows x two
/// blocks) instead of two, so the activation read traffic of the shared
/// prefill act set halves without shrinking the token tile -- the weight
/// bytes are still read once per tile. Per row and token the accumulator
/// chains are the ones [`multi_q8_act_q8_0_avx512`] keeps, so both outputs are
/// bit-identical to two single-row calls.
///
/// # Safety
/// AVX512F/BW/VL/VNNI; both rows the same width, every activation matching it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn multi_q8_act_q8_0_pair_avx512(
    r0: &[u8],
    r1: &[u8],
    sel: ActSel<'_>,
    o0: &mut [f32],
    o1: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let (b0, _) = r0.as_chunks::<34>();
    let (b1, _) = r1.as_chunks::<34>();
    let n = b0.len().min(b1.len());
    let ntok = o0.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc = [[[_mm256_setzero_ps(); 2]; MULTI_TILE]; 2];
        let mut b = 0;
        while b + 1 < n {
            let (x0, x1) = (&b0[b], &b0[b + 1]);
            let (y0, y1) = (&b1[b], &b1[b + 1]);
            let d = [
                [
                    f16::from_bits(u16::from_le_bytes([x0[0], x0[1]])).to_f32(),
                    f16::from_bits(u16::from_le_bytes([x1[0], x1[1]])).to_f32(),
                ],
                [
                    f16::from_bits(u16::from_le_bytes([y0[0], y0[1]])).to_f32(),
                    f16::from_bits(u16::from_le_bytes([y1[0], y1[1]])).to_f32(),
                ],
            ];
            let w = [
                join512(
                    _mm256_loadu_si256(x0.as_ptr().add(2).cast::<__m256i>()),
                    _mm256_loadu_si256(x1.as_ptr().add(2).cast::<__m256i>()),
                ),
                join512(
                    _mm256_loadu_si256(y0.as_ptr().add(2).cast::<__m256i>()),
                    _mm256_loadu_si256(y1.as_ptr().add(2).cast::<__m256i>()),
                ),
            ];
            let aw = [_mm512_abs_epi8(w[0]), _mm512_abs_epi8(w[1])];
            for t in 0..tile {
                let x = _mm512_loadu_si512(aq[t].add(b * 32) as *const __m512i);
                let a = *ad[t].add(b);
                let a2 = *ad[t].add(b + 1);
                for r in 0..2 {
                    let dots = _mm512_dpbusd_epi32(zero, aw[r], signb(x, w[r]));
                    let k0 = _mm256_set1_ps(d[r][0] * a);
                    let k1 = _mm256_set1_ps(d[r][1] * a2);
                    acc[r][t][0] = _mm256_add_ps(
                        acc[r][t][0],
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(dots)), k0),
                    );
                    acc[r][t][1] = _mm256_add_ps(
                        acc[r][t][1],
                        _mm256_mul_ps(_mm256_cvtepi32_ps(hi256(dots)), k1),
                    );
                }
            }
            b += 2;
        }
        if b < n {
            let (x0, y0) = (&b0[b], &b1[b]);
            let d0 = f16::from_bits(u16::from_le_bytes([x0[0], x0[1]])).to_f32();
            let d1 = f16::from_bits(u16::from_le_bytes([y0[0], y0[1]])).to_f32();
            let w0 = _mm256_loadu_si256(x0.as_ptr().add(2).cast::<__m256i>());
            let w1 = _mm256_loadu_si256(y0.as_ptr().add(2).cast::<__m256i>());
            let aw0 = _mm256_abs_epi8(w0);
            let aw1 = _mm256_abs_epi8(w1);
            for t in 0..tile {
                let x = _mm256_loadu_si256(aq[t].add(b * 32) as *const __m256i);
                let s0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw0, signb256(x, w0));
                let s1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw1, signb256(x, w1));
                let a = *ad[t].add(b);
                let k0 = _mm256_set1_ps(d0 * a);
                let k1 = _mm256_set1_ps(d1 * a);
                acc[0][t][0] =
                    _mm256_add_ps(acc[0][t][0], _mm256_mul_ps(_mm256_cvtepi32_ps(s0), k0));
                acc[1][t][0] =
                    _mm256_add_ps(acc[1][t][0], _mm256_mul_ps(_mm256_cvtepi32_ps(s1), k1));
            }
        }
        for t in 0..tile {
            o0[lo + t] = hsum_ps(_mm256_add_ps(acc[0][t][0], acc[0][t][1]));
            o1[lo + t] = hsum_ps(_mm256_add_ps(acc[1][t][0], acc[1][t][1]));
        }
        lo = hi;
    }
}

/// Q6_K: two rows against [`MULTI_TILE_KPAIR`] activations.
///
/// Mirrors [`multi_q8_act_q6_k`] per row: the block's `ql`/`qh`/`sc` bytes are
/// decoded once for both rows, then every token's 32 activation bytes are
/// loaded once and dotted against both rows' group quants (`2` rows x `2`
/// tokens of parity accumulators = `8` `__m256`), so the shared activation read
/// traffic halves. Per row and token the accumulator chains, the group order
/// and the float order are the single-row kernel's, so both outputs are
/// bit-identical to two [`dot_row_q8_act_multi_k`] calls.
///
/// # Safety
/// AVX2; both rows the same width, every activation matching it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_q8_act_q6_k_pair(
    r0: &[u8],
    r1: &[u8],
    sel: ActSel<'_>,
    o0: &mut [f32],
    o1: &mut [f32],
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let low4 = _mm256_set1_epi8(0x0F);
    let high2 = _mm256_set1_epi8(0x30);
    let c32 = _mm256_set1_epi8(32);
    let (b0, _) = r0.as_chunks::<210>();
    let (b1, _) = r1.as_chunks::<210>();
    let n = b0.len().min(b1.len());
    let ntok = o0.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE_KPAIR).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE_KPAIR];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE_KPAIR];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc = [[[_mm256_setzero_ps(); 2]; MULTI_TILE_KPAIR]; 2];
        for b in 0..n {
            let rows = [&b0[b], &b1[b]];
            let d = [
                f16::from_bits(u16::from_le_bytes([rows[0][208], rows[0][209]])).to_f32(),
                f16::from_bits(u16::from_le_bytes([rows[1][208], rows[1][209]])).to_f32(),
            ];
            for nn in 0..2usize {
                for q in 0..4usize {
                    // Group quants of both rows for this 32-value group.
                    let mut qs = [_mm256_setzero_si256(); 2];
                    let mut kv = [_mm256_setzero_ps(); 2];
                    for r in 0..2 {
                        // The high bits live in *this* row's `qh` plane, so every
                        // row shifts its own word.
                        let hw = _mm256_loadu_si256(
                            rows[r].as_ptr().add(128 + nn * 32).cast::<__m256i>(),
                        );
                        let hv = match q {
                            0 => _mm256_and_si256(_mm256_slli_epi16(hw, 4), high2),
                            1 => _mm256_and_si256(_mm256_slli_epi16(hw, 2), high2),
                            2 => _mm256_and_si256(hw, high2),
                            _ => _mm256_and_si256(_mm256_srli_epi16(hw, 2), high2),
                        };
                        let ql = rows[r].as_ptr();
                        let lw =
                            _mm256_loadu_si256(ql.add(nn * 64 + (q & 1) * 32).cast::<__m256i>());
                        let nib = if q < 2 {
                            _mm256_and_si256(lw, low4)
                        } else {
                            _mm256_and_si256(_mm256_srli_epi16(lw, 4), low4)
                        };
                        let qu = _mm256_or_si256(nib, hv);
                        qs[r] = _mm256_sub_epi8(qu, c32);
                        let base = nn * 8 + 2 * q;
                        let sc = rows[r].as_ptr().add(192);
                        let k0 = d[r] * (*sc.add(base) as i8) as f32;
                        let k1 = d[r] * (*sc.add(base + 1) as i8) as f32;
                        kv[r] = _mm256_insertf128_ps(
                            _mm256_castps128_ps256(_mm_set1_ps(k0)),
                            _mm_set1_ps(k1),
                            1,
                        );
                    }
                    let g = b * 8 + nn * 4 + q;
                    for t in 0..tile {
                        // One activation load, two rows.
                        let x = _mm256_loadu_si256(aq[t].add(g * 32) as *const __m256i);
                        let a = *ad[t].add(g);
                        for r in 0..2 {
                            let pairs = _mm256_maddubs_epi16(
                                _mm256_abs_epi8(qs[r]),
                                _mm256_sign_epi8(x, qs[r]),
                            );
                            let s = _mm256_madd_epi16(pairs, ones);
                            let k = _mm256_mul_ps(kv[r], _mm256_set1_ps(a));
                            let term = _mm256_mul_ps(_mm256_cvtepi32_ps(s), k);
                            acc[r][t][q & 1] = _mm256_add_ps(acc[r][t][q & 1], term);
                        }
                    }
                }
            }
        }
        for t in 0..tile {
            o0[lo + t] = hsum_ps(_mm256_add_ps(acc[0][t][0], acc[0][t][1]));
            o1[lo + t] = hsum_ps(_mm256_add_ps(acc[1][t][0], acc[1][t][1]));
        }
        lo = hi;
    }
}

/// Q5_K: two rows against [`MULTI_TILE_KPAIR`] activations.
///
/// Mirrors [`multi_q8_act_q5_k`] per row: a 64-value group's high-bit plane,
/// six-bit scale/min pair and low nibbles are decoded once for both rows, then
/// each token's activation bytes are loaded once and used for both rows'
/// `sq` term *and* the (row-independent) `sx` sum. So the shared activation
/// read traffic halves and one `maddubs(ones, x)` serves two rows. Per row and
/// token the accumulator chains and float order are the single-row kernel's
/// (`term = sq*(d*sc*a) - sx*(dmin*m*a)`, parity by `qi`), so both outputs are
/// bit-identical to two [`dot_row_q8_act_multi_k`] calls.
///
/// # Safety
/// AVX2; both rows the same width, every activation matching it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_q8_act_q5_k_pair(
    r0: &[u8],
    r1: &[u8],
    sel: ActSel<'_>,
    o0: &mut [f32],
    o1: &mut [f32],
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let ones8 = _mm256_set1_epi8(1);
    let low4 = _mm256_set1_epi8(0x0F);
    let c16 = _mm256_set1_epi8(16);
    let (b0, _) = r0.as_chunks::<176>();
    let (b1, _) = r1.as_chunks::<176>();
    let n = b0.len().min(b1.len());
    let ntok = o0.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE_KPAIR).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE_KPAIR];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE_KPAIR];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc = [[[_mm256_setzero_ps(); 2]; MULTI_TILE_KPAIR]; 2];
        for b in 0..n {
            let rows = [&b0[b], &b1[b]];
            let d = [
                f16::from_bits(u16::from_le_bytes([rows[0][0], rows[0][1]])).to_f32(),
                f16::from_bits(u16::from_le_bytes([rows[1][0], rows[1][1]])).to_f32(),
            ];
            let dmin = [
                f16::from_bits(u16::from_le_bytes([rows[0][2], rows[0][3]])).to_f32(),
                f16::from_bits(u16::from_le_bytes([rows[1][2], rows[1][3]])).to_f32(),
            ];
            for g in 0..4usize {
                let mut q = [[_mm256_setzero_si256(); 2]; 2]; // [row][qi]
                let mut kq = [[0.0f32; 2]; 2];
                let mut km = [[0.0f32; 2]; 2];
                for r in 0..2 {
                    let bit0 = _mm256_set1_epi8((1u8 << (2 * g)) as i8);
                    let bit1 = _mm256_set1_epi8((2u8 << (2 * g)) as i8);
                    // The high-bit plane is this row's own `qh`.
                    let hw = _mm256_loadu_si256(rows[r].as_ptr().add(16).cast::<__m256i>());
                    let hi0 =
                        _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hw, bit0), bit0), c16);
                    let hi1 =
                        _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hw, bit1), bit1), c16);
                    for qi in 0..2usize {
                        let scales = &rows[r][4..16];
                        let (sc, m) = get_scale_min_k4(2 * g + qi, scales);
                        kq[r][qi] = d[r] * sc as f32;
                        km[r][qi] = dmin[r] * m as f32;
                        let ql =
                            _mm256_loadu_si256(rows[r].as_ptr().add(48 + g * 32).cast::<__m256i>());
                        q[r][qi] = if qi == 0 {
                            _mm256_or_si256(_mm256_and_si256(ql, low4), hi0)
                        } else {
                            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), low4), hi1)
                        };
                    }
                }
                for qi in 0..2usize {
                    let gi = b * 8 + 2 * g + qi;
                    for t in 0..tile {
                        let adg = *ad[t].add(gi);
                        let x = _mm256_loadu_si256(aq[t].add(gi * 32) as *const __m256i);
                        // Row-independent: the activation sum feeds both rows.
                        let sx = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x), ones);
                        let sxv = _mm256_cvtepi32_ps(sx);
                        for r in 0..2 {
                            let sq = _mm256_madd_epi16(_mm256_maddubs_epi16(q[r][qi], x), ones);
                            let term = _mm256_sub_ps(
                                _mm256_mul_ps(
                                    _mm256_cvtepi32_ps(sq),
                                    _mm256_set1_ps(kq[r][qi] * adg),
                                ),
                                _mm256_mul_ps(sxv, _mm256_set1_ps(km[r][qi] * adg)),
                            );
                            acc[r][t][qi] = _mm256_add_ps(acc[r][t][qi], term);
                        }
                    }
                }
            }
        }
        for t in 0..tile {
            o0[lo + t] = hsum_ps(_mm256_add_ps(acc[0][t][0], acc[0][t][1]));
            o1[lo + t] = hsum_ps(_mm256_add_ps(acc[1][t][0], acc[1][t][1]));
        }
        lo = hi;
    }
}

/// Q8_0 weights against `MULTI_TILE` f32 activations.
/// Mirrors [`dot_q8_0_avx2`]: one 8-lane `acc` per block, `hsum(acc) * d` added
/// to the running total in block order.
///
/// # Safety
/// AVX2; `xs` must hold `out.len() * cols` values and `row` `cols` weights.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_f32_q8_0(row: &[u8], xs: &[f32], cols: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let (blocks, _) = row.as_chunks::<34>();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE).min(ntok);
        let tile = hi - lo;
        let mut total = [0.0f32; MULTI_TILE];
        for (b, block) in blocks.iter().enumerate() {
            let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            // The block's 32 quants widened to i32 lanes once, then reused by
            // every token (the single-token kernel repeats this per token).
            let mut w = [_mm256_setzero_si256(); 4];
            for (j, slot) in w.iter_mut().enumerate() {
                let q = _mm_loadl_epi64(block[2 + j * 8..].as_ptr() as *const __m128i);
                *slot = _mm256_cvtepi8_epi32(q);
            }
            for (t, tot) in total[..tile].iter_mut().enumerate() {
                let xp = xs.as_ptr().add((lo + t) * cols + b * 32);
                let mut acc = _mm256_setzero_ps();
                for (j, wq) in w.iter().enumerate() {
                    acc = _mm256_add_ps(
                        acc,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(*wq), _mm256_loadu_ps(xp.add(j * 8))),
                    );
                }
                *tot += hsum_ps(acc) * d;
            }
        }
        out[lo..lo + tile].copy_from_slice(&total[..tile]);
        lo = hi;
    }
}

/// IQ3_XXS against `MULTI_TILE` f32 activations.
/// Mirrors [`dot_iq3_xxs_avx2`]: per group one 8-lane `acc` over its four
/// 8-value slices, `hsum(acc) * db` added to the total in group order.
///
/// # Safety
/// AVX2; `xs` must hold `out.len() * cols` values and `row` `cols` weights.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_f32_iq3_xxs(row: &[u8], xs: &[f32], cols: usize, out: &mut [f32]) {
    use crate::iq_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS};
    use std::arch::x86_64::*;
    const fn grid_f32() -> [[f32; 4]; 256] {
        let mut t = [[0.0f32; 4]; 256];
        let mut i = 0;
        while i < 256 {
            let b = IQ3XXS_GRID[i].to_le_bytes();
            t[i] = [b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32];
            i += 1;
        }
        t
    }
    const fn sign_f32() -> [[f32; 8]; 256] {
        let mut t = [[1.0f32; 8]; 256];
        let mut c = 0;
        while c < 256 {
            let mut j = 0;
            while j < 8 {
                if (c >> j) & 1 != 0 {
                    t[c][j] = -1.0;
                }
                j += 1;
            }
            c += 1;
        }
        t
    }
    static GRID: [[f32; 4]; 256] = grid_f32();
    static SIGNS: [[f32; 8]; 256] = sign_f32();
    let (blocks, _) = row.as_chunks::<98>();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE).min(ntok);
        let tile = hi - lo;
        let mut total = [0.0f32; MULTI_TILE];
        for (b, block) in blocks.iter().enumerate() {
            let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            let qp = block.as_ptr().add(2);
            let sp = block.as_ptr().add(66);
            for ib32 in 0..8usize {
                let aux = i32::from_le_bytes(*sp.add(4 * ib32).cast::<[u8; 4]>()) as u32;
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                let qs = qp.add(ib32 * 8);
                // The group's grid-times-sign product is weight-only: the
                // single-token kernel rebuilds it once per token.
                let mut qf = [_mm256_setzero_ps(); 4];
                for (l, slot) in qf.iter_mut().enumerate() {
                    let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    let i1 = *qs.add(2 * l) as usize;
                    let i2 = *qs.add(2 * l + 1) as usize;
                    let q = _mm256_insertf128_ps(
                        _mm256_castps128_ps256(_mm_loadu_ps(GRID[i1].as_ptr())),
                        _mm_loadu_ps(GRID[i2].as_ptr()),
                        1,
                    );
                    let sg = _mm256_loadu_ps(SIGNS[signs as usize].as_ptr());
                    *slot = _mm256_mul_ps(q, sg);
                }
                for (t, tot) in total[..tile].iter_mut().enumerate() {
                    let xp = xs.as_ptr().add((lo + t) * cols + b * 256 + ib32 * 32);
                    let mut acc = _mm256_setzero_ps();
                    for (l, qv) in qf.iter().enumerate() {
                        let xv = _mm256_loadu_ps(xp.add(l * 8));
                        acc = _mm256_add_ps(acc, _mm256_mul_ps(*qv, xv));
                    }
                    *tot += hsum_ps(acc) * db;
                }
            }
        }
        out[lo..lo + tile].copy_from_slice(&total[..tile]);
        lo = hi;
    }
}

/// IQ4_XS against `MULTI_TILE` f32 activations.
/// Mirrors [`dot_iq4_xs_avx2`]'s per-block reduction: group `ib`'s four
/// pre-scaled 8-lane slices fold into `acc0` (low nibbles) and `acc1` (high
/// nibbles) in the same order, and `hsum(acc0 + acc1)` is added to the token's
/// total in block order.
///
/// # Safety
/// AVX2; `xs` must hold `out.len() * cols` values and `row` `cols` weights.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_f32_iq4_xs(row: &[u8], xs: &[f32], cols: usize, out: &mut [f32]) {
    use crate::iq_tables::KVALUES_IQ4NL;
    use std::arch::x86_64::*;
    let mut kv = [0u8; 16];
    for (k, v) in kv.iter_mut().zip(KVALUES_IQ4NL) {
        *k = v as u8;
    }
    let table = _mm_loadu_si128(kv.as_ptr() as *const __m128i);
    let low_mask = _mm_set1_epi8(0x0F);
    let (blocks, _) = row.as_chunks::<136>();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE).min(ntok);
        let tile = hi - lo;
        let mut total = [0.0f32; MULTI_TILE];
        for (b, block) in blocks.iter().enumerate() {
            let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            let scales_h = u16::from_le_bytes([block[2], block[3]]) as i32;
            let scales_l = u32::from_le_bytes(block[4..8].try_into().unwrap()) as i32;
            let qp = block.as_ptr().add(8);
            // Lane ib is group ib's six-bit scale, as in the single kernel.
            let sl = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(scales_l));
            let lo4 = _mm_and_si128(sl, _mm_set1_epi32(0x0F));
            let hi4 = _mm_and_si128(_mm_srli_epi32(sl, 4), _mm_set1_epi32(0x0F));
            let sh = _mm_and_si128(
                _mm_srlv_epi32(_mm_set1_epi32(scales_h), _mm_setr_epi32(0, 4, 8, 12)),
                _mm_set1_epi32(0x0F),
            );
            let evens = _mm_or_si128(lo4, _mm_slli_epi32(_mm_and_si128(sh, _mm_set1_epi32(3)), 4));
            let odds = _mm_or_si128(
                hi4,
                _mm_slli_epi32(_mm_and_si128(_mm_srli_epi32(sh, 2), _mm_set1_epi32(3)), 4),
            );
            let ls = _mm256_set_m128i(
                _mm_unpackhi_epi32(evens, odds),
                _mm_unpacklo_epi32(evens, odds),
            );
            let dlv = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_sub_epi32(ls, _mm256_set1_epi32(32))),
                _mm256_set1_ps(d),
            );
            let mut dl = [0.0f32; 8];
            _mm256_storeu_ps(dl.as_mut_ptr(), dlv);
            let mut acc0 = [_mm256_setzero_ps(); MULTI_TILE];
            let mut acc1 = [_mm256_setzero_ps(); MULTI_TILE];
            for (ib, &dli) in dl.iter().enumerate() {
                let dlb = _mm256_set1_ps(dli);
                let qv = _mm_loadu_si128(qp.add(ib * 16) as *const __m128i);
                let vl = _mm_shuffle_epi8(table, _mm_and_si128(qv, low_mask));
                let vh = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(qv, 4), low_mask));
                // Weight-only products, formed exactly as the single-token
                // kernel forms them: (value * group_scale) then * x.
                let va = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vl)), dlb);
                let vb = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vl, 8))),
                    dlb,
                );
                let vc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vh)), dlb);
                let ve = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vh, 8))),
                    dlb,
                );
                for (t, (a0, a1)) in acc0[..tile]
                    .iter_mut()
                    .zip(acc1[..tile].iter_mut())
                    .enumerate()
                {
                    let xb = xs.as_ptr().add((lo + t) * cols + b * 256 + ib * 32);
                    *a0 = _mm256_add_ps(*a0, _mm256_mul_ps(va, _mm256_loadu_ps(xb)));
                    *a0 = _mm256_add_ps(*a0, _mm256_mul_ps(vb, _mm256_loadu_ps(xb.add(8))));
                    *a1 = _mm256_add_ps(*a1, _mm256_mul_ps(vc, _mm256_loadu_ps(xb.add(16))));
                    *a1 = _mm256_add_ps(*a1, _mm256_mul_ps(ve, _mm256_loadu_ps(xb.add(24))));
                }
            }
            for (tot, (a0, a1)) in total[..tile]
                .iter_mut()
                .zip(acc0[..tile].iter().zip(acc1[..tile].iter()))
            {
                *tot += hsum_ps(_mm256_add_ps(*a0, *a1));
            }
        }
        out[lo..lo + tile].copy_from_slice(&total[..tile]);
        lo = hi;
    }
}

// ---------------------------------------------------------------------------
// Multi-activation kernels, AVX-512 + VNNI lane width.
//
// Same contract as the AVX2 multi kernels above: one weight operand decoded
// once per group, `MULTI_TILE` activations dotted against it, and *bit-identical*
// output. Two things make that hold:
//
// * The integer side is a straight substitution. `vpdpbusd` sums four u8*i8
//   products into one i32 lane where AVX2 needs `maddubs`+`madd` (a saturating
//   16-bit step that is a no-op for these magnitudes, see the note on the
//   single-act AVX-512 kernels). `signb`/`signb_nonzero` reproduce `psignb`
//   (the latter's wraparound at -128 included), and `_mm512_abs_epi8` the
//   unsigned weight operand. Every product still lands in the same i32 lane.
// * The float side is untouched. A 512-bit `vpdpbusd` carries two consecutive
//   groups' i32 partial sums (lanes 0..7 = group 2k, 8..15 = group 2k+1); both
//   kernels split the halves out *before* any float math and add them to the
//   same 8-lane accumulator, in the same order, that the AVX2 multi kernel
//   uses (`acc0`/`acc1` alternating per block for Q8_0, one `acc` per token
//   added group-by-group for IQ3/IQ4). Folding two groups into one 16-lane
//   accumulator would reorder the float adds and change the bits.
//
// Dispatch: [`multi_avx512_enabled`] is the master switch (hardware + default,
// `SPILE_MULTI_AVX512=0`/`1` forces it off/on), and the per-type tables below
// keep the types whose 512-bit form measured *slower* on the target part on
// their AVX2 kernel. Only the two q8-activation types that won are on by
// default; `SPILE_MULTI_AVX512=1` arms every kernel here so another part can be
// re-measured without touching code.
// ---------------------------------------------------------------------------

/// Master switch for the AVX-512 multi kernels: **off by default**.
///
/// Re-measured on the target part (i5-11400H, single thread, 2048 wide, 256
/// rows, 64 activations, GMAC/s, multi kernel only): AVX2 -> AVX-512 VNNI
/// Q8_0 55.5 -> 50.9, IQ4_XS 61.8 -> 52.0, IQ3_XXS 40.6 -> 27.9 (forced).
/// The bias-trick rewrite of the int8 step (`dpbusd_precharge` + `act_biased`:
/// one `xor` per token per group instead of `vpmovb2m` + masked `vpsubb`) is
/// bit-exact but does not change that - these 512-bit forms split into two
/// 256-bit uops on this part, so the wide path pays a width tax the AVX2
/// kernels never see, and IQ3_XXS additionally pays the grid gather. Every
/// type therefore keeps its AVX2 multi kernel, and Q4_K (whose experts used to
/// miss the multi path entirely) has no 512-bit form at all.
/// `SPILE_MULTI_AVX512=0` turns the whole family off, `=1` turns it on with the
/// per-type tables below, and `=all` forces every kernel including the types
/// that lost here - the way to re-measure another part without touching code.
#[cfg(target_arch = "x86_64")]
const MULTI_AVX512_DEFAULT: bool = false;

/// The hardware question: AVX2 plus the AVX-512 int8 subset (F + BW + VL + VNNI).
#[cfg(target_arch = "x86_64")]
fn multi_avx512_hw() -> bool {
    use std::sync::OnceLock;
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        avx2_available()
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
    })
}

/// Whether the multi-activation dots may take an AVX-512 kernel at all.
///
/// Independent of `SPILE_AVX512` (the single-act opt-in): forcing that env var
/// must not silently downgrade these kernels, and these must not route a
/// multi-token window through the single-act path.
#[cfg(target_arch = "x86_64")]
fn multi_avx512_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        multi_avx512_hw()
            && match std::env::var("SPILE_MULTI_AVX512").ok().as_deref() {
                Some("0") => false,
                Some("1") | Some("all") => true,
                _ => MULTI_AVX512_DEFAULT,
            }
    })
}

/// `SPILE_MULTI_AVX512=all`: force every AVX-512 kernel in this file, including
/// the ones the tables below leave off because they measured slower here.
#[cfg(target_arch = "x86_64")]
fn multi_avx512_forced() -> bool {
    // Cached: this is asked once per weight row by the safe multi entry, and
    // `std::env::var` allocates under the environment lock.
    use std::sync::OnceLock;
    static FORCED: OnceLock<bool> = OnceLock::new();
    *FORCED.get_or_init(|| {
        multi_avx512_enabled() && std::env::var("SPILE_MULTI_AVX512").is_ok_and(|v| v == "all")
    })
}

/// Which types take the 512-bit q8-activation kernel.
///
/// Measured on the target part (i5-11400H, 64 activations, single thread, 2048
/// wide, GMAC/s AVX2 multi -> AVX-512 multi, two rounds): Q8_0 44.8 -> 52.3,
/// IQ4_XS 46.7 -> 51.6, IQ3_XXS 36.6 -> 27.9. IQ3 loses because `vpdpbusd`
/// has no 512-bit `vpsignb` to pair with: folding the sign into the activation
/// costs three 512-bit ops per group against one 256-bit `psignb`, and the
/// 16-lane grid gather is slower than sixteen scalar loads plus `setr`.
#[cfg(target_arch = "x86_64")]
fn multi_avx512_q8_act(ty: GgmlType) -> bool {
    multi_avx512_enabled()
        && (multi_avx512_forced() || matches!(ty, GgmlType::Q8_0 | GgmlType::IQ4_XS))
}

/// Which types take the 512-bit f32-activation kernel.
///
/// Nothing does by default: the per-token float chain has to stay 8-lane to be
/// bit-exact, so only the block decode widens, and measured that is parity to a
/// loss (Q8_0 27.2 -> 26.6, IQ4_XS 36.8 -> 32.9 GMAC/s at 64 activations).
#[cfg(target_arch = "x86_64")]
fn multi_avx512_f32(ty: GgmlType) -> bool {
    multi_avx512_forced() && matches!(ty, GgmlType::Q8_0 | GgmlType::IQ4_XS)
}

/// Q8_0 weights against `MULTI_TILE` Q8_0 activations, AVX-512 + VNNI.
/// Mirrors [`multi_q8_act_q8_0`]: two blocks per step into `acc0`/`acc1`, the
/// odd tail block into `acc0`, `hsum(acc0 + acc1)`.
///
/// # Safety
/// AVX512F/BW/VL/VNNI; every activation must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn multi_q8_act_q8_0_avx512(row: &[u8], sel: ActSel<'_>, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let (blocks, _) = row.as_chunks::<34>();
    let n = blocks.len();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc0 = [_mm256_setzero_ps(); MULTI_TILE];
        let mut acc1 = [_mm256_setzero_ps(); MULTI_TILE];
        let mut b = 0;
        while b + 1 < n {
            let blk0 = &blocks[b];
            let blk1 = &blocks[b + 1];
            let d0 = f16::from_bits(u16::from_le_bytes([blk0[0], blk0[1]])).to_f32();
            let d1 = f16::from_bits(u16::from_le_bytes([blk1[0], blk1[1]])).to_f32();
            // Blocks b and b+1 are 32 activation quants each, contiguous.
            let w = join512(
                _mm256_loadu_si256(blk0.as_ptr().add(2).cast::<__m256i>()),
                _mm256_loadu_si256(blk1.as_ptr().add(2).cast::<__m256i>()),
            );
            // Signed weights stay the signed operand; the +128 bias on the
            // activations is paid for once here, not once per token.
            let pre = dpbusd_precharge(w);
            for t in 0..tile {
                let x = _mm512_loadu_si512(aq[t].add(b * 32) as *const __m512i);
                let dots = _mm512_dpbusd_epi32(pre, act_biased(x), w);
                let k0 = _mm256_set1_ps(d0 * *ad[t].add(b));
                let k1 = _mm256_set1_ps(d1 * *ad[t].add(b + 1));
                acc0[t] = _mm256_add_ps(
                    acc0[t],
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(dots)), k0),
                );
                acc1[t] =
                    _mm256_add_ps(acc1[t], _mm256_mul_ps(_mm256_cvtepi32_ps(hi256(dots)), k1));
            }
            b += 2;
        }
        if b < n {
            let blk = &blocks[b];
            let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
            let w = _mm256_loadu_si256(blk.as_ptr().add(2).cast::<__m256i>());
            let pre = dpbusd_precharge256(w);
            for (t, a0) in acc0[..tile].iter_mut().enumerate() {
                let x = _mm256_loadu_si256(aq[t].add(b * 32) as *const __m256i);
                let xb = _mm256_xor_si256(x, _mm256_set1_epi8(0x80u8 as i8));
                let s = _mm256_dpbusd_epi32(pre, xb, w);
                let k = _mm256_set1_ps(d * *ad[t].add(b));
                *a0 = _mm256_add_ps(*a0, _mm256_mul_ps(_mm256_cvtepi32_ps(s), k));
            }
        }
        for t in 0..tile {
            out[lo + t] = hsum_ps(_mm256_add_ps(acc0[t], acc1[t]));
        }
        lo = hi;
    }
}

/// 256-bit `psignb` with the same zero-weight semantics as [`signb`], for the
/// Q8_0 tail block (Q8_0 quants do contain zeros).
///
/// # Safety
/// AVX2 + AVX512VL/VNNI (for `vpdpbusd`); `x`/`w` are full 32-byte vectors.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn signb256(
    x: std::arch::x86_64::__m256i,
    w: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // `_mm256_sign_epi8` is exactly psignb; nothing to rebuild at this width.
    _mm256_sign_epi8(x, w)
}

/// IQ3_XXS weights against `MULTI_TILE` Q8_0 activations, AVX-512 + VNNI:
/// two 32-value groups per iteration (one grid gather, one `vpdpbusd`), each
/// token's group contribution added to its own 8-lane accumulator in ascending
/// group order - exactly [`multi_q8_act_iq3_xxs`].
///
/// # Safety
/// AVX512F/BW/VL/VNNI; every activation must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn multi_q8_act_iq3_xxs_avx512(row: &[u8], sel: ActSel<'_>, out: &mut [f32]) {
    use crate::iq_tables::IQ3XXS_GRID;
    use std::arch::x86_64::*;
    static NEG: [u64; 256] = iq3_neg_masks();
    let grid = IQ3XXS_GRID.as_ptr() as *const i32;
    let (blocks, _) = row.as_chunks::<98>();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE_IQ).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE_IQ];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE_IQ];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); MULTI_TILE_IQ];
        for (b, block) in blocks.iter().enumerate() {
            let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            let qp = block.as_ptr().add(2);
            let sp = block.as_ptr().add(66);
            for ib in 0..4usize {
                let aux0 = u32::from_le_bytes(*sp.add(8 * ib).cast::<[u8; 4]>());
                let aux1 = u32::from_le_bytes(*sp.add(8 * ib + 4).cast::<[u8; 4]>());
                let db0 = d * (0.5 + (aux0 >> 28) as f32) * 0.5;
                let db1 = d * (0.5 + (aux1 >> 28) as f32) * 0.5;
                // 16 grid indices are contiguous. Two 8-lane gathers into a
                // joined 512-bit weight beat one 16-lane `vpgatherdd`, which
                // microcodes much worse on this part.
                let idx = _mm_loadu_si128(qp.add(16 * ib) as *const __m128i);
                let w = join512(
                    _mm256_i32gather_epi32::<4>(grid, _mm256_cvtepu8_epi32(idx)),
                    _mm256_i32gather_epi32::<4>(grid, _mm256_cvtepu8_epi32(_mm_srli_si128(idx, 8))),
                );
                let sg = _mm512_setr_epi64(
                    NEG[(aux0 & 127) as usize] as i64,
                    NEG[((aux0 >> 7) & 127) as usize] as i64,
                    NEG[((aux0 >> 14) & 127) as usize] as i64,
                    NEG[((aux0 >> 21) & 127) as usize] as i64,
                    NEG[(aux1 & 127) as usize] as i64,
                    NEG[((aux1 >> 7) & 127) as usize] as i64,
                    NEG[((aux1 >> 14) & 127) as usize] as i64,
                    NEG[((aux1 >> 21) & 127) as usize] as i64,
                );
                // `(mag ^ mask) - mask` signs the gathered magnitude once per
                // group instead of `psignb`-ing every token's activation.
                let ws = _mm512_sub_epi8(_mm512_xor_si512(w, sg), sg);
                let pre = dpbusd_precharge(ws);
                let g = b * 8 + 2 * ib;
                for (t, a) in acc[..tile].iter_mut().enumerate() {
                    let x = _mm512_loadu_si512(aq[t].add(g * 32) as *const __m512i);
                    let dots = _mm512_dpbusd_epi32(pre, act_biased(x), ws);
                    let s0 = _mm256_set1_ps(db0 * *ad[t].add(g));
                    let s1 = _mm256_set1_ps(db1 * *ad[t].add(g + 1));
                    *a = _mm256_add_ps(
                        *a,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(dots)), s0),
                    );
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(_mm256_cvtepi32_ps(hi256(dots)), s1));
                }
            }
        }
        for (o, a) in out[lo..lo + tile].iter_mut().zip(acc[..tile].iter()) {
            *o = hsum_ps(*a);
        }
        lo = hi;
    }
}

/// IQ4_XS weights against `MULTI_TILE` Q8_0 activations, AVX-512 + VNNI: two
/// groups per iteration, codebook values decoded once per pair.
/// Mirrors [`multi_q8_act_iq4_xs`]'s accumulate order.
///
/// # Safety
/// AVX512F/BW/VL/VNNI; every activation must match this row's length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn multi_q8_act_iq4_xs_avx512(row: &[u8], sel: ActSel<'_>, out: &mut [f32]) {
    use crate::iq_tables::KVALUES_IQ4NL;
    use std::arch::x86_64::*;
    let mut kv = [0u8; 16];
    for (k, v) in kv.iter_mut().zip(KVALUES_IQ4NL) {
        *k = v as u8;
    }
    let table = _mm512_broadcast_i32x4(_mm_loadu_si128(kv.as_ptr() as *const __m128i));
    let low4 = _mm512_set1_epi8(0x0F);
    let (blocks, _) = row.as_chunks::<136>();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE_IQ).min(ntok);
        let tile = hi - lo;
        let mut aq = [std::ptr::null::<i8>(); MULTI_TILE_IQ];
        let mut ad = [std::ptr::null::<f32>(); MULTI_TILE_IQ];
        for t in 0..tile {
            let act = sel.get(lo + t);
            aq[t] = act.quants().as_ptr();
            ad[t] = act.scales().as_ptr();
        }
        let mut acc = [_mm256_setzero_ps(); MULTI_TILE_IQ];
        for (b, block) in blocks.iter().enumerate() {
            let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            let scales_h = u16::from_le_bytes([block[2], block[3]]) as u32;
            let scales_l = u32::from_le_bytes(block[4..8].try_into().unwrap());
            let qp = block.as_ptr().add(8);
            for ib in 0..4usize {
                // Group 2*ib is bytes 32*ib.., group 2*ib+1 the next 16: the
                // nibble planes blend into the 64-value order the dot wants.
                let la = _mm_loadu_si128(qp.add(32 * ib) as *const __m128i);
                let lb = _mm_loadu_si128(qp.add(32 * ib + 16) as *const __m128i);
                let q = _mm512_mask_blend_epi32(
                    0xFF00,
                    _mm512_broadcast_i32x4(la),
                    _mm512_broadcast_i32x4(lb),
                );
                let qlo = _mm512_and_si512(q, low4);
                let qhi = _mm512_and_si512(_mm512_srli_epi16(q, 4), low4);
                let nib = _mm512_mask_blend_epi32(0xF0F0, qlo, qhi);
                let w = _mm512_shuffle_epi8(table, nib);
                // The codebook values are already signed: they are the signed
                // operand, and the +128 activation bias is charged once here.
                let pre = dpbusd_precharge(w);
                let g = b * 8 + 2 * ib;
                let ls0 = ((scales_l >> (4 * (2 * ib))) & 0xF)
                    | (((scales_h >> (2 * (2 * ib))) & 3) << 4);
                let ls1 = ((scales_l >> (4 * (2 * ib + 1))) & 0xF)
                    | (((scales_h >> (2 * (2 * ib + 1))) & 3) << 4);
                let dl0 = d * (ls0 as i32 - 32) as f32;
                let dl1 = d * (ls1 as i32 - 32) as f32;
                for (t, a) in acc[..tile].iter_mut().enumerate() {
                    let x = _mm512_loadu_si512(aq[t].add(g * 32) as *const __m512i);
                    let dots = _mm512_dpbusd_epi32(pre, act_biased(x), w);
                    let s0 = _mm256_set1_ps(dl0 * *ad[t].add(g));
                    let s1 = _mm256_set1_ps(dl1 * *ad[t].add(g + 1));
                    *a = _mm256_add_ps(
                        *a,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(dots)), s0),
                    );
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(_mm256_cvtepi32_ps(hi256(dots)), s1));
                }
            }
        }
        for (o, a) in out[lo..lo + tile].iter_mut().zip(acc[..tile].iter()) {
            *o = hsum_ps(*a);
        }
        lo = hi;
    }
}

/// Q8_0 weights against `MULTI_TILE` f32 activations, AVX-512: the block's 32
/// quants widen 16 at a time and are split back into the same four 8-lane i32
/// vectors [`multi_f32_q8_0`] uses, so the per-token float chain (and its
/// `hsum(acc) * d` reduction in block order) is unchanged.
///
/// # Safety
/// AVX512F; `xs` must hold `out.len() * cols` values and `row` `cols` weights.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
unsafe fn multi_f32_q8_0_avx512(row: &[u8], xs: &[f32], cols: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let (blocks, _) = row.as_chunks::<34>();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE).min(ntok);
        let tile = hi - lo;
        let mut total = [0.0f32; MULTI_TILE];
        for (b, block) in blocks.iter().enumerate() {
            let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            let mut w = [_mm256_setzero_si256(); 4];
            for j in 0..2usize {
                let q16 = _mm_loadu_si128(block.as_ptr().add(2 + j * 16).cast::<__m128i>());
                let v = _mm512_cvtepi8_epi32(q16);
                w[2 * j] = _mm512_castsi512_si256(v);
                w[2 * j + 1] = hi256(v);
            }
            for (t, tot) in total[..tile].iter_mut().enumerate() {
                let xp = xs.as_ptr().add((lo + t) * cols + b * 32);
                let mut acc = _mm256_setzero_ps();
                for (j, wq) in w.iter().enumerate() {
                    acc = _mm256_add_ps(
                        acc,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(*wq), _mm256_loadu_ps(xp.add(j * 8))),
                    );
                }
                *tot += hsum_ps(acc) * d;
            }
        }
        out[lo..lo + tile].copy_from_slice(&total[..tile]);
        lo = hi;
    }
}

/// IQ4_XS against `MULTI_TILE` f32 activations, AVX-512: the group's four
/// 8-lane `value * group_scale` planes are formed 16 lanes at a time and split
/// back before the per-token multiply, so the add order matches
/// [`multi_f32_iq4_xs`] exactly.
///
/// # Safety
/// AVX512F; `xs` must hold `out.len() * cols` values and `row` `cols` weights.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
unsafe fn multi_f32_iq4_xs_avx512(row: &[u8], xs: &[f32], cols: usize, out: &mut [f32]) {
    use crate::iq_tables::KVALUES_IQ4NL;
    use std::arch::x86_64::*;
    let mut kv = [0u8; 16];
    for (k, v) in kv.iter_mut().zip(KVALUES_IQ4NL) {
        *k = v as u8;
    }
    let table = _mm_loadu_si128(kv.as_ptr() as *const __m128i);
    let low_mask = _mm_set1_epi8(0x0F);
    let (blocks, _) = row.as_chunks::<136>();
    let ntok = out.len();
    let mut lo = 0;
    while lo < ntok {
        let hi = (lo + MULTI_TILE).min(ntok);
        let tile = hi - lo;
        let mut total = [0.0f32; MULTI_TILE];
        for (b, block) in blocks.iter().enumerate() {
            let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
            let scales_h = u16::from_le_bytes([block[2], block[3]]) as i32;
            let scales_l = u32::from_le_bytes(block[4..8].try_into().unwrap()) as i32;
            let qp = block.as_ptr().add(8);
            let sl = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(scales_l));
            let lo4 = _mm_and_si128(sl, _mm_set1_epi32(0x0F));
            let hi4 = _mm_and_si128(_mm_srli_epi32(sl, 4), _mm_set1_epi32(0x0F));
            let sh = _mm_and_si128(
                _mm_srlv_epi32(_mm_set1_epi32(scales_h), _mm_setr_epi32(0, 4, 8, 12)),
                _mm_set1_epi32(0x0F),
            );
            let evens = _mm_or_si128(lo4, _mm_slli_epi32(_mm_and_si128(sh, _mm_set1_epi32(3)), 4));
            let odds = _mm_or_si128(
                hi4,
                _mm_slli_epi32(_mm_and_si128(_mm_srli_epi32(sh, 2), _mm_set1_epi32(3)), 4),
            );
            let ls = _mm256_set_m128i(
                _mm_unpackhi_epi32(evens, odds),
                _mm_unpacklo_epi32(evens, odds),
            );
            let dlv = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_sub_epi32(ls, _mm256_set1_epi32(32))),
                _mm256_set1_ps(d),
            );
            let mut dl = [0.0f32; 8];
            _mm256_storeu_ps(dl.as_mut_ptr(), dlv);
            let mut acc0 = [_mm256_setzero_ps(); MULTI_TILE];
            let mut acc1 = [_mm256_setzero_ps(); MULTI_TILE];
            for (ib, &dli) in dl.iter().enumerate() {
                let dlb = _mm512_set1_ps(dli);
                let qv = _mm_loadu_si128(qp.add(ib * 16) as *const __m128i);
                let vl = _mm_shuffle_epi8(table, _mm_and_si128(qv, low_mask));
                let vh = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(qv, 4), low_mask));
                // One 512-bit widening covers what the single-lane kernel
                // splits into two 8-lane planes; halve it back out so the
                // per-token float adds keep their operands and order.
                let lowv = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(vl)), dlb);
                let hihv = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(vh)), dlb);
                let va = lo256_ps(lowv);
                let vb = hi256_ps(lowv);
                let vc = lo256_ps(hihv);
                let ve = hi256_ps(hihv);
                for (t, (a0, a1)) in acc0[..tile]
                    .iter_mut()
                    .zip(acc1[..tile].iter_mut())
                    .enumerate()
                {
                    let xb = xs.as_ptr().add((lo + t) * cols + b * 256 + ib * 32);
                    *a0 = _mm256_add_ps(*a0, _mm256_mul_ps(va, _mm256_loadu_ps(xb)));
                    *a0 = _mm256_add_ps(*a0, _mm256_mul_ps(vb, _mm256_loadu_ps(xb.add(8))));
                    *a1 = _mm256_add_ps(*a1, _mm256_mul_ps(vc, _mm256_loadu_ps(xb.add(16))));
                    *a1 = _mm256_add_ps(*a1, _mm256_mul_ps(ve, _mm256_loadu_ps(xb.add(24))));
                }
            }
            for (tot, (a0, a1)) in total[..tile]
                .iter_mut()
                .zip(acc0[..tile].iter().zip(acc1[..tile].iter()))
            {
                *tot += hsum_ps(_mm256_add_ps(*a0, *a1));
            }
        }
        out[lo..lo + tile].copy_from_slice(&total[..tile]);
        lo = hi;
    }
}

/// Q6_K against a Q8_0 activation, AVX-512 + VNNI: the four q-planes of one
/// half come in pairs, so two 32-value groups share one 64-byte quant load and
/// one `vpdpbusd`.
///
/// # Safety
/// The CPU must support AVX512F/BW/VL/VNNI and `act` must match this row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn q8_act_dot_q6_k_avx512(row: &[u8], act: &Q8Act) -> f32 {
    use std::arch::x86_64::*;
    let aq = act.quants().as_ptr();
    let ad = act.scales().as_ptr();
    let zero = _mm512_setzero_si512();
    let low4 = _mm512_set1_epi8(0x0F);
    let high2 = _mm256_set1_epi8(0x30);
    let c32 = _mm512_set1_epi8(32);
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (blocks, _) = row.as_chunks::<210>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[208], block[209]])).to_f32();
        let ql = block.as_ptr();
        let qh = block.as_ptr().add(128);
        let sc = block.as_ptr().add(192);
        for n in 0..2usize {
            let hw = _mm256_loadu_si256(qh.add(n * 32).cast::<__m256i>());
            let h = [
                _mm256_and_si256(_mm256_slli_epi16(hw, 4), high2),
                _mm256_and_si256(_mm256_slli_epi16(hw, 2), high2),
                _mm256_and_si256(hw, high2),
                _mm256_and_si256(_mm256_srli_epi16(hw, 2), high2),
            ];
            // One 64-byte load covers the low-nibble pair (q = 0,1) and the
            // high-nibble pair (q = 2,3): q's bytes are ql[n*64 + (q&1)*32].
            let lw = _mm512_loadu_si512(ql.add(n * 64) as *const __m512i);
            let nibs = [
                _mm512_and_si512(lw, low4),
                _mm512_and_si512(_mm512_srli_epi16(lw, 4), low4),
            ];
            for (pair, nib) in nibs.into_iter().enumerate() {
                let q0 = 2 * pair;
                let qv = _mm512_sub_epi8(_mm512_or_si512(nib, join512(h[q0], h[q0 + 1])), c32);
                let g = b * 8 + n * 4 + q0;
                let x = _mm512_loadu_si512(aq.add(g * 32) as *const __m512i);
                let dots = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(qv), signb(x, qv));
                let base = n * 8 + 2 * q0;
                let kg = *ad.add(g);
                let kg1 = *ad.add(g + 1);
                let k = [
                    d * (*sc.add(base) as i8) as f32 * kg,
                    d * (*sc.add(base + 1) as i8) as f32 * kg,
                    d * (*sc.add(base + 2) as i8) as f32 * kg1,
                    d * (*sc.add(base + 3) as i8) as f32 * kg1,
                ];
                let kv = _mm512_setr_ps(
                    k[0], k[0], k[0], k[0], k[1], k[1], k[1], k[1], k[2], k[2], k[2], k[2], k[3],
                    k[3], k[3], k[3],
                );
                let term = _mm512_mul_ps(_mm512_cvtepi32_ps(dots), kv);
                acc0 = _mm256_add_ps(acc0, lo256_ps(term));
                acc1 = _mm256_add_ps(acc1, hi256_ps(term));
            }
        }
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

/// Q5_K against a Q8_0 activation, AVX-512 + VNNI: the two 32-value subblocks
/// that share one `qs` load are done together, each with its own 6-bit scale
/// and min, and split into the two AVX2 accumulators.
///
/// # Safety
/// The CPU must support AVX512F/BW/VL/VNNI and `act` must match this row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn q8_act_dot_q5_k_avx512(row: &[u8], act: &Q8Act) -> f32 {
    use std::arch::x86_64::*;
    let aq = act.quants().as_ptr();
    let ad = act.scales().as_ptr();
    let zero = _mm512_setzero_si512();
    let ones8 = _mm512_set1_epi8(1);
    let low4 = _mm256_set1_epi8(0x0F);
    let c16 = _mm256_set1_epi8(16);
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let (blocks, _) = row.as_chunks::<176>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
        let scales = &block[4..16];
        let qh = block.as_ptr().add(16);
        let qp = block.as_ptr().add(48);
        let hw = _mm256_loadu_si256(qh.cast::<__m256i>());
        for g in 0..4usize {
            let (sc0, m0) = get_scale_min_k4(2 * g, scales);
            let (sc1, m1) = get_scale_min_k4(2 * g + 1, scales);
            let ql = _mm256_loadu_si256(qp.add(g * 32).cast::<__m256i>());
            let bit0 = _mm256_set1_epi8((1u8 << (2 * g)) as i8);
            let bit1 = _mm256_set1_epi8((2u8 << (2 * g)) as i8);
            let hi0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hw, bit0), bit0), c16);
            let hi1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hw, bit1), bit1), c16);
            let q0 = _mm256_or_si256(_mm256_and_si256(ql, low4), hi0);
            let q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), low4), hi1);
            let gi = b * 8 + 2 * g;
            let x = _mm512_loadu_si512(aq.add(gi * 32) as *const __m512i);
            let sq = _mm512_dpbusd_epi32(zero, join512(q0, q1), x);
            let sx = _mm512_dpbusd_epi32(zero, ones8, x);
            let ad0 = *ad.add(gi);
            let ad1 = *ad.add(gi + 1);
            let kq = [d * sc0 as f32 * ad0, d * sc1 as f32 * ad1];
            let km = [dmin * m0 as f32 * ad0, dmin * m1 as f32 * ad1];
            let kqv = _mm512_setr_ps(
                kq[0], kq[0], kq[0], kq[0], kq[0], kq[0], kq[0], kq[0], kq[1], kq[1], kq[1], kq[1],
                kq[1], kq[1], kq[1], kq[1],
            );
            let kmv = _mm512_setr_ps(
                km[0], km[0], km[0], km[0], km[0], km[0], km[0], km[0], km[1], km[1], km[1], km[1],
                km[1], km[1], km[1], km[1],
            );
            let term = _mm512_sub_ps(
                _mm512_mul_ps(_mm512_cvtepi32_ps(sq), kqv),
                _mm512_mul_ps(_mm512_cvtepi32_ps(sx), kmv),
            );
            acc0 = _mm256_add_ps(acc0, lo256_ps(term));
            acc1 = _mm256_add_ps(acc1, hi256_ps(term));
        }
    }
    hsum_ps(_mm256_add_ps(acc0, acc1))
}

fn dequant_q5_k(src: &[u8], dst: &mut [f32]) {
    let (blocks, rem) = src.as_chunks::<176>();
    debug_assert!(rem.is_empty());
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];
        let out = &mut dst[b * 256..b * 256 + 256];
        let mut is = 0usize;
        let (mut u1, mut u2) = (1u8, 2u8);
        for (g, j) in (0..256).step_by(64).enumerate() {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc0 as f32;
            let n1 = dmin * m0 as f32;
            let d2 = d * sc1 as f32;
            let n2 = dmin * m1 as f32;
            let ql = &qs[g * 32..g * 32 + 32];
            for l in 0..32 {
                let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
                out[j + l] = d1 * ((ql[l] & 0xF) + hi) as f32 - n1;
            }
            for l in 0..32 {
                let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
                out[j + 32 + l] = d2 * ((ql[l] >> 4) + hi) as f32 - n2;
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

fn dequant_q6_k(src: &[u8], dst: &mut [f32]) {
    let (blocks, rem) = src.as_chunks::<210>();
    debug_assert!(rem.is_empty());
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[208], block[209]])).to_f32();
        let ql = &block[0..128];
        let qh = &block[128..192];
        let sc = &block[192..208];
        let out = &mut dst[b * 256..b * 256 + 256];
        // Two halves of 128 values; within a half, the 32-byte groups interleave.
        for n in 0..2 {
            let ql = &ql[n * 64..(n + 1) * 64];
            let qh = &qh[n * 32..(n + 1) * 32];
            let sc = &sc[n * 8..(n + 1) * 8];
            let out = &mut out[n * 128..(n + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) as i32 | ((qh[l] & 3) as i32) << 4) - 32;
                let q2 = ((ql[l + 32] & 0xF) as i32 | (((qh[l] >> 2) & 3) as i32) << 4) - 32;
                let q3 = ((ql[l] >> 4) as i32 | (((qh[l] >> 4) & 3) as i32) << 4) - 32;
                let q4 = ((ql[l + 32] >> 4) as i32 | (((qh[l] >> 6) & 3) as i32) << 4) - 32;
                out[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                out[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                out[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                out[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

/// IQ3_XXS: 256 values per 98-byte block - an f16 scale, 64 bytes of grid
/// indices, then 8 groups of 4 bytes each holding a 4-bit group scale and four
/// 7-bit sign masks.
fn dequant_iq3_xxs(src: &[u8], dst: &mut [f32]) {
    use crate::iq_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS};
    let (blocks, rem) = src.as_chunks::<98>();
    debug_assert!(rem.is_empty());
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let qs = &block[2..66];
        let scales_and_signs = &block[66..98];
        let out = &mut dst[b * 256..b * 256 + 256];
        for ib32 in 0..8usize {
            let aux =
                u32::from_le_bytes(scales_and_signs[4 * ib32..4 * ib32 + 4].try_into().unwrap());
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            for l in 0..4usize {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let grid1 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize].to_le_bytes();
                let grid2 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize].to_le_bytes();
                let base = ib32 * 32 + l * 8;
                for j in 0..4usize {
                    let s1 = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    let s2 = if signs & (1 << (j + 4)) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    out[base + j] = db * grid1[j] as f32 * s1;
                    out[base + 4 + j] = db * grid2[j] as f32 * s2;
                }
            }
        }
    }
}

fn dequant_iq4_nl(src: &[u8], dst: &mut [f32]) {
    use crate::iq_tables::KVALUES_IQ4NL;
    let (blocks, rem) = src.as_chunks::<18>();
    debug_assert!(rem.is_empty());
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let out = &mut dst[b * 32..b * 32 + 32];
        for (j, &q) in block[2..18].iter().enumerate() {
            out[j] = d * KVALUES_IQ4NL[(q & 0xF) as usize] as f32;
            out[j + 16] = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
        }
    }
}

fn dequant_iq4_xs(src: &[u8], dst: &mut [f32]) {
    use crate::iq_tables::KVALUES_IQ4NL;
    let (blocks, rem) = src.as_chunks::<136>();
    debug_assert!(rem.is_empty());
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..8];
        let qs = &block[8..136];
        let out = &mut dst[b * 256..b * 256 + 256];
        for ib in 0..8usize {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                | (((scales_h >> (2 * ib)) & 3) as i32) << 4;
            let dl = d * (ls - 32) as f32;
            let q = &qs[ib * 16..ib * 16 + 16];
            for j in 0..16 {
                out[ib * 32 + j] = dl * KVALUES_IQ4NL[(q[j] & 0xF) as usize] as f32;
                out[ib * 32 + 16 + j] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
            }
        }
    }
}

fn dequant_q4_0(src: &[u8], dst: &mut [f32]) {
    let (blocks, rem) = src.as_chunks::<18>();
    debug_assert!(rem.is_empty());
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let qs = &block[2..18];
        let out = &mut dst[b * 32..b * 32 + 32];
        for (j, &q) in qs.iter().enumerate() {
            out[j] = d * ((q & 0xF) as i32 - 8) as f32;
            out[j + 16] = d * ((q >> 4) as i32 - 8) as f32;
        }
    }
}

fn dequant_q8_0(src: &[u8], dst: &mut [f32]) {
    let (blocks, rem) = src.as_chunks::<34>();
    debug_assert!(rem.is_empty());
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let out = &mut dst[b * 32..b * 32 + 32];
        for (j, &q) in block[2..34].iter().enumerate() {
            out[j] = d * (q as i8) as f32;
        }
    }
}

/// 6-bit scale/min unpacking of a Q4_K super-block, as in ggml.
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn dequant_q4_k(src: &[u8], dst: &mut [f32]) {
    let (blocks, rem) = src.as_chunks::<144>();
    debug_assert!(rem.is_empty());
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
        let scales = &block[4..16];
        let qs = &block[16..144];
        let out = &mut dst[b * 256..b * 256 + 256];
        let mut is = 0usize;
        for (g, j) in (0..256).step_by(64).enumerate() {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc0 as f32;
            let n1 = dmin * m0 as f32;
            let d2 = d * sc1 as f32;
            let n2 = dmin * m1 as f32;
            let q = &qs[g * 32..g * 32 + 32];
            for l in 0..32 {
                out[j + l] = d1 * (q[l] & 0xF) as f32 - n1;
                out[j + 32 + l] = d2 * (q[l] >> 4) as f32 - n2;
            }
            is += 2;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q5_k_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
    let mut total = 0.0;
    let (blocks, _) = row.as_chunks::<176>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];
        let xs = &x[b * 256..(b + 1) * 256];
        let low4 = _mm256_set1_epi32(0xF);
        let c16 = _mm256_set1_epi32(16);
        let zero = _mm256_setzero_si256();
        let mut is = 0usize;
        let (mut u1, mut u2) = (1i32, 2i32);
        for g in 0..4 {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let (sc1, m1) = get_scale_min_k4(is + 1, scales);
            let d1 = _mm256_set1_ps(d * sc0 as f32);
            let n1 = _mm256_set1_ps(dmin * m0 as f32);
            let d2 = _mm256_set1_ps(d * sc1 as f32);
            let n2 = _mm256_set1_ps(dmin * m1 as f32);
            let ql = &qs[g * 32..g * 32 + 32];
            let x0 = &xs[g * 64..g * 64 + 32];
            let x1 = &xs[g * 64 + 32..g * 64 + 64];
            let u1v = _mm256_set1_epi32(u1);
            let u2v = _mm256_set1_epi32(u2);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            for l in (0..32).step_by(8) {
                let q = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql[l..].as_ptr() as *const __m128i));
                let h = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qh[l..].as_ptr() as *const __m128i));
                let hi1 =
                    _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(h, u1v), zero), c16);
                let hi2 =
                    _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(h, u2v), zero), c16);
                let v0 = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_and_si256(q, low4), hi1));
                let v0 = _mm256_sub_ps(_mm256_mul_ps(v0, d1), n1);
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(v0, _mm256_loadu_ps(x0[l..].as_ptr())));
                let v1 = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_srli_epi32(q, 4), hi2));
                let v1 = _mm256_sub_ps(_mm256_mul_ps(v1, d2), n2);
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(v1, _mm256_loadu_ps(x1[l..].as_ptr())));
            }
            total += hsum(a0) + hsum(a1);
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q6_k_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
    let mut total = 0.0;
    let (blocks, _) = row.as_chunks::<210>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[208], block[209]])).to_f32();
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let xs = &x[b * 256..(b + 1) * 256];
        let low4 = _mm256_set1_epi32(0xF);
        let c3 = _mm256_set1_epi32(3);
        let c32 = _mm256_set1_epi32(32);
        let mut acc = 0.0f32;
        for n in 0..2 {
            let ql = &ql_all[n * 64..(n + 1) * 64];
            let qh = &qh_all[n * 32..(n + 1) * 32];
            let sc = &sc_all[n * 8..(n + 1) * 8];
            let xs = &xs[n * 128..(n + 1) * 128];
            // One accumulator per (quarter, 16-value scale group).
            let mut a = [_mm256_setzero_ps(); 8];
            for l in (0..32).step_by(8) {
                let is = l / 16;
                let q = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql[l..].as_ptr() as *const __m128i));
                let q2 =
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql[l + 32..].as_ptr() as *const __m128i));
                let h = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qh[l..].as_ptr() as *const __m128i));
                let q1 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(q, low4),
                        _mm256_slli_epi32(_mm256_and_si256(h, c3), 4),
                    ),
                    c32,
                );
                let qv2 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(q2, low4),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 2), c3), 4),
                    ),
                    c32,
                );
                let q3 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_srli_epi32(q, 4),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 4), c3), 4),
                    ),
                    c32,
                );
                let q4 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_srli_epi32(q2, 4),
                        _mm256_slli_epi32(_mm256_srli_epi32(h, 6), 4),
                    ),
                    c32,
                );
                a[is] = _mm256_add_ps(
                    a[is],
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q1), _mm256_loadu_ps(xs[l..].as_ptr())),
                );
                a[is + 2] = _mm256_add_ps(
                    a[is + 2],
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(qv2),
                        _mm256_loadu_ps(xs[l + 32..].as_ptr()),
                    ),
                );
                a[is + 4] = _mm256_add_ps(
                    a[is + 4],
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(q3),
                        _mm256_loadu_ps(xs[l + 64..].as_ptr()),
                    ),
                );
                a[is + 6] = _mm256_add_ps(
                    a[is + 6],
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(q4),
                        _mm256_loadu_ps(xs[l + 96..].as_ptr()),
                    ),
                );
            }
            for (k, v) in a.iter().enumerate() {
                acc += (sc[k] as i8) as f32 * hsum(*v);
            }
        }
        total += d * acc;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_dequantize_then_dot() {
        for ty in [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q4_0,
            GgmlType::Q8_0,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::IQ3_XXS,
            GgmlType::IQ4_NL,
            GgmlType::IQ4_XS,
        ] {
            let (be, bb) = ty.block();
            let src: Vec<u8> = match ty {
                // Finite bit patterns for the float types; any bytes for the quants.
                GgmlType::F32 => (0..be)
                    .flat_map(|i| ((i as f32 - 2.5) * 0.5).to_le_bytes())
                    .collect(),
                GgmlType::F16 | GgmlType::BF16 => (0..be)
                    .flat_map(|i| ((i as u16 * 977) % 0x7C00).to_le_bytes())
                    .collect(),
                _ => (0..bb).map(|i| ((i * 37 + 11) % 251) as u8).collect(),
            };
            let x: Vec<f32> = (0..be)
                .map(|i| ((i * 13 % 7) as f32 - 3.0) * 0.25)
                .collect();
            let mut dq = vec![0.0; be];
            dequantize(ty, &src, &mut dq).unwrap();
            let expect: f32 = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
            let got = dot(ty, &src, &x);
            assert_eq!(expect.to_bits(), got.to_bits(), "{ty:?}: {expect} != {got}");
        }
    }

    #[test]
    fn dot_row_matches_the_scalar_loop() {
        for ty in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_K] {
            let (be, bb) = ty.block();
            let blocks = 3;
            let mut src: Vec<u8> = (0..bb * blocks)
                .map(|i| ((i * 37 + 11) % 251) as u8)
                .collect();
            // A sane f16 scale (1.0) in every block, so the comparison is not NaN;
            // Q4_K also has a min, which must be finite too.
            for b in 0..blocks {
                src[b * bb] = 0x00;
                src[b * bb + 1] = 0x3C;
                if ty == GgmlType::Q4_K {
                    src[b * bb + 2] = 0x00;
                    src[b * bb + 3] = 0x38;
                }
            }
            let x: Vec<f32> = (0..be * blocks)
                .map(|i| ((i * 13 % 7) as f32 - 3.0) * 0.25)
                .collect();
            let scalar: f32 = (0..blocks)
                .map(|b| dot(ty, &src[b * bb..(b + 1) * bb], &x[b * be..(b + 1) * be]))
                .sum();
            let fast = dot_row(ty, &src, &x);
            assert!(
                (fast - scalar).abs() <= 1e-4 * scalar.abs().max(1.0),
                "{ty:?}: {fast} vs {scalar}"
            );
        }
    }

    /// The portable path must agree bit-for-bit with `dot_row` for every type
    /// the lattice decodes. Since `dot_row_scalar` now *is* the lattice plan,
    /// this is the check that a host without AVX2 rounds exactly like one with
    /// it - same decoder, same reduction order, same bits.
    #[test]
    fn scalar_fallback_matches_lattice_bits() {
        let cols = 512usize;
        for (ty, seed) in [
            (GgmlType::IQ3_XXS, 29u32),
            (GgmlType::Q8_0, 31),
            (GgmlType::IQ4_XS, 37),
            (GgmlType::Q4_K, 41),
            (GgmlType::Q5_K, 43),
            (GgmlType::Q6_K, 47),
        ] {
            assert!(crate::tensor::lattice::supported(ty));
            let (be, bb) = ty.block();
            let blocks = cols / be;
            let mut row: Vec<u8> = (0..bb * blocks)
                .map(|i| ((i.wrapping_mul(37) + seed as usize * 11) % 251) as u8)
                .collect();
            // Finite f16 scales in every block header, so the comparison is
            // about rounding rather than NaN payloads.
            for b in 0..blocks {
                let at = b * bb;
                row[at] = 0x00; // d = 1.0
                row[at + 1] = 0x3C;
                if matches!(ty, GgmlType::Q4_K | GgmlType::Q5_K) {
                    row[at + 2] = 0x00; // dmin = 0.5
                    row[at + 3] = 0x38;
                }
                if ty == GgmlType::Q6_K {
                    row[at + 208] = 0x00; // d sits after the quants
                    row[at + 209] = 0x3C;
                }
            }
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i * 53 + 7) % 31) as f32 * 0.03125 - 0.25)
                .collect();
            let fast = dot_row(ty, &row, &x);
            let scalar = dot_row_scalar(ty, &row, &x);
            assert_eq!(
                fast.to_bits(),
                scalar.to_bits(),
                "{ty:?}: dot_row {fast} vs scalar {scalar}"
            );
        }
    }

    #[test]
    fn iq_avx2_paths_match_the_scalar_dot() {
        // Real-shaped super-blocks (finite f16 scale, random payload) for each
        // IQ type that has an AVX2 kernel: the AVX2 path must agree with the
        // scalar block dot to within 1e-4 relative, worst case printed.
        for ty in [GgmlType::IQ3_XXS, GgmlType::IQ4_XS] {
            let (be, bb) = ty.block();
            let blocks = 4;
            let mut src: Vec<u8> = (0..bb * blocks)
                .map(|i| ((i * 37 + 11) % 251) as u8)
                .collect();
            for b in 0..blocks {
                src[b * bb] = 0x00; // d = 1.0
                src[b * bb + 1] = 0x3C;
            }
            let x: Vec<f32> = (0..be * blocks)
                .map(|i| ((i * 13 % 7) as f32 - 3.0) * 0.25)
                .collect();
            let scalar: f32 = (0..blocks)
                .map(|b| dot(ty, &src[b * bb..(b + 1) * bb], &x[b * be..(b + 1) * be]))
                .sum();
            let fast = dot_row(ty, &src, &x);
            let rel = (fast - scalar).abs() / scalar.abs().max(1.0);
            println!("{ty:?}: max rel diff {rel:.3e} (avx2 {fast} vs scalar {scalar})");
            assert!(
                rel <= 1e-4,
                "{ty:?}: {fast} vs {scalar} (rel diff {rel:.3e})"
            );
        }
    }

    #[test]
    fn q6_k_reads_six_bit_groups_and_scales() {
        // One super-block: d = 1.0, every scale 1, all nibbles zero except the
        // first group of the first half.
        let mut block = vec![0u8; 210];
        block[208..210].copy_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
        for s in &mut block[192..208] {
            *s = 1;
        }
        block[0] = 0x21; // ql[0]: low nibble 1, high nibble 2
        block[32] = 0x43; // ql[32]: low nibble 3, high nibble 4
        block[128] = 0xE4; // qh[0]: q1 += 0, q2 += 1, q3 += 2, q4 += 3 (x16)
        let mut out = vec![0.0f32; 256];
        dequantize(GgmlType::Q6_K, &block, &mut out).unwrap();
        // each 6-bit value is centered on 32
        assert_eq!(out[0], 1.0 - 32.0);
        assert_eq!(out[32], 19.0 - 32.0);
        assert_eq!(out[64], 34.0 - 32.0);
        assert_eq!(out[96], 52.0 - 32.0);
        // untouched values read as zero minus the 32 offset
        assert_eq!(out[1], -32.0);
    }

    #[test]
    fn q4_k_unpacks_scales_mins_and_nibble_order() {
        // One super-block: d = 1.0, dmin = 0.5.
        // scales: sub-block 0 scale = 1, sub-block 1 scale = 2,
        //         sub-block 0 min = 2,   sub-block 1 min = 0.
        let mut block = vec![0u8; 144];
        block[0..2].copy_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        block[4] = 1; // scale 0
        block[5] = 2; // scale 1
        block[8] = 2; // min 0
                      // qs[0..32]: low nibble 3, high nibble 5
        for q in &mut block[16..48] {
            *q = 0x53;
        }
        let mut out = vec![0.0f32; 256];
        dequantize(GgmlType::Q4_K, &block, &mut out).unwrap();
        for v in &out[0..32] {
            assert_eq!(*v, 1.0 * 3.0 - 0.5 * 2.0);
        }
        for v in &out[32..64] {
            assert_eq!(*v, 1.0 * 2.0 * 5.0);
        }
        for v in &out[64..] {
            assert_eq!(*v, -0.0);
        }
    }

    #[test]
    fn q4_0_splits_nibbles_and_subtracts_eight() {
        let mut block = vec![0u8; 18];
        block[0..2].copy_from_slice(&f16::from_f32(2.0).to_bits().to_le_bytes());
        for (i, q) in block[2..].iter_mut().enumerate() {
            *q = ((i as u8) & 0xF) | (((15 - i as u8) & 0xF) << 4);
        }
        let mut out = vec![0.0f32; 32];
        dequantize(GgmlType::Q4_0, &block, &mut out).unwrap();
        for i in 0..16 {
            assert_eq!(out[i], 2.0 * (i as f32 - 8.0));
            assert_eq!(out[i + 16], 2.0 * ((15 - i) as f32 - 8.0));
        }
    }

    #[test]
    fn bf16_is_the_high_half_of_f32() {
        let src = [0x00u8, 0x3F]; // 0x3F00 -> 0.5
        let mut out = [0.0f32; 1];
        dequantize(GgmlType::BF16, &src, &mut out).unwrap();
        assert_eq!(out[0], 0.5);
    }

    #[test]
    fn rejects_short_source() {
        let mut out = vec![0.0f32; 32];
        assert_eq!(
            dequantize(GgmlType::Q8_0, &[0u8; 10], &mut out),
            Err(QuantError::BadLength {
                expected: 34,
                got: 10
            })
        );
    }

    /// The pre-optimization IQ kernels, verbatim, so the shipped kernels can be
    /// held to their exact f32 summation tree (`to_bits` equality), not a
    /// tolerance.
    mod legacy {
        use super::*;

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        pub unsafe fn iq3(row: &[u8], x: &[f32]) -> f32 {
            use crate::iq_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS};
            use std::arch::x86_64::*;
            #[inline]
            unsafe fn hsum(v: __m256) -> f32 {
                let hi = _mm256_extractf128_ps(v, 1);
                let lo = _mm256_castps256_ps128(v);
                let s = _mm_add_ps(lo, hi);
                let s = _mm_hadd_ps(s, s);
                let s = _mm_hadd_ps(s, s);
                _mm_cvtss_f32(s)
            }
            let lane_bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let one = _mm256_set1_ps(1.0);
            let minus_one = _mm256_set1_ps(-1.0);
            let zero = _mm256_setzero_si256();
            let mut total = 0.0;
            let (blocks, _) = row.as_chunks::<98>();
            for (b, block) in blocks.iter().enumerate() {
                let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                let qs = &block[2..66];
                let scales_and_signs = &block[66..98];
                let xs = &x[b * 256..(b + 1) * 256];
                for ib32 in 0..8usize {
                    let aux = u32::from_le_bytes(
                        scales_and_signs[4 * ib32..4 * ib32 + 4].try_into().unwrap(),
                    );
                    let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    let mut acc = _mm256_setzero_ps();
                    for l in 0..4usize {
                        let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] as i32;
                        let g1 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize];
                        let g2 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize];
                        let bytes = (g1 as u64) | ((g2 as u64) << 32);
                        let q = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bytes as i64));
                        let signbits = _mm256_and_si256(_mm256_set1_epi32(signs), lane_bits);
                        let sgn = _mm256_blendv_ps(
                            one,
                            minus_one,
                            _mm256_castsi256_ps(_mm256_cmpgt_epi32(signbits, zero)),
                        );
                        let qf = _mm256_mul_ps(_mm256_cvtepi32_ps(q), sgn);
                        let xv = _mm256_loadu_ps(xs[ib32 * 32 + l * 8..].as_ptr());
                        acc = _mm256_add_ps(acc, _mm256_mul_ps(qf, xv));
                    }
                    total += hsum(acc) * db;
                }
            }
            total
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        pub unsafe fn iq4(row: &[u8], x: &[f32]) -> f32 {
            use crate::iq_tables::KVALUES_IQ4NL;
            use std::arch::x86_64::*;
            #[inline]
            unsafe fn hsum(v: __m256) -> f32 {
                let hi = _mm256_extractf128_ps(v, 1);
                let lo = _mm256_castps256_ps128(v);
                let s = _mm_add_ps(lo, hi);
                let s = _mm_hadd_ps(s, s);
                let s = _mm_hadd_ps(s, s);
                _mm_cvtss_f32(s)
            }
            let mut kv = [0u8; 16];
            for (k, v) in kv.iter_mut().zip(KVALUES_IQ4NL) {
                *k = v as u8;
            }
            let table = _mm_loadu_si128(kv.as_ptr() as *const __m128i);
            let low_mask = _mm_set1_epi8(0x0F);
            let mut total = 0.0;
            let (blocks, _) = row.as_chunks::<136>();
            for (b, block) in blocks.iter().enumerate() {
                let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                let scales_h = u16::from_le_bytes([block[2], block[3]]) as i32;
                let scales_l = u32::from_le_bytes(block[4..8].try_into().unwrap()) as i32;
                let qs = &block[8..136];
                let xs = &x[b * 256..(b + 1) * 256];
                let sl = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(scales_l));
                let lo = _mm_and_si128(sl, _mm_set1_epi32(0x0F));
                let hi = _mm_and_si128(_mm_srli_epi32(sl, 4), _mm_set1_epi32(0x0F));
                let sh = _mm_and_si128(
                    _mm_srlv_epi32(_mm_set1_epi32(scales_h), _mm_setr_epi32(0, 4, 8, 12)),
                    _mm_set1_epi32(0x0F),
                );
                let evens =
                    _mm_or_si128(lo, _mm_slli_epi32(_mm_and_si128(sh, _mm_set1_epi32(3)), 4));
                let odds = _mm_or_si128(
                    hi,
                    _mm_slli_epi32(_mm_and_si128(_mm_srli_epi32(sh, 2), _mm_set1_epi32(3)), 4),
                );
                let ls = _mm256_set_m128i(
                    _mm_unpackhi_epi32(evens, odds),
                    _mm_unpacklo_epi32(evens, odds),
                );
                let dlv = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(ls, _mm256_set1_epi32(32))),
                    _mm256_set1_ps(d),
                );
                let mut dl = [0.0f32; 8];
                _mm256_storeu_ps(dl.as_mut_ptr(), dlv);
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                for ib in 0..8usize {
                    let dlb = _mm256_set1_ps(dl[ib]);
                    let qv = _mm_loadu_si128(qs[ib * 16..].as_ptr() as *const __m128i);
                    let vl = _mm_shuffle_epi8(table, _mm_and_si128(qv, low_mask));
                    let vh =
                        _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(qv, 4), low_mask));
                    let xb = xs[ib * 32..].as_ptr();
                    let a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vl));
                    let b2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vl, 8)));
                    let c = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vh));
                    let e = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vh, 8)));
                    acc0 = _mm256_add_ps(
                        acc0,
                        _mm256_mul_ps(_mm256_mul_ps(a, dlb), _mm256_loadu_ps(xb)),
                    );
                    acc0 = _mm256_add_ps(
                        acc0,
                        _mm256_mul_ps(_mm256_mul_ps(b2, dlb), _mm256_loadu_ps(xb.add(8))),
                    );
                    acc1 = _mm256_add_ps(
                        acc1,
                        _mm256_mul_ps(_mm256_mul_ps(c, dlb), _mm256_loadu_ps(xb.add(16))),
                    );
                    acc1 = _mm256_add_ps(
                        acc1,
                        _mm256_mul_ps(_mm256_mul_ps(e, dlb), _mm256_loadu_ps(xb.add(24))),
                    );
                }
                total += hsum(_mm256_add_ps(acc0, acc1));
            }
            total
        }
    }

    /// Deterministic rows of `blocks` super-blocks. `scale_bits` walks a table
    /// that deliberately includes subnormal and negative f16 scales.
    fn fixture(ty: GgmlType, blocks: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
        let (be, bb) = ty.block();
        let scales = [
            0x0001u16, 0x0200, 0x3C00, 0x8001, 0x13FF, 0xB800, 0x0401, 0x3C00,
        ];
        let mut src: Vec<u8> = (0..bb * blocks)
            .map(|i| ((i as u32 * 37 + 11 + seed / 7) % 251) as u8)
            .collect();
        for b in 0..blocks {
            let s = scales[(b + seed as usize) % scales.len()].to_le_bytes();
            src[b * bb] = s[0];
            src[b * bb + 1] = s[1];
        }
        let x: Vec<f32> = (0..be * blocks)
            .map(|i| ((i as u32 * 13 + 5 + seed) % 7) as f32 * 0.25 - 0.75)
            .collect();
        (src, x)
    }

    /// A [`fixture`] whose scale fields are where this type actually keeps
    /// them, so every scale is a finite f16 and the type's own scale layout is
    /// exercised. `fixture` writes the f16 block scale at byte 0, which is only
    /// right for Q5_K; Q6_K carries it at the tail and needs its 16 signed
    /// subblock scales bounded, and Q5_K needs a sane `dmin` for its min term.
    fn q8_fixture(ty: GgmlType, blocks: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
        let bb = ty.block().1;
        let (mut src, x) = fixture(ty, blocks, seed);
        let scales = [
            0x0001u16, 0x0200, 0x3C00, 0x3800, 0x13FF, 0xB800, 0x0401, 0x3C00,
        ];
        for b in 0..blocks {
            let dpos = match ty {
                GgmlType::Q6_K => 208,
                _ => 0,
            };
            let s = scales[(b + seed as usize) % scales.len()].to_le_bytes();
            src[b * bb + dpos] = s[0];
            src[b * bb + dpos + 1] = s[1];
            match ty {
                GgmlType::Q5_K => {
                    // A min of the same order as the scaled quants, so dropping
                    // the `-dmin*m*Σx` term cannot pass unnoticed.
                    let m = scales[(b + seed as usize + 3) % scales.len()].to_le_bytes();
                    src[b * bb + 2] = m[0];
                    src[b * bb + 3] = m[1];
                }
                GgmlType::Q6_K => {
                    for i in 0..16 {
                        // 0..=120: a positive 6-bit-ish scale, well inside i8.
                        src[b * bb + 192 + i] = (i as u32 * 17 + seed) as u8 % 121;
                    }
                }
                _ => {}
            }
        }
        (src, x)
    }

    /// The per-type fixture for the quantized-activation tests: the types with
    /// a non-zero-first scale field get the layout-aware one.
    fn act_fixture(ty: GgmlType, blocks: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
        match ty {
            GgmlType::Q6_K | GgmlType::Q5_K => q8_fixture(ty, blocks, seed),
            _ => fixture(ty, blocks, seed),
        }
    }

    /// Shipped AVX2 kernels must reproduce the pre-optimization kernels bit
    /// for bit, subnormal scales included.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn iq_avx2_kernels_are_bit_exact_against_legacy() {
        if !avx2_available() {
            return;
        }
        for ty in [GgmlType::IQ3_XXS, GgmlType::IQ4_XS] {
            for (blocks, seed) in [(1usize, 0u32), (4, 3), (8, 5)] {
                let (src, x) = fixture(ty, blocks, seed);
                let new = dot_row(ty, &src, &x);
                let old = unsafe {
                    match ty {
                        GgmlType::IQ3_XXS => legacy::iq3(&src, &x),
                        _ => legacy::iq4(&src, &x),
                    }
                };
                assert_eq!(
                    new.to_bits(),
                    old.to_bits(),
                    "{ty:?} blocks={blocks} seed={seed}: new {new:e} ({:#010x}) != old {old:e} ({:#010x})",
                    new.to_bits(),
                    old.to_bits()
                );
            }
        }
    }

    /// Baseline/optimized microbench: N row dots at the real MoE gate shape
    /// (512 rows x 2048 columns). Run:
    /// `cargo test --release --lib bench_iq_row_dots -- --ignored --nocapture`
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn bench_iq_row_dots() {
        if !avx2_available() {
            return;
        }
        use std::time::Instant;
        const ROWS: usize = 512;
        const COLS: usize = 2048;
        const REPEATS: usize = 25;
        for ty in [GgmlType::IQ3_XXS, GgmlType::IQ4_XS] {
            let (be, bb) = ty.block();
            let nb = COLS / be;
            let (buf, x) = fixture(ty, nb * ROWS, 1);
            let rows: Vec<&[u8]> = (0..ROWS)
                .map(|r| &buf[r * bb * nb..(r + 1) * bb * nb])
                .collect();

            let mut best_new = f64::MAX;
            let mut best_old = f64::MAX;
            let mut sinks = [0f32; 3];
            for rep in 0..REPEATS {
                let t = Instant::now();
                let mut acc = 0f32;
                for r in &rows {
                    acc += dot_row(ty, &r[..bb * nb], &x[..COLS]);
                }
                let dt = t.elapsed().as_secs_f64();
                sinks[0] = acc;
                if dt < best_new {
                    best_new = dt;
                }
                let t = Instant::now();
                let mut acc = 0f32;
                for r in &rows {
                    acc += unsafe {
                        match ty {
                            GgmlType::IQ3_XXS => legacy::iq3(&r[..bb * nb], &x[..COLS]),
                            _ => legacy::iq4(&r[..bb * nb], &x[..COLS]),
                        }
                    };
                }
                let dt = t.elapsed().as_secs_f64();
                sinks[1] = acc;
                if dt < best_old {
                    best_old = dt;
                }
                sinks[2] = rep as f32;
            }
            // Checksums: sample row results bit patterns (deterministic).
            let mut ck = Vec::new();
            for r in [0usize, ROWS / 2, ROWS - 1] {
                let v = dot_row(ty, &rows[r][..bb * nb], &x[..COLS]);
                ck.push(format!("row{r}={:#010x}", v.to_bits()));
            }
            let gmac = |dt: f64| (ROWS * COLS) as f64 / dt / 1e9;
            println!(
                "{ty:?}: new {:.2} GMAC/s (best {:.3} ms) | legacy {:.2} GMAC/s (best {:.3} ms) | speedup {:.2}x | checksums {} | sink {:.6}/{}",
                gmac(best_new),
                best_new * 1e3,
                gmac(best_old),
                best_old * 1e3,
                best_old / best_new,
                ck.join(" "),
                sinks[0],
                sinks[2] as i32
            );
        }
    }

    /// An AVX2 row-dot kernel: `(quantized row, x) -> f32`.
    type Kernel = unsafe fn(&[u8], &[f32]) -> f32;

    /// Round-2 IQ4_XS candidates. Two ideas from the wave-17 plan:
    ///
    /// 1. `wide_table`: per 32-value group, pre-widen the 16-entry codebook
    ///    once (`tbl[i] = KVALUES[i] as f32 * dl`, one f32 mul each) and then
    ///    multiply by `x` only - one mul per value instead of two. The float
    ///    table has to be indexed, and AVX2 has no float byte-shuffle, so the
    ///    widen also costs a `vpermps` pair plus a blend per 8 values.
    /// 2. `four_block`: four adjacent blocks decoded side by side instead of
    ///    two, so four independent add chains (eight accumulators) feed the FP
    ///    pipes. Measured neutral against the shipped two-block version.
    /// 3. `wide_table` is rejected: it is bit-exact but a third slower, since
    ///    indexing a float table costs a `vpermps` pair plus a blend per eight
    ///    values - more than the multiply it removes.
    mod iq4_variants {
        use super::*;

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        pub unsafe fn four_block(row: &[u8], x: &[f32]) -> f32 {
            use crate::iq_tables::KVALUES_IQ4NL;
            use std::arch::x86_64::*;
            #[inline]
            unsafe fn hsum(v: __m256) -> f32 {
                let hi = _mm256_extractf128_ps(v, 1);
                let lo = _mm256_castps256_ps128(v);
                let s = _mm_add_ps(lo, hi);
                let s = _mm_hadd_ps(s, s);
                let s = _mm_hadd_ps(s, s);
                _mm_cvtss_f32(s)
            }
            let mut kv = [0u8; 16];
            for (k, v) in kv.iter_mut().zip(KVALUES_IQ4NL) {
                *k = v as u8;
            }
            let table = _mm_loadu_si128(kv.as_ptr() as *const __m128i);
            let low_mask = _mm_set1_epi8(0x0F);

            // Identical arithmetic to the shipped two-block macro, two more
            // copies of the chain in flight. Measured neutral on Zen 4, so it
            // is kept here as evidence and not shipped.
            macro_rules! block_accs {
                ($block:expr, $xp:expr) => {{
                    let block: &[u8] = $block;
                    let xp: *const f32 = $xp;
                    let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                    let scales_h = u16::from_le_bytes([block[2], block[3]]) as i32;
                    let scales_l = u32::from_le_bytes(block[4..8].try_into().unwrap()) as i32;
                    let qp = block.as_ptr().add(8);
                    let sl = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(scales_l));
                    let lo = _mm_and_si128(sl, _mm_set1_epi32(0x0F));
                    let hi = _mm_and_si128(_mm_srli_epi32(sl, 4), _mm_set1_epi32(0x0F));
                    let sh = _mm_and_si128(
                        _mm_srlv_epi32(_mm_set1_epi32(scales_h), _mm_setr_epi32(0, 4, 8, 12)),
                        _mm_set1_epi32(0x0F),
                    );
                    let evens =
                        _mm_or_si128(lo, _mm_slli_epi32(_mm_and_si128(sh, _mm_set1_epi32(3)), 4));
                    let odds = _mm_or_si128(
                        hi,
                        _mm_slli_epi32(_mm_and_si128(_mm_srli_epi32(sh, 2), _mm_set1_epi32(3)), 4),
                    );
                    let ls = _mm256_set_m128i(
                        _mm_unpackhi_epi32(evens, odds),
                        _mm_unpacklo_epi32(evens, odds),
                    );
                    let dlv = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_sub_epi32(ls, _mm256_set1_epi32(32))),
                        _mm256_set1_ps(d),
                    );
                    let mut dl = [0.0f32; 8];
                    _mm256_storeu_ps(dl.as_mut_ptr(), dlv);
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    for ib in 0..8usize {
                        let dlb = _mm256_set1_ps(dl[ib]);
                        let qv = _mm_loadu_si128(qp.add(ib * 16) as *const __m128i);
                        let vl = _mm_shuffle_epi8(table, _mm_and_si128(qv, low_mask));
                        let vh =
                            _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(qv, 4), low_mask));
                        let xb = xp.add(ib * 32);
                        let a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vl));
                        let b2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vl, 8)));
                        let c = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vh));
                        let e = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vh, 8)));
                        acc0 = _mm256_add_ps(
                            acc0,
                            _mm256_mul_ps(_mm256_mul_ps(a, dlb), _mm256_loadu_ps(xb)),
                        );
                        acc0 = _mm256_add_ps(
                            acc0,
                            _mm256_mul_ps(_mm256_mul_ps(b2, dlb), _mm256_loadu_ps(xb.add(8))),
                        );
                        acc1 = _mm256_add_ps(
                            acc1,
                            _mm256_mul_ps(_mm256_mul_ps(c, dlb), _mm256_loadu_ps(xb.add(16))),
                        );
                        acc1 = _mm256_add_ps(
                            acc1,
                            _mm256_mul_ps(_mm256_mul_ps(e, dlb), _mm256_loadu_ps(xb.add(24))),
                        );
                    }
                    (acc0, acc1)
                }};
            }

            let mut total = 0.0;
            let (blocks, _) = row.as_chunks::<136>();
            let n = blocks.len();
            let xp = x.as_ptr();
            let mut b = 0;
            while b + 3 < n {
                if b + 8 < n {
                    _mm_prefetch(row.as_ptr().add((b + 8) * 136) as *const i8, _MM_HINT_T0);
                }
                let (a0, a1) = block_accs!(&blocks[b], xp.add(b * 256));
                let (c0, c1) = block_accs!(&blocks[b + 1], xp.add(b * 256 + 256));
                let (e0, e1) = block_accs!(&blocks[b + 2], xp.add(b * 256 + 512));
                let (g0, g1) = block_accs!(&blocks[b + 3], xp.add(b * 256 + 768));
                total += hsum(_mm256_add_ps(a0, a1));
                total += hsum(_mm256_add_ps(c0, c1));
                total += hsum(_mm256_add_ps(e0, e1));
                total += hsum(_mm256_add_ps(g0, g1));
                b += 4;
            }
            while b < n {
                let (a0, a1) = block_accs!(&blocks[b], xp.add(b * 256));
                total += hsum(_mm256_add_ps(a0, a1));
                b += 1;
            }
            total
        }

        /// Pre-widened per-group value tables: `tbl[i] = kv[i] * dl` (one f32
        /// mul per codebook entry, rounded exactly as the shipped kernel's
        /// `cvtepi32_ps(q) * dlb`), then one mul per value against `x`.
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        pub unsafe fn wide_table(row: &[u8], x: &[f32]) -> f32 {
            use crate::iq_tables::KVALUES_IQ4NL;
            use std::arch::x86_64::*;
            #[inline]
            unsafe fn hsum(v: __m256) -> f32 {
                let hi = _mm256_extractf128_ps(v, 1);
                let lo = _mm256_castps256_ps128(v);
                let s = _mm_add_ps(lo, hi);
                let s = _mm_hadd_ps(s, s);
                let s = _mm_hadd_ps(s, s);
                _mm_cvtss_f32(s)
            }
            let mut kv_i32 = [0i32; 16];
            for i in 0..16 {
                kv_i32[i] = KVALUES_IQ4NL[i] as i32;
            }
            let low_mask = _mm_set1_epi8(0x0F);
            let seven = _mm256_set1_epi32(7);
            let mut total = 0.0;
            let (blocks, _) = row.as_chunks::<136>();
            for (b, block) in blocks.iter().enumerate() {
                let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                let scales_h = u16::from_le_bytes([block[2], block[3]]) as i32;
                let scales_l = u32::from_le_bytes(block[4..8].try_into().unwrap()) as i32;
                let qp = block.as_ptr().add(8);
                let xs = x[b * 256..].as_ptr();
                let sl = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(scales_l));
                let lo = _mm_and_si128(sl, _mm_set1_epi32(0x0F));
                let hi = _mm_and_si128(_mm_srli_epi32(sl, 4), _mm_set1_epi32(0x0F));
                let sh = _mm_and_si128(
                    _mm_srlv_epi32(_mm_set1_epi32(scales_h), _mm_setr_epi32(0, 4, 8, 12)),
                    _mm_set1_epi32(0x0F),
                );
                let evens =
                    _mm_or_si128(lo, _mm_slli_epi32(_mm_and_si128(sh, _mm_set1_epi32(3)), 4));
                let odds = _mm_or_si128(
                    hi,
                    _mm_slli_epi32(_mm_and_si128(_mm_srli_epi32(sh, 2), _mm_set1_epi32(3)), 4),
                );
                let ls = _mm256_set_m128i(
                    _mm_unpackhi_epi32(evens, odds),
                    _mm_unpacklo_epi32(evens, odds),
                );
                let dlv = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(ls, _mm256_set1_epi32(32))),
                    _mm256_set1_ps(d),
                );
                let mut dl = [0.0f32; 8];
                _mm256_storeu_ps(dl.as_mut_ptr(), dlv);
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                for (ib, &dlb) in dl.iter().enumerate() {
                    // One widen per (group, block): the eight groups each carry
                    // their own 16-entry scaled codebook.
                    let mut tbl_lo = [0.0f32; 8];
                    let mut tbl_hi = [0.0f32; 8];
                    for (i, kv) in kv_i32[..8].iter().enumerate() {
                        tbl_lo[i] = *kv as f32 * dlb;
                        tbl_hi[i] = kv_i32[i + 8] as f32 * dlb;
                    }
                    let tlo = _mm256_loadu_ps(tbl_lo.as_ptr());
                    let thi = _mm256_loadu_ps(tbl_hi.as_ptr());
                    let qv = _mm_loadu_si128(qp.add(ib * 16) as *const __m128i);
                    // Index space is the 4-bit nibble itself (0..15); the value
                    // table is the widened codebook entry for that nibble.
                    let nl = _mm_and_si128(qv, low_mask);
                    let nh = _mm_and_si128(_mm_srli_epi16(qv, 4), low_mask);
                    let xb = xs.add(ib * 32);
                    macro_rules! chunk {
                        ($src:expr, $acc:ident, $off:expr) => {{
                            let idx = _mm256_cvtepu8_epi32($src);
                            let m = _mm256_castsi256_ps(_mm256_cmpgt_epi32(idx, seven));
                            let i3 = _mm256_and_si256(idx, seven);
                            let l = _mm256_permutevar8x32_ps(tlo, i3);
                            let h = _mm256_permutevar8x32_ps(thi, i3);
                            let v = _mm256_blendv_ps(l, h, m);
                            $acc = _mm256_add_ps(
                                $acc,
                                _mm256_mul_ps(v, _mm256_loadu_ps(xb.add($off))),
                            );
                        }};
                    }
                    chunk!(nl, acc0, 0);
                    chunk!(_mm_srli_si128(nl, 8), acc0, 8);
                    chunk!(nh, acc1, 16);
                    chunk!(_mm_srli_si128(nh, 8), acc1, 24);
                }
                total += hsum(_mm256_add_ps(acc0, acc1));
            }
            total
        }
    }

    /// Every round-2 candidate must match the shipped kernel bit for bit on
    /// rows that cover all 16 codebook entries, subnormal scales (0x0001),
    /// negative scales and multiblock rows.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn iq4_round2_candidates_are_bit_exact() {
        if !avx2_available() {
            return;
        }
        for (blocks, seed) in [
            (1usize, 0u32),
            (2, 1),
            (3, 3),
            (4, 5),
            (5, 7),
            (8, 1),
            (13, 11),
        ] {
            let (src, x) = fixture(GgmlType::IQ4_XS, blocks, seed);
            let shipped = dot_row(GgmlType::IQ4_XS, &src, &x);
            // Force every codebook entry and a few hostile scale words into
            // the first block so the table's edge entries are exercised.
            let mut s2 = src.clone();
            for b in 0..blocks {
                let base = b * 136;
                for i in 0..128 {
                    s2[base + 8 + i] = (i as u8 ^ (i as u8 >> 4)) | ((15 - (i as u8 & 15)) << 4);
                }
                s2[base] = [0x01, 0x00][b % 2];
                s2[base + 1] = [0x00, 0x80][b % 2];
                s2[base + 2] = 0xFF;
                s2[base + 3] = 0xFF;
            }
            for (name, f) in [
                ("four_block", iq4_variants::four_block as Kernel),
                ("wide_table", iq4_variants::wide_table as Kernel),
            ] {
                for (tag, buf) in [("fixture", &src), ("edges", &s2)] {
                    let got = unsafe { f(&buf[..], &x) };
                    let want = dot_row(GgmlType::IQ4_XS, &buf[..], &x);
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{name}/{tag} blocks={blocks} seed={seed}: {got:e} ({:#010x}) != shipped {want:e} ({:#010x})",
                        got.to_bits(),
                        want.to_bits()
                    );
                    let _ = shipped;
                }
            }
        }
    }

    /// Interleaved best-of-25 comparison of the shipped IQ4_XS kernel against
    /// both round-2 candidates, same binary, same rows. Run:
    /// `cargo test --release --lib bench_iq4_round2 -- --ignored --nocapture`
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn bench_iq4_round2() {
        if !avx2_available() {
            return;
        }
        use std::time::Instant;
        const ROWS: usize = 512;
        const COLS: usize = 2048;
        const REPEATS: usize = 25;
        let ty = GgmlType::IQ4_XS;
        let (be, bb) = ty.block();
        let nb = COLS / be;
        let (buf, x) = fixture(ty, nb * ROWS, 1);
        let rows: Vec<&[u8]> = (0..ROWS)
            .map(|r| &buf[r * bb * nb..(r + 1) * bb * nb])
            .collect();
        let kernels: [(&str, Kernel); 4] = [
            ("shipped", dot_iq4_xs_avx2),
            ("legacy", legacy::iq4),
            ("four_block", iq4_variants::four_block),
            ("wide_table", iq4_variants::wide_table),
        ];
        let mut best = [f64::MAX; 4];
        let mut sums = [0f32; 4];
        for _rep in 0..REPEATS {
            for (k, (_name, f)) in kernels.iter().enumerate() {
                let t = Instant::now();
                let mut acc = 0f32;
                for r in &rows {
                    acc += unsafe { f(&r[..bb * nb], &x[..COLS]) };
                }
                let dt = t.elapsed().as_secs_f64();
                sums[k] = acc;
                if dt < best[k] {
                    best[k] = dt;
                }
            }
        }
        for (k, (name, _)) in kernels.iter().enumerate() {
            let gmac = (ROWS * COLS) as f64 / best[k] / 1e9;
            println!(
                "IQ4_XS {name:>10}: {:6.2} GMAC/s (best {:.4} ms) checksum {:#010x} vs shipped {:.3}x",
                gmac,
                best[k] * 1e3,
                sums[k].to_bits(),
                best[0] / best[k]
            );
        }
        for r in [0usize, ROWS / 2, ROWS - 1] {
            println!(
                "  row{r} shipped={:#010x} four_block={:#010x} wide_table={:#010x}",
                dot_row(ty, &rows[r][..bb * nb], &x[..COLS]).to_bits(),
                unsafe { iq4_variants::four_block(&rows[r][..bb * nb], &x[..COLS]) }.to_bits(),
                unsafe { iq4_variants::wide_table(&rows[r][..bb * nb], &x[..COLS]) }.to_bits()
            );
        }
    }

    // ------------------------------------------------------------------
    // Quantized activations (Q8_0 x) vs exact f32 activations.
    // ------------------------------------------------------------------

    /// Drift of the int8-activation kernel against the shipped f32-activation
    /// kernel, over a set of rows.
    #[cfg(target_arch = "x86_64")]
    struct Q8Drift {
        /// `|Δ| / (||w||₂ * ||x||₂)` per row: a scale-free error, ~1e-7 for a
        /// pure f32 re-association.
        norm_rel: Vec<f64>,
        /// The same for `dot_row` on the *dequantized* activation. Comparing
        /// this with `norm_rel` separates "the activation was rounded to 8
        /// bits" (real drift, both columns) from "the integer kernel computes
        /// something else" (a bug, the columns disagree).
        deq_rel: Vec<f64>,
        /// `|Δ| / |exact|` per row - the number that matters if you care about
        /// a single logit, but it blows up where the dot nearly cancels.
        dot_rel: Vec<f64>,
        max_abs: f64,
        act_elem_err: f32,
    }

    #[cfg(target_arch = "x86_64")]
    fn q8_act_drift(ty: GgmlType, rows: &[&[u8]], x: &[f32]) -> Q8Drift {
        let (be, bb) = ty.block();
        let nb = x.len() / be;
        let x_norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        let act = Q8Act::quantize(x);
        let xq = act.dequantize();
        let mut out = Q8Drift {
            norm_rel: Vec::with_capacity(rows.len()),
            deq_rel: Vec::with_capacity(rows.len()),
            dot_rel: Vec::with_capacity(rows.len()),
            max_abs: 0.0,
            act_elem_err: act.max_abs_error(x),
        };
        let mut w = vec![0.0f32; x.len()];
        for r in rows {
            assert_eq!(r.len(), nb * bb);
            let old = dot_row(ty, r, x);
            let new = dot_row_q8_act(ty, r, &act).expect("type has an int8 kernel");
            let deq = dot_row(ty, r, &xq);
            dequantize(ty, r, &mut w).expect("well-formed row");
            let w_norm = w.iter().map(|v| v * v).sum::<f32>().sqrt();
            let denom = (w_norm * x_norm).max(1e-30) as f64;
            let abs = (new - old).abs() as f64;
            out.max_abs = out.max_abs.max(abs);
            out.norm_rel.push(abs / denom);
            out.deq_rel.push((deq - old).abs() as f64 / denom);
            out.dot_rel.push(abs / (old.abs() as f64).max(denom * 1e-3));
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    fn stat(v: &[f64]) -> (f64, f64) {
        (
            v.iter().sum::<f64>() / v.len() as f64,
            v.iter().cloned().fold(0.0f64, f64::max),
        )
    }

    /// An activation vector with the outlier structure real activations have:
    /// a sine-modulated bulk plus a handful of large spikes, seeded so runs
    /// are reproducible.
    fn activation(cols: usize, seed: u32) -> Vec<f32> {
        let mut x: Vec<f32> = (0..cols)
            .map(|i| {
                let t = i as f32 * 0.7 + seed as f32;
                (t.sin() * 0.6 + (t * 2.3).cos() * 0.4) * (1.0 + (t * 0.11).sin())
            })
            .collect();
        for k in 0..4 {
            let i = (seed as usize * 977 + k * 331) % cols;
            x[i] = 8.0 - k as f32;
        }
        x
    }

    /// Every element must land within half a quantum of its block absmax, and
    /// the padded tail must not disturb the represented length.
    #[test]
    fn q8_act_quantizes_within_half_a_quantum() {
        for (cols, seed) in [(32usize, 1u32), (2048, 2), (100, 3)] {
            let x = activation(cols, seed);
            let act = Q8Act::quantize(&x);
            assert_eq!(act.len(), cols);
            assert_eq!(act.blocks(), cols.div_ceil(32));
            let dq = act.dequantize();
            for b in 0..act.blocks() {
                let lo = b * 32;
                let hi = (lo + 32).min(cols);
                let absmax = x[lo..hi].iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let bound = absmax / 254.0 * 1.001 + 1e-30;
                for i in lo..hi {
                    let e = (dq[i] - x[i]).abs();
                    assert!(
                        e <= bound,
                        "block {b} elem {i}: |{dq} - {x}| = {e} > {bound} (absmax {absmax})",
                        dq = dq[i],
                        x = x[i]
                    );
                }
            }
            // A zero vector must quantize to zeros, not NaNs.
            let z = Q8Act::quantize(&vec![0.0f32; cols]);
            assert!(z.dequantize().iter().all(|v| *v == 0.0));
            assert!(z.scales().iter().all(|s| s.is_finite()));
        }
    }

    /// The integer kernels must reproduce `dot_row` on the *dequantized*
    /// activation: same weights, same activation values, so the only
    /// differences left are f32 re-association. This isolates the int8 madd
    /// math from the quantization drift and is the tight correctness gate.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_act_int_kernels_match_the_dequantized_activation_dot() {
        if !avx2_available() {
            return;
        }
        for ty in [
            GgmlType::IQ3_XXS,
            GgmlType::IQ4_XS,
            GgmlType::Q8_0,
            GgmlType::Q6_K,
            GgmlType::Q5_K,
        ] {
            for (blocks, seed) in [(1usize, 0u32), (3, 5), (8, 11)] {
                let (src, x) = act_fixture(ty, blocks, seed);
                let mut w = vec![0.0f32; x.len()];
                let act = Q8Act::quantize(&x);
                let xq = act.dequantize();
                let want = dot_row(ty, &src, &xq);
                let got = dot_row_q8_act(ty, &src, &act).expect("supported");
                // Scale by the norm product, not by |dot|: this fixture's rows
                // nearly cancel, so |dot| is tiny and useless as a scale.
                dequantize(ty, &src, &mut w).expect("well-formed row");
                let w_norm = w.iter().map(|v| v * v).sum::<f32>().sqrt();
                let x_norm = xq.iter().map(|v| v * v).sum::<f32>().sqrt();
                let denom = (w_norm * x_norm).max(1e-30);
                let rel = (got - want).abs() / denom;
                assert!(
                    rel <= 1e-6,
                    "{ty:?} blocks={blocks} seed={seed}: int8 {got:e} vs dequantized-f32 {want:e} (rel {rel:e})"
                );
            }
        }
    }

    /// Drift against the shipped exact kernel on the real MoE shape, including
    /// the outlier-heavy activation. The threshold is deliberately loose (the
    /// experiment trades exactness); the printed numbers are the evidence.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_act_dots_drift_within_budget() {
        if !avx2_available() {
            return;
        }
        const ROWS: usize = 64;
        const COLS: usize = 2048;
        for ty in [
            GgmlType::IQ3_XXS,
            GgmlType::IQ4_XS,
            GgmlType::Q8_0,
            GgmlType::Q6_K,
            GgmlType::Q5_K,
        ] {
            let (be, bb) = ty.block();
            let nb = COLS / be;
            let (buf, _) = act_fixture(ty, nb * ROWS, 1);
            let rows: Vec<&[u8]> = (0..ROWS)
                .map(|r| &buf[r * bb * nb..(r + 1) * bb * nb])
                .collect();
            for (name, x) in [
                ("sine+spikes", activation(COLS, 7)),
                ("fixture-ramp", act_fixture(ty, nb, 1).1),
            ] {
                let d = q8_act_drift(ty, &rows, &x);
                let (n_mean, n_max) = stat(&d.norm_rel);
                let (d_mean, d_max) = stat(&d.deq_rel);
                let (r_mean, r_max) = stat(&d.dot_rel);
                println!(
                    "{ty:?} {name}: norm_rel(||w||·||x||) mean {n_mean:.2e} max {n_max:.2e} | same via dequantized x mean {d_mean:.2e} max {d_max:.2e} | |Δ|/|dot| mean {r_mean:.2e} max {r_max:.2e} | max|Δ| {:.2e} | act elem err {:.2e}",
                    d.max_abs, d.act_elem_err
                );
                // The integer kernel and the dequantized-f32 reference must
                // agree: that isolates "8-bit rounding of x" (both agree) from
                // "the madd path computes something else" (they would not).
                assert!(
                    (n_max - d_max).abs() < 1e-5,
                    "{ty:?} {name}: int8 kernel drift {n_max:.3e} != dequantized-activation drift {d_max:.3e}"
                );
                // Loose budget: the spike case is the honest worst case for
                // Q8_0 activations of this shape.
                assert!(n_max < 5e-2, "{ty:?} {name}: norm_rel {n_max:.3e} > 5e-2");
                assert!(d.max_abs.is_finite() && d.act_elem_err.is_finite());
            }
        }
    }

    /// Unsupported types and shape mismatches must decline instead of guessing.
    #[test]
    fn dot_row_q8_act_declines_unsupported_inputs() {
        let act = Q8Act::quantize(&[0.5f32; 32]);
        assert!(dot_row_q8_act(GgmlType::F32, &[0u8; 128], &act).is_none());
        assert!(
            dot_row_q8_act(GgmlType::Q8_0, &[0u8; 34], &Q8Act::quantize(&[0.5f32; 64])).is_none()
        ); // 64 != 34/34*32
        let act_ok = Q8Act::quantize(&[0.5f32; 256]);
        assert!(dot_row_q8_act(GgmlType::IQ3_XXS, &[0u8; 98], &act_ok).is_some());
    }

    /// Direct AVX2 kernel for one type (bypasses runtime dispatch).
    #[cfg(target_arch = "x86_64")]
    unsafe fn avx2_kernel(ty: GgmlType, row: &[u8], act: &Q8Act) -> f32 {
        match ty {
            GgmlType::IQ3_XXS => q8_act_dot_iq3_xxs(row, act),
            GgmlType::IQ4_XS => q8_act_dot_iq4_xs(row, act),
            GgmlType::Q8_0 => q8_act_dot_q8_0(row, act),
            GgmlType::Q6_K => q8_act_dot_q6_k(row, act),
            GgmlType::Q5_K => q8_act_dot_q5_k(row, act),
            _ => unreachable!(),
        }
    }

    /// Direct AVX-512 kernel for one type (bypasses runtime dispatch).
    #[cfg(target_arch = "x86_64")]
    unsafe fn avx512_kernel(ty: GgmlType, row: &[u8], act: &Q8Act) -> f32 {
        match ty {
            GgmlType::IQ3_XXS => q8_act_dot_iq3_xxs_avx512(row, act),
            GgmlType::IQ4_XS => q8_act_dot_iq4_xs_avx512(row, act),
            GgmlType::Q8_0 => q8_act_dot_q8_0_avx512(row, act),
            GgmlType::Q6_K => q8_act_dot_q6_k_avx512(row, act),
            GgmlType::Q5_K => q8_act_dot_q5_k_avx512(row, act),
            _ => unreachable!(),
        }
    }

    /// The f16 scale word this type keeps per block (the byte offset of `d`).
    #[cfg(target_arch = "x86_64")]
    fn scale_word_offset(ty: GgmlType) -> usize {
        match ty {
            GgmlType::Q6_K => 208,
            _ => 0,
        }
    }

    /// Copy a fixture with every byte outside the f16 scale word replaced by a
    /// varying pattern: maximum-magnitude quants, 7-bit sign masks of all ones,
    /// `-128` weights (Q8_0), 6-bit scales at their extremes.
    #[cfg(target_arch = "x86_64")]
    fn edge_quant_copy(src: &[u8], ty: GgmlType) -> Vec<u8> {
        let off = scale_word_offset(ty);
        let bb = ty.block().1;
        let mut out = src.to_vec();
        for block in out.chunks_mut(bb) {
            for (i, b) in block.iter_mut().enumerate() {
                if i != off && i != off + 1 {
                    *b = 0xA5u8.wrapping_add(i as u8).wrapping_mul(37);
                }
            }
        }
        out
    }

    /// Copy a fixture with its f16 block scale replaced by the smallest
    /// subnormal, which is the case where a `d * d_act` product underflows.
    #[cfg(target_arch = "x86_64")]
    fn subnormal_scale_copy(src: &[u8], ty: GgmlType) -> Vec<u8> {
        let off = scale_word_offset(ty);
        let bb = ty.block().1;
        let mut out = src.to_vec();
        for block in out.chunks_mut(bb) {
            block[off] = 1;
            block[off + 1] = 0;
            if ty == GgmlType::Q5_K {
                // `dmin` is the second f16 word and feeds the min term.
                block[2] = 1;
                block[3] = 0;
            }
        }
        out
    }

    /// The AVX-512 int8 kernels must reproduce the AVX2 ones bit for bit -
    /// integer sums are exact, so any difference means the float side drifted
    /// (a reordered add, a different scale product, a wider accumulator).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_act_avx512_is_bit_exact_with_avx2() {
        if !avx2_available() || !avx512_q8_act_hw() {
            eprintln!("skipped: needs AVX2 + AVX-512 f/bw/vl/vnni on this host");
            return;
        }
        const BLOCKS: usize = 5; // odd on purpose: exercises the Q8_0 tail block
        for ty in [
            GgmlType::IQ3_XXS,
            GgmlType::IQ4_XS,
            GgmlType::Q8_0,
            GgmlType::Q6_K,
            GgmlType::Q5_K,
        ] {
            let (be, bb) = ty.block();
            let (base, _) = act_fixture(ty, BLOCKS, 3);
            assert_eq!(base.len(), BLOCKS * bb, "{ty:?} fixture shape");
            let cols = BLOCKS * be;
            let acts = [
                ("sine+spikes", Q8Act::quantize(&activation(cols, 7))),
                ("zeros", Q8Act::quantize(&vec![0.0f32; cols])),
                (
                    "square",
                    Q8Act::quantize(
                        &(0..cols)
                            .map(|i| if i % 2 == 0 { 64.0 } else { -64.0 })
                            .collect::<Vec<f32>>(),
                    ),
                ),
            ];
            let rows = [
                ("fixture", base.clone()),
                ("subnormal-scale", subnormal_scale_copy(&base, ty)),
                ("edge-quants", edge_quant_copy(&base, ty)),
            ];
            for (rname, row) in &rows {
                for (aname, act) in &acts {
                    let a = unsafe { avx2_kernel(ty, row, act) };
                    let b = unsafe { avx512_kernel(ty, row, act) };
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{ty:?} {rname}/{aname}: AVX2 {a:e} != AVX-512 {b:e}"
                    );
                    // And dispatch must pick whichever path `SPILE_AVX512` selects, so
                    // the opt-in cannot silently rot.
                    let want = if avx512_q8_act_available() { b } else { a };
                    let d = dot_row_q8_act(ty, row, act).expect("supported");
                    assert_eq!(
                        d.to_bits(),
                        want.to_bits(),
                        "{ty:?} {rname}/{aname}: dispatch != selected kernel"
                    );
                    assert!(a.is_finite() && b.is_finite(), "{ty:?} {rname}/{aname}");
                }
            }
        }
    }

    /// Old kernel vs Q8_0-activation kernel at the real MoE shape (512x2048),
    /// single-threaded, best of 25, with per-row drift. Run:
    /// `cargo test --release --lib bench_q8_act_dots -- --ignored --nocapture`
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn bench_q8_act_dots() {
        if !avx2_available() {
            return;
        }
        use std::time::Instant;
        const ROWS: usize = 512;
        const COLS: usize = 2048;
        const REPEATS: usize = 25;
        println!(
            "{:>8} {:>10} {:>10} {:>11} {:>9} {:>9} {:>8} {:>8}",
            "type",
            "old GMAC/s",
            "avx2 GMAC/s",
            "avx512 GMAC/s",
            "512 vs 2",
            "speedup",
            "rel mean",
            "rel max"
        );
        for ty in [
            GgmlType::IQ3_XXS,
            GgmlType::IQ4_XS,
            GgmlType::Q8_0,
            GgmlType::Q6_K,
            GgmlType::Q5_K,
        ] {
            let (be, bb) = ty.block();
            let nb = COLS / be;
            let (buf, _) = act_fixture(ty, nb * ROWS, 1);
            let rows: Vec<&[u8]> = (0..ROWS)
                .map(|r| &buf[r * bb * nb..(r + 1) * bb * nb])
                .collect();
            let x = activation(COLS, 7);
            let act = Q8Act::quantize(&x);

            let mut best_old = f64::MAX;
            let mut best_new = f64::MAX;
            let mut sink = 0f32;
            for _rep in 0..REPEATS {
                let t = Instant::now();
                let mut acc = 0f32;
                for r in &rows {
                    acc += dot_row(ty, r, &x);
                }
                best_old = best_old.min(t.elapsed().as_secs_f64());
                sink += acc;
                let t = Instant::now();
                let mut acc = 0f32;
                for r in &rows {
                    acc += dot_row_q8_act(ty, r, &act).expect("supported");
                }
                best_new = best_new.min(t.elapsed().as_secs_f64());
                sink += acc;
            }
            // AVX-512 channel: the raw kernel, so the number is the kernel's
            // own throughput and not a dispatch decision.
            let has512 = avx512_q8_act_available();
            let mut best_512 = f64::MAX;
            if has512 {
                for _rep in 0..REPEATS {
                    let t = Instant::now();
                    let mut acc = 0f32;
                    for r in &rows {
                        acc += unsafe { avx512_kernel(ty, r, &act) };
                    }
                    best_512 = best_512.min(t.elapsed().as_secs_f64());
                    sink += acc;
                }
            }
            // Quantization cost on its own (once per matvec, so amortized over
            // all 512 rows above).
            let mut best_q = f64::MAX;
            for _rep in 0..REPEATS {
                let t = Instant::now();
                let a = Q8Act::quantize(&x);
                best_q = best_q.min(t.elapsed().as_secs_f64());
                sink += a.scales()[0];
            }
            let d = q8_act_drift(ty, &rows, &x);
            let (_n_mean, n_max) = stat(&d.norm_rel);
            let (_r_mean, r_max) = stat(&d.dot_rel);
            let gmac = |dt: f64| (ROWS * COLS) as f64 / dt / 1e9;
            let g512 = if has512 { gmac(best_512) } else { 0.0 };
            println!(
                "{:>8} {:>10.2} {:>10.2} {:>11.2} {:>8.2}x {:>8.2}x {:>8.2e} {:>8.2e}  max|Δ| {:.2e} quant {:.4}ms sink {sink:.3}",
                format!("{ty:?}"),
                gmac(best_old),
                gmac(best_new),
                g512,
                if has512 { best_new / best_512 } else { 0.0 },
                best_old / best_new,
                n_max,
                r_max,
                d.max_abs,
                best_q * 1e3
            );
        }
    }

    /// Decode-shape single-token q8-act microbench.
    ///
    /// Decode calls [`dot_row_q8_act`] once per weight row (no chunking), so
    /// this measures the per-row kernel at the shapes the MoE decode path
    /// actually uses: gate `IQ3_XXS` 2048 cols, up/down `IQ4_XS` 2048/512,
    /// shared `Q8_0` 2048/512. Reported per shape: raw AVX2 kernel, dispatch,
    /// the f32 `dot_row` reference and the AVX-512 single-act kernel, each
    /// single-core and over a 6-thread row pool. A 256-column probe gives the
    /// fixed per-call cost (the intercept) so a slow number can be attributed
    /// to the kernel body or to the call/dispatch layer.
    ///
    /// Run: `SPILE_QUANT_ACT=1 ./spile-bench bench_decode_moe_shapes --ignored --nocapture`
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn bench_decode_moe_shapes() {
        if !avx2_available() {
            println!("no avx2 on this host");
            return;
        }
        use std::time::Instant;
        const REPEATS: usize = 25;
        const THREADS: usize = 6;

        fn best_serial(rows: &[&[u8]], f: &mut dyn FnMut(&[u8]) -> f32) -> (f64, f32) {
            let mut best = f64::MAX;
            let mut sink = 0f32;
            for _ in 0..REPEATS {
                let t = Instant::now();
                let mut acc = 0f32;
                for r in rows {
                    acc += f(r);
                }
                best = best.min(t.elapsed().as_secs_f64());
                sink += acc;
            }
            (best, sink)
        }
        fn best_par(
            pool: &rayon::ThreadPool,
            rows: &[&[u8]],
            f: &(dyn Fn(&[u8]) -> f32 + Sync),
        ) -> (f64, f32) {
            use rayon::prelude::*;
            let mut best = f64::MAX;
            let mut sink = 0f32;
            for _ in 0..REPEATS {
                let t = Instant::now();
                let acc: f32 = pool.install(|| rows.par_iter().map(|r| f(r)).sum());
                best = best.min(t.elapsed().as_secs_f64());
                sink += acc;
            }
            (best, sink)
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(THREADS)
            .build()
            .expect("pool");
        println!(
            "avx512 hw={} selected={} threads={THREADS} repeats={REPEATS}",
            avx512_q8_act_hw(),
            avx512_q8_act_available()
        );
        println!(
            "{:>8} {:>5} {:>5} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9} {:>9}",
            "type",
            "cols",
            "rows",
            "kern1c",
            "disp1c",
            "f32_1c",
            "k512_1c",
            "kern6t",
            "disp6t",
            "k512_6t",
            "ns/row1c",
            "ns/row6t"
        );

        let mut sink = 0f32;
        for (ty, cols) in [
            (GgmlType::IQ3_XXS, 2048usize),
            (GgmlType::IQ4_XS, 2048),
            (GgmlType::IQ4_XS, 512),
            (GgmlType::Q8_0, 2048),
            (GgmlType::Q8_0, 512),
        ] {
            let (be, bb) = ty.block();
            let nb = cols / be;
            let x = activation(cols, 7);
            let act = Q8Act::quantize(&x);
            for rows_n in [512usize, 2048] {
                let (buf, _) = act_fixture(ty, nb * rows_n, 1);
                let rows: Vec<&[u8]> = (0..rows_n)
                    .map(|r| &buf[r * bb * nb..(r + 1) * bb * nb])
                    .collect();
                let macs = (rows_n * cols) as f64;
                let gmac = |dt: f64| macs / dt / 1e9;

                let raw = |r: &[u8]| -> f32 {
                    unsafe {
                        match ty {
                            GgmlType::IQ3_XXS => q8_act_dot_iq3_xxs(r, &act),
                            GgmlType::IQ4_XS => q8_act_dot_iq4_xs(r, &act),
                            GgmlType::Q8_0 => q8_act_dot_q8_0(r, &act),
                            _ => unreachable!(),
                        }
                    }
                };
                let disp = |r: &[u8]| -> f32 { dot_row_q8_act(ty, r, &act).expect("supported") };
                let f32p = |r: &[u8]| -> f32 { dot_row(ty, r, &x) };

                let (k1, s) = best_serial(&rows, &mut |r| raw(r));
                sink += s;
                let (d1, s) = best_serial(&rows, &mut |r| disp(r));
                sink += s;
                let (o1, s) = best_serial(&rows, &mut |r| f32p(r));
                sink += s;
                let (k6, s) = best_par(&pool, &rows, &raw);
                sink += s;
                let (d6, s) = best_par(&pool, &rows, &disp);
                sink += s;

                let (v1, v6);
                if avx512_q8_act_hw() {
                    let k512 = |r: &[u8]| -> f32 { unsafe { avx512_kernel(ty, r, &act) } };
                    let (a1, s) = best_serial(&rows, &mut |r| k512(r));
                    sink += s;
                    let (a6, s) = best_par(&pool, &rows, &k512);
                    sink += s;
                    v1 = gmac(a1);
                    v6 = gmac(a6);
                } else {
                    v1 = 0.0;
                    v6 = 0.0;
                }
                println!(
                    "{:>8} {:>5} {:>5} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>9.1} {:>9.1}",
                    format!("{ty:?}"),
                    cols,
                    rows_n,
                    gmac(k1),
                    gmac(d1),
                    gmac(o1),
                    v1,
                    gmac(k6),
                    gmac(d6),
                    v6,
                    k1 * 1e9 / rows_n as f64,
                    k6 * 1e9 / rows_n as f64
                );
            }
        }

        // Fixed per-call cost: 8 blocks per row, so the body is ~1/8 of the
        // 2048-column shape and the per-row time is mostly dispatch + the
        // reduction tail.
        println!(
            "{:>8} {:>5} {:>5} {:>8} {:>8} {:>8} {:>8} {:>9} {:>9}",
            "type", "cols", "rows", "kern1c", "disp1c", "kern6t", "disp6t", "ns/row1c", "ns/call"
        );
        for ty in [GgmlType::IQ3_XXS, GgmlType::IQ4_XS, GgmlType::Q8_0] {
            let (be, bb) = ty.block();
            let cols = 8 * be;
            let nb = cols / be;
            let x = activation(cols, 7);
            let act = Q8Act::quantize(&x);
            let rows_n = 512usize;
            let (buf, _) = act_fixture(ty, nb * rows_n, 1);
            let rows: Vec<&[u8]> = (0..rows_n)
                .map(|r| &buf[r * bb * nb..(r + 1) * bb * nb])
                .collect();
            let macs = (rows_n * cols) as f64;
            let gmac = |dt: f64| macs / dt / 1e9;
            let raw = |r: &[u8]| -> f32 {
                unsafe {
                    match ty {
                        GgmlType::IQ3_XXS => q8_act_dot_iq3_xxs(r, &act),
                        GgmlType::IQ4_XS => q8_act_dot_iq4_xs(r, &act),
                        GgmlType::Q8_0 => q8_act_dot_q8_0(r, &act),
                        _ => unreachable!(),
                    }
                }
            };
            let disp = |r: &[u8]| -> f32 { dot_row_q8_act(ty, r, &act).expect("supported") };
            let (k1, s) = best_serial(&rows, &mut |r| raw(r));
            sink += s;
            let (d1, s) = best_serial(&rows, &mut |r| disp(r));
            sink += s;
            let (k6, s) = best_par(&pool, &rows, &raw);
            sink += s;
            let (d6, s) = best_par(&pool, &rows, &disp);
            sink += s;
            println!(
                "{:>8} {:>5} {:>5} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>9.1} {:>9.1}",
                format!("{ty:?}"),
                cols,
                rows_n,
                gmac(k1),
                gmac(d1),
                gmac(k6),
                gmac(d6),
                k1 * 1e9 / rows_n as f64,
                d1 * 1e9 / rows_n as f64
            );
        }
        println!("sink {sink:.3}");
    }

    /// Multi-activation row kernels vs the per-token kernels they mirror.
    ///
    /// `dot_row_q8_act_multi`/`dot_row_multi` exist to remove the per-token
    /// re-decode of a weight row, not to change any arithmetic: every `out[t]`
    /// must be the bit pattern the single-token kernel returns. The tile width
    /// is 4, so the token counts here run 1..=9 to cover the tile tail and the
    /// `order` permutation the grouped-MoE path hands in.
    #[test]
    fn multi_act_row_kernels_match_single_token_bits() {
        fn lcg(state: &mut u64) -> u64 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *state >> 11
        }
        fn f32s(state: &mut u64, n: usize) -> Vec<f32> {
            (0..n)
                .map(|_| ((lcg(state) % 2001) as f32 - 1000.0) / 500.0)
                .collect()
        }
        // A row of `blocks` blocks whose scale bytes are a small f16 and whose
        // quant bytes are random: every field (grid index, sign code, aux
        // nibble) stays in range, so the kernels see real-shaped input.
        fn row(state: &mut u64, ty: GgmlType, blocks: usize) -> Vec<u8> {
            let (_, bb) = ty.block();
            let mut out = vec![0u8; blocks * bb];
            for b in out.chunks_exact_mut(bb) {
                b[0] = 0x00;
                b[1] = (0x20 + (lcg(state) % 0x10)) as u8; // f16 ~0.0005..0.004
                for v in b[2..].iter_mut() {
                    *v = (lcg(state) & 0xFF) as u8;
                }
            }
            out
        }

        let mut seed = 0x5eed_1234_5678_9abc_u64;
        let mut checked = 0;
        for ty in [
            GgmlType::Q8_0,
            GgmlType::IQ3_XXS,
            GgmlType::IQ4_XS,
            GgmlType::Q6_K,
            GgmlType::Q5_K,
            GgmlType::Q4_K,
        ] {
            for blocks in [1usize, 3, 7] {
                let cols = blocks * ty.block().0;
                let r = row(&mut seed, ty, blocks);
                let xs: Vec<Vec<f32>> = (0..9).map(|_| f32s(&mut seed, cols)).collect();
                let acts: Vec<Q8Act> = xs.iter().map(|x| Q8Act::quantize(x)).collect();

                if multi_q8_act_supported(ty) {
                    let mut out = vec![0.0f32; acts.len()];
                    assert!(
                        dot_row_q8_act_multi(
                            ty,
                            &r,
                            ActSel {
                                acts: &acts,
                                order: None
                            },
                            &mut out
                        ),
                        "{ty:?} multi q8_act declined"
                    );
                    for t in 0..acts.len() {
                        let want = dot_row_q8_act(ty, &r, &acts[t]).expect("integer kernel");
                        assert_eq!(
                            out[t].to_bits(),
                            want.to_bits(),
                            "{ty:?} blocks={blocks} token={t}: multi q8_act != single"
                        );
                    }
                    // The grouped-MoE permutation must give the same values, in
                    // the permuted order.
                    let order: Vec<usize> = vec![3, 0, 4, 1, 2, 8, 7, 5, 6];
                    let mut perm = vec![0.0f32; order.len()];
                    assert!(dot_row_q8_act_multi(
                        ty,
                        &r,
                        ActSel {
                            acts: &acts,
                            order: Some(&order)
                        },
                        &mut perm
                    ));
                    for (t, &src) in order.iter().enumerate() {
                        assert_eq!(
                            perm[t].to_bits(),
                            dot_row_q8_act(ty, &r, &acts[src]).unwrap().to_bits(),
                            "{ty:?} order[{t}]"
                        );
                    }
                    checked += 1;
                }

                if multi_f32_supported(ty) {
                    let flat: Vec<f32> = xs.concat();
                    let mut out = vec![0.0f32; xs.len()];
                    assert!(
                        dot_row_multi(ty, &r, &flat, cols, &mut out),
                        "{ty:?} multi f32 declined"
                    );
                    for t in 0..xs.len() {
                        let want = dot_row(ty, &r, &xs[t]);
                        assert_eq!(
                            out[t].to_bits(),
                            want.to_bits(),
                            "{ty:?} blocks={blocks} token={t}: multi f32 != single"
                        );
                    }
                    checked += 1;
                }
            }
        }
        if avx2_available() {
            assert!(checked >= 6, "no multi kernel ran ({checked} checks)");
        }
    }

    /// The AVX-512 multi kernels against the single-token kernels they mirror.
    ///
    /// Unlike the test above this calls the AVX-512 bodies directly, so the
    /// comparison runs on this host whatever `SPILE_MULTI_AVX512` /
    /// `SPILE_AVX512` say (those are cached for the process and would make an
    /// env-flipping test order-dependent).
    #[test]
    fn multi_act_avx512_matches_single_token_bits() {
        #[cfg(target_arch = "x86_64")]
        {
            if !multi_avx512_hw() {
                eprintln!("skipping: no AVX512F/BW/VL/VNNI on this host");
                return;
            }
            let mut seed = 0x0bad_c0de_dead_beef_u64;
            let mut lcg = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                seed >> 11
            };
            let mut checked = 0;
            for ty in [GgmlType::Q8_0, GgmlType::IQ3_XXS, GgmlType::IQ4_XS] {
                for blocks in [1usize, 2, 3, 7, 8] {
                    let cols = blocks * ty.block().0;
                    let (_, bb) = ty.block();
                    let mut row = vec![0u8; blocks * bb];
                    for b in row.chunks_exact_mut(bb) {
                        b[0] = 0x00;
                        b[1] = (0x20 + (lcg() % 0x10)) as u8;
                        for v in b[2..].iter_mut() {
                            *v = (lcg() & 0xFF) as u8;
                        }
                    }
                    let xs: Vec<Vec<f32>> = (0..9)
                        .map(|_| {
                            (0..cols)
                                .map(|_| ((lcg() % 2001) as f32 - 1000.0) / 500.0)
                                .collect::<Vec<f32>>()
                        })
                        .collect();
                    let acts: Vec<Q8Act> = xs.iter().map(|x| Q8Act::quantize(x)).collect();

                    // q8 activations
                    let mut out = vec![0.0f32; acts.len()];
                    unsafe {
                        match ty {
                            GgmlType::Q8_0 => multi_q8_act_q8_0_avx512(
                                &row,
                                ActSel {
                                    acts: &acts,
                                    order: None,
                                },
                                &mut out,
                            ),
                            GgmlType::IQ3_XXS => multi_q8_act_iq3_xxs_avx512(
                                &row,
                                ActSel {
                                    acts: &acts,
                                    order: None,
                                },
                                &mut out,
                            ),
                            GgmlType::IQ4_XS => multi_q8_act_iq4_xs_avx512(
                                &row,
                                ActSel {
                                    acts: &acts,
                                    order: None,
                                },
                                &mut out,
                            ),
                            other => unreachable!("{other:?} has no avx512 multi kernel"),
                        }
                    }
                    for t in 0..acts.len() {
                        let want = dot_row_q8_act(ty, &row, &acts[t]).expect("integer kernel");
                        assert_eq!(
                            out[t].to_bits(),
                            want.to_bits(),
                            "{ty:?} blocks={blocks} token={t}: avx512 multi q8_act != single"
                        );
                    }
                    // The grouped-MoE permutation, as in the AVX2 test.
                    let order: Vec<usize> = vec![3, 0, 4, 1, 2, 8, 7, 5, 6];
                    let mut perm = vec![0.0f32; order.len()];
                    unsafe {
                        match ty {
                            GgmlType::Q8_0 => multi_q8_act_q8_0_avx512(
                                &row,
                                ActSel {
                                    acts: &acts,
                                    order: Some(&order),
                                },
                                &mut perm,
                            ),
                            GgmlType::IQ3_XXS => multi_q8_act_iq3_xxs_avx512(
                                &row,
                                ActSel {
                                    acts: &acts,
                                    order: Some(&order),
                                },
                                &mut perm,
                            ),
                            GgmlType::IQ4_XS => multi_q8_act_iq4_xs_avx512(
                                &row,
                                ActSel {
                                    acts: &acts,
                                    order: Some(&order),
                                },
                                &mut perm,
                            ),
                            other => unreachable!("{other:?} has no avx512 multi kernel"),
                        }
                    }
                    for (t, &src) in order.iter().enumerate() {
                        assert_eq!(
                            perm[t].to_bits(),
                            out[src].to_bits(),
                            "{ty:?} blocks={blocks} order[{t}]: avx512 multi permutation"
                        );
                    }
                    checked += 1;

                    // f32 activations: Q8_0 and IQ4_XS have a 512-bit decode
                    // path; IQ3_XXS stays on the AVX2 multi kernel (its
                    // grid-times-sign operand has no wider form).
                    let flat: Vec<f32> = xs.concat();
                    let mut fout = vec![0.0f32; xs.len()];
                    let ran = unsafe {
                        match ty {
                            GgmlType::Q8_0 => {
                                multi_f32_q8_0_avx512(&row, &flat, cols, &mut fout);
                                true
                            }
                            GgmlType::IQ4_XS => {
                                multi_f32_iq4_xs_avx512(&row, &flat, cols, &mut fout);
                                true
                            }
                            _ => false,
                        }
                    };
                    if ran {
                        for t in 0..xs.len() {
                            assert_eq!(
                                fout[t].to_bits(),
                                dot_row(ty, &row, &xs[t]).to_bits(),
                                "{ty:?} blocks={blocks} token={t}: avx512 multi f32 != single"
                            );
                        }
                        checked += 1;
                    }
                }
            }
            assert!(checked >= 10, "avx512 multi coverage too thin ({checked})");
        }
        #[cfg(not(target_arch = "x86_64"))]
        eprintln!("skipping: not x86_64");
    }

    /// Throughput of the multi-activation kernels against the per-token loop
    /// they replace. `cargo test --release --lib -- --ignored multi_act_bench --nocapture`.
    ///
    /// GMAC/s = 2 * cols * rows * tokens / seconds (one MAC per weight value).
    #[test]
    #[ignore]
    fn multi_act_bench() {
        use std::time::Instant;
        let cols = 2048usize;
        // Big enough that each timing is ~10 ms (a 64-row shape measured in
        // ~1 ms and the numbers swung by 5% run to run).
        let rows = 256usize;
        const REPS: usize = 10;
        println!(
            "multi_avx512_enabled={} forced={} (SPILE_MULTI_AVX512={:?})",
            multi_avx512_enabled(),
            multi_avx512_forced(),
            std::env::var("SPILE_MULTI_AVX512").ok()
        );
        let mut seed = 0x1234_5678_u64;
        let mut lcg = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed >> 11
        };
        for ty in [
            GgmlType::Q8_0,
            GgmlType::IQ3_XXS,
            GgmlType::IQ4_XS,
            GgmlType::Q4_K,
        ] {
            let (be, bb) = ty.block();
            let blocks = cols / be;
            let mut data = vec![0u8; blocks * bb * rows];
            for row in data.chunks_exact_mut(blocks * bb) {
                for b in row.chunks_exact_mut(bb) {
                    b[0] = 0;
                    b[1] = (0x20 + (lcg() % 0x10)) as u8;
                    for v in b[2..].iter_mut() {
                        *v = (lcg() & 0xFF) as u8;
                    }
                }
            }
            let row_bytes = blocks * bb;
            let xs: Vec<f32> = (0..64 * cols)
                .map(|_| ((lcg() % 2001) as f32 - 1000.0) / 500.0)
                .collect();
            let acts: Vec<Q8Act> = (0..64)
                .map(|t| Q8Act::quantize(&xs[t * cols..(t + 1) * cols]))
                .collect();
            for tokens in [1usize, 8, 16, 64] {
                let mut out = vec![0.0f32; tokens];
                // Single-token loop, the shape every batched path uses today.
                let t0 = Instant::now();
                for _rep in 0..REPS {
                    for r in 0..rows {
                        let row = &data[r * row_bytes..(r + 1) * row_bytes];
                        for t in 0..tokens {
                            out[t] = dot_row_q8_act(ty, row, &acts[t]).unwrap_or(0.0);
                        }
                    }
                }
                let single = t0.elapsed().as_secs_f64() / REPS as f64;
                // Multi-activation kernel at the same shape.
                let t1 = Instant::now();
                let mut ran = true;
                for _rep in 0..REPS {
                    for r in 0..rows {
                        let row = &data[r * row_bytes..(r + 1) * row_bytes];
                        ran &= dot_row_q8_act_multi(
                            ty,
                            row,
                            ActSel {
                                acts: &acts,
                                order: None,
                            },
                            &mut out,
                        );
                    }
                }
                let multi = t1.elapsed().as_secs_f64() / REPS as f64;
                let macs = 2.0 * (cols * rows * tokens) as f64;
                if ran {
                    println!(
                        "{ty:?} q8act tokens={tokens:>2}: single {:7.2} GMAC/s  multi {:7.2} GMAC/s  x{:.2}",
                        macs / single / 1e9,
                        macs / multi / 1e9,
                        single / multi
                    );
                }
                // f32 activations, same budget.
                let t2 = Instant::now();
                for _rep in 0..REPS {
                    for r in 0..rows {
                        let row = &data[r * row_bytes..(r + 1) * row_bytes];
                        for t in 0..tokens {
                            out[t] = dot_row(ty, row, &xs[t * cols..(t + 1) * cols]);
                        }
                    }
                }
                let single = t2.elapsed().as_secs_f64() / REPS as f64;
                let t3 = Instant::now();
                let mut ran = true;
                for _rep in 0..REPS {
                    for r in 0..rows {
                        let row = &data[r * row_bytes..(r + 1) * row_bytes];
                        ran &= dot_row_multi(ty, row, &xs, cols, &mut out);
                    }
                }
                let multi = t3.elapsed().as_secs_f64() / REPS as f64;
                if ran {
                    println!(
                        "{ty:?} f32   tokens={tokens:>2}: single {:7.2} GMAC/s  multi {:7.2} GMAC/s  x{:.2}",
                        macs / single / 1e9,
                        macs / multi / 1e9,
                        single / multi
                    );
                }
            }
        }
    }
}
