//! AVX-512 kernels for the quantized dot products, behind runtime detection.
//!
//! [`dot_row_avx512`] is the whole API: it returns `Some(dot)` when the CPU has
//! AVX-512F and the type has a kernel, and `None` otherwise, so callers fall
//! back to [`dot_row_scalar`] (or any other path) without a panic in sight.

use half::f16;

use crate::quant::GgmlType;

/// True when the running CPU has AVX-512F. Checked once, then cached.
pub fn avx512_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| std::is_x86_feature_detected!("avx512f"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Dot product of one quantized row with `x`, using AVX-512 kernels.
///
/// Returns `None` when the CPU lacks AVX-512F, when `ty` has no AVX-512 kernel
/// (only Q8_0 and Q4_0 do), or when `row`/`x` are not exactly matching whole
/// blocks. `Some(sum)` otherwise, with the same block arithmetic as
/// [`crate::quant::dot`]: one scale per block, low nibbles then high nibbles
/// for Q4_0.
pub fn dot_row_avx512(ty: GgmlType, row: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        let (be, bb) = ty.block();
        let whole_blocks = row.len().is_multiple_of(bb)
            && x.len().is_multiple_of(be)
            && row.len() / bb == x.len() / be;
        if avx512_available() && whole_blocks {
            match ty {
                GgmlType::Q8_0 => Some(unsafe { dot_q8_0_avx512(row, x) }),
                GgmlType::Q4_0 => Some(unsafe { dot_q4_0_avx512(row, x) }),
                _ => None,
            }
        } else {
            None
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ty, row, x);
        None
    }
}

/// The scalar block loop callers should use when [`dot_row_avx512`] returns
/// `None`. Same per-block arithmetic as the kernels, one block at a time.
pub fn dot_row_scalar(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
    let (be, bb) = ty.block();
    let mut sum = 0.0;
    for b in 0..x.len() / be {
        sum += crate::quant::dot(ty, &row[b * bb..(b + 1) * bb], &x[b * be..(b + 1) * be]);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_q8_0_avx512(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut total = 0.0;
    let (blocks, _) = row.as_chunks::<34>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let xs = &x[b * 32..(b + 1) * 32];
        let mut acc = _mm512_setzero_ps();
        for j in (0..32).step_by(16) {
            let q = _mm_loadu_si128(block[2 + j..].as_ptr() as *const __m128i);
            let qf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q));
            let xv = _mm512_loadu_ps(xs[j..].as_ptr());
            acc = _mm512_add_ps(acc, _mm512_mul_ps(qf, xv));
        }
        total += _mm512_reduce_add_ps(acc) * d;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_q4_0_avx512(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let eight = _mm512_set1_ps(8.0);
    let mut total = 0.0;
    let (blocks, _) = row.as_chunks::<18>();
    for (b, block) in blocks.iter().enumerate() {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let xs = &x[b * 32..(b + 1) * 32];
        let qs = _mm_loadu_si128(block[2..].as_ptr() as *const __m128i);
        let lo = _mm_and_si128(qs, _mm_set1_epi8(0x0F));
        let hi = _mm_and_si128(_mm_srli_epi16(qs, 4), _mm_set1_epi8(0x0F));
        // Low nibbles pair with x[0..16], high nibbles with x[16..32], the same
        // split the AVX2 kernel does in two 8-value halves.
        let lf = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo)), eight);
        let hf = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi)), eight);
        let acc = _mm512_add_ps(
            _mm512_mul_ps(lf, _mm512_loadu_ps(xs.as_ptr())),
            _mm512_mul_ps(hf, _mm512_loadu_ps(xs[16..].as_ptr())),
        );
        total += _mm512_reduce_add_ps(acc) * d;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::dot;

    /// A deterministic row with a distinct finite scale per block, plus an input
    /// vector that cycles so every lane gets a different weight.
    fn sample(ty: GgmlType, blocks: usize) -> (Vec<u8>, Vec<f32>) {
        let (be, bb) = ty.block();
        let mut row: Vec<u8> = (0..bb * blocks)
            .map(|i| ((i * 37 + 11) % 251) as u8)
            .collect();
        for b in 0..blocks {
            let scale = f16::from_f32(0.5 + b as f32);
            row[b * bb..b * bb + 2].copy_from_slice(&scale.to_bits().to_le_bytes());
        }
        let x: Vec<f32> = (0..be * blocks)
            .map(|i| ((i * 13 % 7) as f32 - 3.0) * 0.25)
            .collect();
        (row, x)
    }

    /// 1e-4 relative tolerance, with an absolute floor for values near zero.
    fn assert_close(got: f32, expect: f32, what: &str) {
        let tol = 1e-4 * expect.abs().max(1.0);
        assert!(
            (got - expect).abs() <= tol,
            "{what}: got {got}, expected {expect}"
        );
    }

    fn check_type(ty: GgmlType) {
        let (be, bb) = ty.block();
        let blocks = 4;
        let (row, x) = sample(ty, blocks);
        let scalar_total: f32 = (0..blocks)
            .map(|b| dot(ty, &row[b * bb..(b + 1) * bb], &x[b * be..(b + 1) * be]))
            .sum();
        match dot_row_avx512(ty, &row, &x) {
            Some(got) => {
                for b in 0..blocks {
                    let block = &row[b * bb..(b + 1) * bb];
                    let xb = &x[b * be..(b + 1) * be];
                    let expect = dot(ty, block, xb);
                    let block_got = dot_row_avx512(ty, block, xb)
                        .expect("avx512f was available for the whole-row call");
                    assert_close(block_got, expect, &format!("{ty:?} block {b}"));
                }
                assert_close(got, scalar_total, &format!("{ty:?} whole row"));
            }
            None => {
                // No AVX-512F on this CPU: a caller gets the scalar block loop.
                assert!(
                    !avx512_available(),
                    "{ty:?} was rejected even though avx512f is available"
                );
                let fallback =
                    dot_row_avx512(ty, &row, &x).unwrap_or_else(|| dot_row_scalar(ty, &row, &x));
                assert_eq!(
                    fallback.to_bits(),
                    scalar_total.to_bits(),
                    "{ty:?} scalar fallback"
                );
            }
        }
    }

    #[test]
    fn q8_0_matches_the_scalar_dot_block_by_block() {
        check_type(GgmlType::Q8_0);
    }

    #[test]
    fn q4_0_matches_the_scalar_dot_block_by_block() {
        check_type(GgmlType::Q4_0);
    }

    #[test]
    fn unsupported_types_return_none() {
        let (row, x) = sample(GgmlType::Q8_0, 1);
        assert_eq!(dot_row_avx512(GgmlType::F32, &row[..4], &x[..1]), None);
        assert_eq!(
            dot_row_avx512(GgmlType::Q4_K, &[0u8; 144], &[0.0; 256]),
            None
        );
    }

    #[test]
    fn malformed_shapes_return_none() {
        let (row, x) = sample(GgmlType::Q8_0, 1);
        // A row that is not a whole number of Q8_0 blocks.
        assert_eq!(dot_row_avx512(GgmlType::Q8_0, &row[..33], &x), None);
        // An input vector shorter than one block.
        assert_eq!(dot_row_avx512(GgmlType::Q8_0, &row, &x[..16]), None);
    }
}
