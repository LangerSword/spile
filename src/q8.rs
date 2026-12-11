//! Optional Q8_0 activation packing. One pack per input, shared by all rows.
use half::f16;
use rayon::prelude::*;
struct Block {
    q: [i8; 32],
    scale: f32,
}
fn pack(x: &[f32]) -> Option<Vec<Block>> {
    let (blocks, rem) = x.as_chunks::<32>();
    if !rem.is_empty() || !x.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(
        blocks
            .iter()
            .map(|a| {
                let max = a.iter().fold(0f32, |m, v| m.max(v.abs()));
                let scale = max / 127.;
                let q = if scale == 0. {
                    [0; 32]
                } else {
                    a.map(|v| (v / scale).round().clamp(-127., 127.) as i8)
                };
                Block { q, scale }
            })
            .collect(),
    )
}
fn scalar(w: &[u8], a: &[i8; 32]) -> i32 {
    w.iter()
        .zip(a)
        .map(|(&b, &v)| b as i8 as i32 * v as i32)
        .sum()
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx(w: &[u8], a: &[i8; 32]) -> i32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(w.len(), 32);
    let b = _mm256_loadu_si256(w.as_ptr().cast());
    let x = _mm256_loadu_si256(a.as_ptr().cast());
    // -128 is valid in the weights, never in the activation. Absolute weights
    // are unsigned and each adjacent pair fits i16, including both extremes.
    let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(b), _mm256_sign_epi8(x, b));
    let sums = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    let lanes: [i32; 8] = std::mem::transmute(sums);
    lanes.iter().sum()
}
fn row(w: &[u8], a: &[Block], simd: bool) -> f32 {
    w.as_chunks::<34>()
        .0
        .iter()
        .zip(a)
        .map(|(b, x)| {
            let scale = f16::from_le_bytes([b[0], b[1]]).to_f32();
            let dot = {
                #[cfg(target_arch = "x86_64")]
                if simd {
                    unsafe { avx(&b[2..], &x.q) }
                } else {
                    scalar(&b[2..], &x.q)
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = simd;
                    scalar(&b[2..], &x.q)
                }
            };
            scale * x.scale * dot as f32
        })
        .sum()
}
pub(crate) fn matvec(bytes: &[u8], x: &[f32], out: &mut [f32]) -> bool {
    let Some(a) = pack(x) else { return false };
    let stride = a.len() * 34;
    if stride == 0 || bytes.len() != stride * out.len() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    let simd = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let simd = false;
    out.par_iter_mut()
        .zip(bytes.par_chunks_exact(stride))
        .with_min_len(32)
        .for_each(|(v, b)| *v = row(b, &a, simd));
    true
}
#[test]
fn extremes_and_zero() {
    let mut w = vec![0; 68];
    for b in w.as_chunks_mut::<34>().0 {
        b[..2].copy_from_slice(&f16::ONE.to_le_bytes());
        b[2..].fill(128);
    }
    for value in [-127., 0., 127.] {
        let mut x = [value; 64];
        x[32..].fill(0.);
        let mut out = [0.];
        assert!(matvec(&w, &x, &mut out));
        assert_eq!(out[0], -128. * 32. * value);
        assert_eq!(out[0], row(&w, &pack(&x).unwrap(), false));
    }
    assert!(pack(&[f32::NAN; 32]).is_none());
}
