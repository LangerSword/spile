//! Batched (multi-token) matvec and attention helpers, for prefill.

use crate::quant::dequantize;
use crate::tensor::Qt;

/// The largest storage block any supported type has (Q4_K: 256 values), so one
/// stack buffer of this size can stage any dequantized block.
const MAX_BLOCK_ELEMS: usize = 256;

/// Batched matvec: `outs[t][r] = dot(row r, xs[t])` for every token `t`.
///
/// Each weight block is dequantized once into a stack scratch buffer and the
/// dequantized values are then dotted with every token, so the dequantization
/// cost is paid once per block instead of once per (block, token).
///
/// The arithmetic per token is `quant::dot`'s: a block is dequantized to f32,
/// multiplied by the token values, and summed in index order, and the block
/// sums accumulate in row order.
pub fn matvec_multi(qt: &Qt, xs: &[&[f32]], outs: &mut [&mut [f32]]) {
    assert_eq!(xs.len(), outs.len(), "need one output slice per token");
    for (x, out) in xs.iter().zip(outs.iter_mut()) {
        assert_eq!(x.len(), qt.cols(), "token input has the wrong length");
        assert_eq!(out.len(), qt.rows(), "token output has the wrong length");
    }
    for out in outs.iter_mut() {
        out.fill(0.0);
    }
    let ty = qt.ty();
    let (block_elems, block_bytes) = ty.block();
    debug_assert!(
        block_elems <= MAX_BLOCK_ELEMS,
        "scratch buffer too small for {ty:?}"
    );
    let row_bytes = qt.cols() / block_elems * block_bytes;
    let data = qt.data();
    let mut scratch = [0.0f32; MAX_BLOCK_ELEMS];
    for (r, row) in data.chunks_exact(row_bytes).enumerate() {
        for (b, block) in row.chunks_exact(block_bytes).enumerate() {
            let dq = &mut scratch[..block_elems];
            dequantize(ty, block, dq).expect("row data validated at construction");
            for (x, out) in xs.iter().zip(outs.iter_mut()) {
                let mut sum = 0.0;
                for (v, xv) in dq.iter().zip(&x[b * block_elems..(b + 1) * block_elems]) {
                    sum += v * xv;
                }
                out[r] += sum;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{dot, GgmlType};
    use half::f16;

    /// Deterministic tensor bytes for `ty`: varied payload, finite f16 scale
    /// and min fields (a random bit pattern there could be NaN or inf).
    fn tensor(ty: GgmlType, rows: usize, cols: usize) -> Qt {
        let (be, bb) = ty.block();
        let nblocks = rows * cols / be;
        let data: Vec<u8> = match ty {
            GgmlType::F32 => (0..rows * cols)
                .flat_map(|i| (((i * 7 % 19) as f32 - 9.0) * 0.25).to_le_bytes())
                .collect(),
            _ => {
                let mut data: Vec<u8> = (0..nblocks * bb)
                    .map(|i| ((i * 37 + 11) % 251) as u8)
                    .collect();
                for b in 0..nblocks {
                    let d = f16::from_f32(0.25 + (b % 7) as f32 * 0.125);
                    data[b * bb..b * bb + 2].copy_from_slice(&d.to_bits().to_le_bytes());
                    if ty == GgmlType::Q4_K {
                        let dmin = f16::from_f32(0.5 + (b % 3) as f32 * 0.25);
                        data[b * bb + 2..b * bb + 4].copy_from_slice(&dmin.to_bits().to_le_bytes());
                    }
                }
                data
            }
        };
        Qt::from_parts(ty, rows, cols, data).unwrap()
    }

    fn tokens(n: usize, cols: usize) -> Vec<Vec<f32>> {
        (0..n)
            .map(|t| {
                (0..cols)
                    .map(|j| (((t * 3 + j * 5) % 11) as f32 - 5.0) * 0.125)
                    .collect()
            })
            .collect()
    }

    /// Token vectors with large cancelling terms, where the order of the
    /// additions actually changes the f32 result.
    fn hostile_tokens(n: usize, cols: usize) -> Vec<Vec<f32>> {
        (0..n)
            .map(|t| {
                (0..cols)
                    .map(|j| match (j + t) % 4 {
                        0 => 1.0e6,
                        1 => 1.0,
                        2 => -1.0e6,
                        _ => j as f32 * 0.5,
                    })
                    .collect()
            })
            .collect()
    }

    /// Run `matvec_multi` over `tokens`, returning one output row per token.
    fn batch(qt: &Qt, tokens: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let xs: Vec<&[f32]> = tokens.iter().map(Vec::as_slice).collect();
        let mut outs = vec![vec![0.0f32; qt.rows()]; tokens.len()];
        let mut views: Vec<&mut [f32]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        matvec_multi(qt, &xs, &mut views);
        outs
    }

    /// Whether `dot_row` may reassociate the sum for `ty` on this machine.
    ///
    /// On AVX2 hosts the Q4_0/Q8_0/Q4_K rows go through vector kernels that
    /// accumulate 8-wide lanes and (Q8_0) apply the block scale after the
    /// horizontal reduce; F32 always takes the scalar block loop, which is the
    /// batch's index order.
    fn may_reassociate(ty: GgmlType) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2")
                && matches!(ty, GgmlType::Q4_0 | GgmlType::Q8_0 | GgmlType::Q4_K)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = ty;
            false
        }
    }

    /// Entries of a batch against one `matvec` per token: (matvec value,
    /// batched value, magnitude the error bound is relative to), and how many
    /// entries were bit-identical.
    fn compare(qt: &Qt, toks: &[Vec<f32>]) -> (Vec<(f32, f32, f64)>, usize) {
        let got = batch(qt, toks);
        let mut want = vec![0.0f32; qt.rows()];
        let mut row = vec![0.0f32; qt.cols()];
        let mut entries = Vec::new();
        let mut exact = 0;
        for (t, x) in toks.iter().enumerate() {
            qt.matvec(x, &mut want);
            for (r, w) in want.iter().enumerate() {
                let g = got[t][r];
                if w.to_bits() == g.to_bits() {
                    exact += 1;
                }
                qt.row(r, &mut row);
                let scale: f64 = row
                    .iter()
                    .zip(x.iter())
                    .map(|(&a, &b)| (a as f64 * b as f64).abs())
                    .sum();
                entries.push((*w, g, scale));
            }
        }
        (entries, exact)
    }

    /// Compare the batch against one `qt.matvec` per token.
    ///
    /// Where `dot_row` keeps the index order the two are bit-identical.
    /// Where a vector kernel handles the row, every term is the same but the
    /// additions associate differently, so exact equality cannot hold in
    /// general; there the difference is checked against the sum of the two
    /// schemes' error bounds, `n * eps * sum|w*x|` each (Higham) with
    /// `n = cols` terms.
    fn assert_matches_matvec(qt: &Qt, toks: &[Vec<f32>]) {
        let ty = qt.ty();
        let (entries, _) = compare(qt, toks);
        for (i, (w, g, scale)) in entries.iter().enumerate() {
            if !may_reassociate(ty) {
                assert_eq!(w.to_bits(), g.to_bits(), "{ty:?} entry {i}");
            } else {
                let bound = 2.0 * qt.cols() as f64 * f32::EPSILON as f64 * scale;
                let diff = (*w as f64 - *g as f64).abs();
                assert!(
                    diff <= bound,
                    "{ty:?} entry {i}: {w} vs {g}, diff {diff} > bound {bound}"
                );
            }
        }
    }

    /// The per-token arithmetic is the scalar order of `quant::dot`
    /// (dequantize each block, multiply, sum in index order, accumulate the
    /// block sums in order), so it is bit-identical to the scalar block dot
    /// for every type, whatever the vector kernels in `dot_row` would do.
    #[test]
    fn batch_is_bit_exact_against_the_scalar_block_dot() {
        for ty in [GgmlType::F32, GgmlType::Q8_0, GgmlType::Q4_K] {
            let (be, bb) = ty.block();
            let rows = 3;
            let blocks = 2;
            let cols = be * blocks;
            let qt = tensor(ty, rows, cols);
            let toks = tokens(4, cols);
            let got = batch(&qt, &toks);
            let data = qt.data();
            let row_bytes = blocks * bb;
            for (t, x) in toks.iter().enumerate() {
                for r in 0..rows {
                    let row = &data[r * row_bytes..(r + 1) * row_bytes];
                    let want: f32 = (0..blocks)
                        .map(|b| dot(ty, &row[b * bb..(b + 1) * bb], &x[b * be..(b + 1) * be]))
                        .sum();
                    assert_eq!(
                        want.to_bits(),
                        got[t][r].to_bits(),
                        "{ty:?} token {t} row {r}"
                    );
                }
            }
        }
    }

    /// Exact equality with `matvec` is impossible once a vector kernel
    /// reassociates the row sum: with cancelling terms the f32 result depends
    /// on the order of the additions. This pins that down on such input, and
    /// checks the error stays inside the justified bound.
    #[test]
    fn cancelling_input_shows_the_reassociation_and_stays_in_bound() {
        for ty in [GgmlType::F32, GgmlType::Q8_0, GgmlType::Q4_K] {
            let (be, _) = ty.block();
            let qt = tensor(ty, 4, be * 2);
            let toks = hostile_tokens(3, be * 2);
            let (entries, exact) = compare(&qt, &toks);
            if may_reassociate(ty) {
                assert!(
                    exact < entries.len(),
                    "{ty:?}: expected some reassociated entries"
                );
            } else {
                assert_eq!(exact, entries.len(), "{ty:?}: expected bit-exact results");
            }
            assert_matches_matvec(&qt, &toks);
        }
    }

    #[test]
    fn f32_batch_matches_single_matvec_exactly() {
        assert_matches_matvec(&tensor(GgmlType::F32, 4, 6), &tokens(3, 6));
    }

    #[test]
    fn q8_0_batch_matches_single_matvec() {
        assert_matches_matvec(&tensor(GgmlType::Q8_0, 4, 64), &tokens(3, 64));
    }

    #[test]
    fn q4_k_batch_matches_single_matvec() {
        assert_matches_matvec(&tensor(GgmlType::Q4_K, 4, 512), &tokens(3, 512));
    }

    #[test]
    fn four_token_batch_has_the_same_rows_as_four_single_calls() {
        for ty in [GgmlType::F32, GgmlType::Q8_0, GgmlType::Q4_K] {
            let (be, _) = ty.block();
            let cols = be * 3;
            assert_matches_matvec(&tensor(ty, 5, cols), &tokens(4, cols));
        }
    }

    #[test]
    #[should_panic(expected = "need one output slice per token")]
    fn a_token_count_mismatch_panics() {
        let qt = tensor(GgmlType::F32, 2, 4);
        let x = [1.0f32; 4];
        let xs: [&[f32]; 2] = [&x, &x];
        let mut o = [0.0f32; 2];
        let mut outs: [&mut [f32]; 1] = [&mut o];
        matvec_multi(&qt, &xs, &mut outs);
    }

    #[test]
    #[should_panic(expected = "token input has the wrong length")]
    fn a_short_token_input_panics() {
        let qt = tensor(GgmlType::F32, 2, 4);
        let x = [0.0f32; 3];
        let xs: [&[f32]; 1] = [&x];
        let mut o = [0.0f32; 2];
        let mut outs: [&mut [f32]; 1] = [&mut o];
        matvec_multi(&qt, &xs, &mut outs);
    }

    #[test]
    #[should_panic(expected = "token output has the wrong length")]
    fn a_short_token_output_panics() {
        let qt = tensor(GgmlType::F32, 2, 4);
        let x = [1.0f32; 4];
        let xs: [&[f32]; 1] = [&x];
        let mut o = [0.0f32; 1];
        let mut outs: [&mut [f32]; 1] = [&mut o];
        matvec_multi(&qt, &xs, &mut outs);
    }
}
