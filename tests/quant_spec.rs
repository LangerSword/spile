//! Spec tests for the quant layer, through `spile::quant`'s public API only.
//!
//! Every block layout and dequantized value here is written from the ggml
//! format definition by hand: the byte patterns are built in the test and the
//! expected floats are spelled out, never obtained by calling the code under
//! test.

use spile::quant::{dequantize, GgmlType, QuantError};

const ALL_TYPES: [GgmlType; 6] = [
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::Q4_0,
    GgmlType::Q8_0,
    GgmlType::Q4_K,
];

// ---------------------------------------------------------------------------
// Type ids
// ---------------------------------------------------------------------------

#[test]
fn type_ids_match_ggml_and_round_trip() {
    // Every supported type with its on-disk id (ggml's own numbering).
    let known = [
        (GgmlType::F32, 0u32),
        (GgmlType::F16, 1),
        (GgmlType::Q4_0, 2),
        (GgmlType::Q8_0, 8),
        (GgmlType::Q4_K, 12),
        (GgmlType::BF16, 30),
    ];
    assert_eq!(known.len(), ALL_TYPES.len());
    for (ty, id) in known {
        assert_eq!(ty.id(), id, "{ty:?}");
        assert_eq!(GgmlType::from_id(id), Some(ty), "id {id}");
    }
    // Ids this engine does not understand: 3 and 7 are Q4_1/Q5_1 in ggml,
    // 31 is unused, and the rest are out of range.
    for id in [3u32, 7, 31, 100, u32::MAX] {
        assert_eq!(GgmlType::from_id(id), None, "id {id} must be unsupported");
    }
}

// ---------------------------------------------------------------------------
// Block layout
// ---------------------------------------------------------------------------

#[test]
fn block_layouts_match_ggml() {
    // (type, elements per block, bytes per block)
    let cases = [
        (GgmlType::F32, 1, 4),
        (GgmlType::F16, 1, 2),
        (GgmlType::BF16, 1, 2),
        (GgmlType::Q4_0, 32, 18),
        (GgmlType::Q8_0, 32, 34),
        (GgmlType::Q4_K, 256, 144),
    ];
    for (ty, elements, bytes) in cases {
        assert_eq!(ty.block(), (elements, bytes), "{ty:?}");
    }
}

#[test]
fn n_bytes_for_counts_whole_blocks_only() {
    for ty in ALL_TYPES {
        let (elements, bytes) = ty.block();
        assert_eq!(ty.n_bytes_for(elements), Some(bytes), "{ty:?}: 1 block");
        assert_eq!(
            ty.n_bytes_for(3 * elements),
            Some(3 * bytes),
            "{ty:?}: 3 blocks"
        );
        if elements > 1 {
            assert_eq!(ty.n_bytes_for(elements - 1), None, "{ty:?}: partial block");
            assert_eq!(
                ty.n_bytes_for(elements + 1),
                None,
                "{ty:?}: one past a block"
            );
        }
    }
    // Independent anchors for the multi-element layouts.
    assert_eq!(GgmlType::Q4_0.n_bytes_for(32), Some(18));
    assert_eq!(GgmlType::Q4_0.n_bytes_for(96), Some(54));
    assert_eq!(GgmlType::Q4_0.n_bytes_for(33), None);
    assert_eq!(GgmlType::Q8_0.n_bytes_for(64), Some(68));
    assert_eq!(GgmlType::Q4_K.n_bytes_for(256), Some(144));
    assert_eq!(GgmlType::Q4_K.n_bytes_for(768), Some(432));
    assert_eq!(GgmlType::Q4_K.n_bytes_for(128), None);
    assert_eq!(GgmlType::F32.n_bytes_for(1), Some(4));
    assert_eq!(GgmlType::F16.n_bytes_for(3), Some(6));
}

// ---------------------------------------------------------------------------
// Dequantization
// ---------------------------------------------------------------------------

#[test]
fn dequantizes_f32() {
    // F32 blocks are one element: 1.5 = 0x3FC00000, -0.25 = 0xBE800000.
    let src = [0x00, 0x00, 0xC0, 0x3F, 0x00, 0x00, 0x80, 0xBE];
    let mut out = [0.0f32; 2];
    dequantize(GgmlType::F32, &src, &mut out).unwrap();
    assert_eq!(out, [1.5, -0.25]);
}

#[test]
fn dequantizes_f16() {
    // One element per block: 1.5 = 0x3E00, -0.5 = 0xB800.
    let src = [0x00, 0x3E, 0x00, 0xB8];
    let mut out = [0.0f32; 2];
    dequantize(GgmlType::F16, &src, &mut out).unwrap();
    assert_eq!(out, [1.5, -0.5]);
}

#[test]
fn dequantizes_bf16() {
    // bf16 is the top 16 bits of the f32: 1.0 = 0x3F80, 0.5 = 0x3F00, -2.0 = 0xC000.
    let src = [0x80, 0x3F, 0x00, 0x3F, 0x00, 0xC0];
    let mut out = [0.0f32; 3];
    dequantize(GgmlType::BF16, &src, &mut out).unwrap();
    assert_eq!(out, [1.0, 0.5, -2.0]);
}

#[test]
fn dequantizes_q4_0() {
    // Q4_0 block: f16 scale (2.0 = 0x4000), then 16 bytes of packed nibbles.
    // Byte j holds low nibble 15 - j (goes to output j) and high nibble j
    // (goes to output 16 + j); each nibble dequantizes as 2 * (nibble - 8).
    let mut block = [0u8; 18];
    block[0..2].copy_from_slice(&0x4000u16.to_le_bytes());
    for (j, byte) in block[2..].iter_mut().enumerate() {
        *byte = (((15 - j) as u8) & 0xF) | ((j as u8) << 4);
    }
    let mut out = [0.0f32; 32];
    dequantize(GgmlType::Q4_0, &block, &mut out).unwrap();
    let expected = [
        14.0, 12.0, 10.0, 8.0, 6.0, 4.0, 2.0, 0.0, -2.0, -4.0, -6.0, -8.0, -10.0, -12.0, -14.0,
        -16.0, -16.0, -14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0,
        12.0, 14.0,
    ];
    assert_eq!(out, expected);
}

#[test]
fn dequantizes_q8_0() {
    // Q8_0 block: f16 scale, then 32 signed bytes.
    // Block 0: scale 0.5 (0x3800), quants 1, -1, 2, -2, ... 16, -16.
    // Block 1: scale -1.0 (0xBC00), every quant 2.
    let quants: [i8; 32] = [
        1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8, 9, -9, 10, -10, 11, -11, 12, -12,
        13, -13, 14, -14, 15, -15, 16, -16,
    ];
    let mut src = [0u8; 68];
    src[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
    for (byte, q) in src[2..34].iter_mut().zip(quants) {
        *byte = q as u8;
    }
    src[34..36].copy_from_slice(&0xBC00u16.to_le_bytes());
    src[36..68].fill(2);
    let mut out = [0.0f32; 64];
    dequantize(GgmlType::Q8_0, &src, &mut out).unwrap();
    let expected = [
        0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 2.5, -2.5, 3.0, -3.0, 3.5, -3.5, 4.0, -4.0,
        4.5, -4.5, 5.0, -5.0, 5.5, -5.5, 6.0, -6.0, 6.5, -6.5, 7.0, -7.0, 7.5, -7.5, 8.0, -8.0,
    ];
    assert_eq!(&out[0..32], &expected[..]);
    assert!(out[32..].iter().all(|v| *v == -2.0));
}

#[test]
fn dequantizes_q4_k() {
    // One Q4_K super-block: d = 1.0 (0x3C00), dmin = 0.25 (0x3400).
    // The 8 sub-blocks get (scale, min):
    //   (1, 2) (3, 4) (5, 6) (7, 8) (25, 42) (11, 12) (13, 14) (15, 14)
    // where 25 = 9 + 16 and 42 = 10 + 32 come from the packed high bits.
    let mut block = [0u8; 144];
    block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    block[2..4].copy_from_slice(&0x3400u16.to_le_bytes());
    let scales: [u8; 12] = [
        0x41, 3, 5, 7, // low 6 bits of scale 0..3; high bits feed sub-blocks 4..7
        0x82, 4, 6, 8, // low 6 bits of min 0..3; high bits feed sub-blocks 4..7
        0xA9, 0xCB, 0xED, 0xEF, // low nibble = scale 4..7, high nibble = min 4..7
    ];
    block[4..16].copy_from_slice(&scales);
    // Each group of 32 qs bytes: low nibble feeds the first sub-block of the
    // group, high nibble the second.
    for (g, q) in block[16..144].chunks_mut(32).enumerate() {
        q.fill([0x53u8, 0x0A, 0xC7, 0x21][g]);
    }
    let mut out = [0.0f32; 256];
    dequantize(GgmlType::Q4_K, &block, &mut out).unwrap();

    // Group 0: scale 1 min 2 (low, nibble 3), scale 3 min 4 (high, nibble 5).
    for v in &out[0..32] {
        assert_eq!(*v, 2.5); // 1 * 3 - 0.25 * 2
    }
    for v in &out[32..64] {
        assert_eq!(*v, 14.0); // 3 * 5 - 0.25 * 4
    }
    // Group 1: scale 5 min 6 (low, nibble 10), scale 7 min 8 (high, nibble 0).
    for v in &out[64..96] {
        assert_eq!(*v, 48.5); // 5 * 10 - 0.25 * 6
    }
    for v in &out[96..128] {
        assert_eq!(*v, -2.0); // 7 * 0 - 0.25 * 8
    }
    // Group 2: scale 25 min 42 (low, nibble 7), scale 11 min 12 (high, nibble 12).
    for v in &out[128..160] {
        assert_eq!(*v, 164.5); // 25 * 7 - 0.25 * 42
    }
    for v in &out[160..192] {
        assert_eq!(*v, 129.0); // 11 * 12 - 0.25 * 12
    }
    // Group 3: scale 13 min 14 (low, nibble 1), scale 15 min 14 (high, nibble 2).
    for v in &out[192..224] {
        assert_eq!(*v, 9.5); // 13 * 1 - 0.25 * 14
    }
    for v in &out[224..256] {
        assert_eq!(*v, 26.5); // 15 * 2 - 0.25 * 14
    }
}

// ---------------------------------------------------------------------------
// Length validation
// ---------------------------------------------------------------------------

#[test]
fn rejects_bad_lengths() {
    // A short source: one Q8_0 block needs 34 bytes.
    let mut out = [0.0f32; 32];
    assert_eq!(
        dequantize(GgmlType::Q8_0, &[0u8; 33], &mut out),
        Err(QuantError::BadLength {
            expected: 34,
            got: 33
        })
    );

    // A destination that is not a whole block: Q4_0 blocks are 32 elements.
    let mut out = [0.0f32; 31];
    assert!(matches!(
        dequantize(GgmlType::Q4_0, &[0u8; 18], &mut out),
        Err(QuantError::BadLength { .. })
    ));

    // A destination that is not a whole Q4_K super-block (256 elements).
    let mut out = [0.0f32; 255];
    assert!(matches!(
        dequantize(GgmlType::Q4_K, &[0u8; 144], &mut out),
        Err(QuantError::BadLength { .. })
    ));

    // Whole blocks on both sides, but the counts do not line up.
    let mut out = [0.0f32; 64];
    assert_eq!(
        dequantize(GgmlType::Q8_0, &[0u8; 34], &mut out),
        Err(QuantError::BadLength {
            expected: 68,
            got: 34
        })
    );

    // Matching lengths still dequantize.
    let mut out = [0.0f32; 64];
    assert!(dequantize(GgmlType::Q8_0, &[0u8; 68], &mut out).is_ok());
}
