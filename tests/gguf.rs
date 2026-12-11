//! Parses a hand-written GGUF v3 fixture and checks every field the engine relies on.

use spile::gguf::{Gguf, GgufError, Value};

// ---------------------------------------------------------------------------
// An independent GGUF writer, so the test is a spec check and not a mirror of
// the reader's own code.
// ---------------------------------------------------------------------------

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF"

#[derive(Clone)]
enum Val {
    U32(u32),
    U64(u64),
    F32(f32),
    Bool(bool),
    Str(&'static str),
    ArrStr(Vec<&'static str>),
    ArrF32(Vec<f32>),
    ArrI32(Vec<i32>),
}

impl Val {
    fn type_id(&self) -> u32 {
        match self {
            Val::U32(_) => 4,
            Val::U64(_) => 10,
            Val::F32(_) => 6,
            Val::Bool(_) => 7,
            Val::Str(_) => 8,
            Val::ArrStr(_) | Val::ArrF32(_) | Val::ArrI32(_) => 9,
        }
    }

    fn elem_type(&self) -> u32 {
        match self {
            Val::ArrStr(_) => 8,
            Val::ArrF32(_) => 6,
            Val::ArrI32(_) => 5,
            _ => 0,
        }
    }

    fn len(&self) -> u64 {
        match self {
            Val::ArrStr(v) => v.len() as u64,
            Val::ArrF32(v) => v.len() as u64,
            Val::ArrI32(v) => v.len() as u64,
            _ => 0,
        }
    }

    fn write(&self, out: &mut Vec<u8>) {
        match self {
            Val::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Val::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Val::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Val::Bool(v) => out.push(*v as u8),
            Val::Str(s) => write_str(out, s),
            Val::ArrStr(v) => {
                for s in v {
                    write_str(out, s);
                }
            }
            Val::ArrF32(v) => {
                for f in v {
                    out.extend_from_slice(&f.to_le_bytes());
                }
            }
            Val::ArrI32(v) => {
                for i in v {
                    out.extend_from_slice(&i.to_le_bytes());
                }
            }
        }
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn f16_bits(f: f32) -> u16 {
    half::f16::from_f32(f).to_bits()
}

struct TensorSpec {
    name: &'static str,
    dims: Vec<u64>, // as stored: dims[0] is the innermost
    ty: u32,
    offset: u64,
    data: Vec<u8>,
}

fn build(alignment: Option<u32>) -> Vec<u8> {
    let mut kvs: Vec<(&'static str, Val)> = vec![
        ("general.architecture", Val::Str("llama")),
        ("general.name", Val::Str("fixture")),
        ("llama.block_count", Val::U32(2)),
        ("llama.context_length", Val::U64(4096)),
        ("llama.rope.freq_base", Val::F32(10_000.0)),
        ("general.quantized", Val::Bool(true)),
        ("tokenizer.ggml.tokens", Val::ArrStr(vec!["a", "b", "c"])),
        ("tokenizer.ggml.scores", Val::ArrF32(vec![0.0, -1.5, 2.0])),
        ("fixture.i32.array", Val::ArrI32(vec![1, -2, 3])),
    ];
    if let Some(a) = alignment {
        kvs.push(("general.alignment", Val::U32(a)));
    }

    // tensor a: f32 [4]
    let mut a_data = Vec::new();
    for v in [1.0f32, 2.0, 3.0, 4.0] {
        a_data.extend_from_slice(&v.to_le_bytes());
    }
    // tensor b: q8_0 [32, 2] = two blocks of 32 values; d = 0.5, values -16..15
    let mut b_data = Vec::new();
    for d in [0.5f32, 2.0] {
        b_data.extend_from_slice(&f16_bits(d).to_le_bytes());
        for i in 0..32i32 {
            b_data.push((i - 16) as i8 as u8);
        }
    }

    let tensors = vec![
        TensorSpec {
            name: "a",
            dims: vec![4],
            ty: 0,
            offset: 0,
            data: a_data,
        },
        // deliberately not offset-aligned: proves the offset field is honored
        TensorSpec {
            name: "b",
            dims: vec![32, 2],
            ty: 8,
            offset: 16,
            data: b_data,
        },
    ];

    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in &kvs {
        write_str(&mut out, k);
        out.extend_from_slice(&v.type_id().to_le_bytes());
        if v.type_id() == 9 {
            out.extend_from_slice(&v.elem_type().to_le_bytes());
            out.extend_from_slice(&v.len().to_le_bytes());
        }
        v.write(&mut out);
    }

    let data_start = {
        let align = alignment.unwrap_or(32) as usize;
        let mut pos = out.len();
        // tensor infos come first; reserve their size by writing them into out now
        for t in &tensors {
            write_str(&mut out, t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ty.to_le_bytes());
            out.extend_from_slice(&t.offset.to_le_bytes());
        }
        let _ = pos;
        pos = out.len();
        let pad = (align - pos % align) % align;
        out.extend(std::iter::repeat_n(0u8, pad));
        out.len()
    };

    let mut data = vec![0u8; data_start];
    data.copy_from_slice(&out);
    for t in &tensors {
        let start = data_start + t.offset as usize;
        if data.len() < start + t.data.len() {
            data.resize(start + t.data.len(), 0);
        }
        data[start..start + t.data.len()].copy_from_slice(&t.data);
    }
    data
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn parses_header_counts_and_version() {
    let buf = build(None);
    let g = Gguf::parse(&buf).unwrap();
    assert_eq!(g.version, 3);
    assert_eq!(g.tensor_count(), 2);
    assert_eq!(g.metadata_count(), 9);
}

#[test]
fn parses_every_metadata_value_type() {
    let buf = build(None);
    let g = Gguf::parse(&buf).unwrap();
    assert_eq!(
        g.get("general.architecture"),
        Some(&Value::Str("llama".into()))
    );
    assert_eq!(g.get("llama.block_count"), Some(&Value::U32(2)));
    assert_eq!(g.get("llama.context_length"), Some(&Value::U64(4096)));
    assert_eq!(g.get("llama.rope.freq_base"), Some(&Value::F32(10_000.0)));
    assert_eq!(g.get("general.quantized"), Some(&Value::Bool(true)));
    assert_eq!(
        g.get("tokenizer.ggml.tokens"),
        Some(&Value::Array(vec![
            Value::Str("a".into()),
            Value::Str("b".into()),
            Value::Str("c".into())
        ]))
    );
    assert_eq!(
        g.get("tokenizer.ggml.scores"),
        Some(&Value::Array(vec![
            Value::F32(0.0),
            Value::F32(-1.5),
            Value::F32(2.0)
        ]))
    );
    assert_eq!(
        g.get("fixture.i32.array"),
        Some(&Value::Array(vec![
            Value::I32(1),
            Value::I32(-2),
            Value::I32(3)
        ]))
    );
    assert_eq!(g.get("does.not.exist"), None);
}

#[test]
fn parses_tensor_infos() {
    let buf = build(None);
    let g = Gguf::parse(&buf).unwrap();
    let b = g.tensor("b").unwrap();
    assert_eq!(b.name, "b");
    assert_eq!(b.dims, vec![32, 2]);
    assert_eq!(b.ty, spile::quant::GgmlType::Q8_0);
    assert_eq!(b.offset, 16);
    assert_eq!(b.n_elements(), 64);
    assert_eq!(b.n_bytes(), Some(2 * 34));
}

#[test]
fn resolves_tensor_data_and_dequantizes() {
    let buf = build(None);
    let g = Gguf::parse(&buf).unwrap();

    let a = g.tensor_data("a").unwrap();
    assert_eq!(a.len(), 16);
    let mut fa = [0.0f32; 4];
    spile::quant::dequantize(spile::quant::GgmlType::F32, a, &mut fa).unwrap();
    assert_eq!(fa, [1.0, 2.0, 3.0, 4.0]);

    let b = g.tensor_data("b").unwrap();
    assert_eq!(b.len(), 68);
    let mut fb = [0.0f32; 64];
    spile::quant::dequantize(spile::quant::GgmlType::Q8_0, b, &mut fb).unwrap();
    for i in 0..32 {
        assert_eq!(fb[i], 0.5 * (i as f32 - 16.0), "block 0 value {i}");
        assert_eq!(fb[32 + i], 2.0 * (i as f32 - 16.0), "block 1 value {i}");
    }
}

#[test]
fn honors_a_custom_alignment() {
    let buf = build(Some(64));
    let g = Gguf::parse(&buf).unwrap();
    assert_eq!(g.alignment(), 64);
    let a = g.tensor_data("a").unwrap();
    let mut fa = [0.0f32; 4];
    spile::quant::dequantize(spile::quant::GgmlType::F32, a, &mut fa).unwrap();
    assert_eq!(fa, [1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn rejects_a_bad_magic() {
    let mut buf = build(None);
    buf[0] = b'X';
    assert!(matches!(Gguf::parse(&buf), Err(GgufError::BadMagic)));
}

#[test]
fn rejects_a_truncated_file() {
    let buf = build(None);
    let short = &buf[..buf.len() - 40];
    assert!(matches!(Gguf::parse(short), Err(GgufError::Truncated)));
}

#[test]
fn inspect_cli_prints_the_header() {
    let buf = build(None);
    let path = std::env::temp_dir().join(format!("spile-fixture-{}.gguf", std::process::id()));
    std::fs::write(&path, &buf).unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_spile"))
        .arg("inspect")
        .arg(&path)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("version  3"), "{text}");
    assert!(text.contains("arch     llama"), "{text}");
    assert!(text.contains("tensors  2"), "{text}");
}
