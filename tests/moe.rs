//! A synthetic tiny MoE GGUF, written byte by byte, run through the engine.

use spile::gguf::{Gguf, GgufFile};
use spile::model::{argmax, KvCache, Model};

// ---------------------------------------------------------------------------
// Deterministic weights
// ---------------------------------------------------------------------------

struct Lcg(u64);

impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = ((self.0 >> 33) as u32) as f32 / (u32::MAX >> 1) as f32; // [0, 2)
        v - 1.0
    }
}

// ---------------------------------------------------------------------------
// GGUF writer
// ---------------------------------------------------------------------------

struct Writer {
    out: Vec<u8>,
    tensors: Vec<(String, Vec<u64>, Vec<u8>)>,
}

impl Writer {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn str(&mut self, s: &str) {
        self.out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        self.out.extend_from_slice(s.as_bytes());
    }

    fn kv_u32(&mut self, key: &str, v: u32) {
        self.str(key);
        self.out.extend_from_slice(&4u32.to_le_bytes());
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    fn kv_f32(&mut self, key: &str, v: f32) {
        self.str(key);
        self.out.extend_from_slice(&6u32.to_le_bytes());
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    fn kv_str(&mut self, key: &str, v: &str) {
        self.str(key);
        self.out.extend_from_slice(&8u32.to_le_bytes());
        self.str(v);
    }

    fn kv_arr_str(&mut self, key: &str, vs: &[String]) {
        self.str(key);
        self.out.extend_from_slice(&9u32.to_le_bytes()); // array
        self.out.extend_from_slice(&8u32.to_le_bytes()); // of str
        self.out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
        for v in vs {
            self.str(v);
        }
    }

    fn kv_arr_f32(&mut self, key: &str, vs: &[f32]) {
        self.str(key);
        self.out.extend_from_slice(&9u32.to_le_bytes());
        self.out.extend_from_slice(&6u32.to_le_bytes());
        self.out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
        for v in vs {
            self.out.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn kv_arr_i32(&mut self, key: &str, vs: &[i32]) {
        self.str(key);
        self.out.extend_from_slice(&9u32.to_le_bytes());
        self.out.extend_from_slice(&5u32.to_le_bytes());
        self.out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
        for v in vs {
            self.out.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn tensor_f32(&mut self, name: &str, dims: &[u64], values: &[f32]) {
        assert_eq!(
            dims.iter().product::<u64>() as usize,
            values.len(),
            "{name}"
        );
        let bytes: Vec<u8> = values.iter().flat_map(|f| f.to_le_bytes()).collect();
        self.tensors.push((name.to_string(), dims.to_vec(), bytes));
    }

    fn finish(self, n_kv: u64) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&n_kv.to_le_bytes());
        out.extend_from_slice(&self.out);
        let mut offset = 0u64;
        for (name, dims, data) in &self.tensors {
            let len = name.len() as u64;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes()); // F32
            out.extend_from_slice(&offset.to_le_bytes());
            offset += data.len() as u64;
        }
        let pad = (32 - out.len() % 32) % 32;
        out.extend(std::iter::repeat_n(0u8, pad));
        for (_, _, data) in &self.tensors {
            out.extend_from_slice(data);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// The fixture model: hidden 16, 2 heads, 2 layers, 4 experts (2 per token).
// ---------------------------------------------------------------------------

const HIDDEN: usize = 16;
const LAYERS: usize = 2;
const FFN: usize = 32;
const EXPERTS: usize = 4;
const FFN_EXPERT: usize = 32; // llama.cpp's llama arch has no expert_feed_forward_length: it uses ffn
const VOCAB: usize = 300;
const CTX: usize = 64;

fn build_fixture() -> Vec<u8> {
    fixture_with_head(true)
}

fn fixture_with_head(explicit: bool) -> Vec<u8> {
    let mut w = Writer::new();
    let mut n_kv = 0;
    let mut kv = |f: &mut dyn FnMut(&mut Writer), w: &mut Writer| {
        f(w);
        n_kv += 1;
    };
    kv(&mut |w| w.kv_str("general.architecture", "llama"), &mut w);
    kv(&mut |w| w.kv_str("general.name", "moe-fixture"), &mut w);
    kv(
        &mut |w| w.kv_u32("llama.block_count", LAYERS as u32),
        &mut w,
    );
    kv(
        &mut |w| w.kv_u32("llama.context_length", CTX as u32),
        &mut w,
    );
    kv(
        &mut |w| w.kv_u32("llama.embedding_length", HIDDEN as u32),
        &mut w,
    );
    kv(
        &mut |w| w.kv_u32("llama.feed_forward_length", FFN as u32),
        &mut w,
    );
    kv(&mut |w| w.kv_u32("llama.attention.head_count", 2), &mut w);
    kv(&mut |w| w.kv_u32("llama.rope.dimension_count", 8), &mut w);
    kv(
        &mut |w| w.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
        &mut w,
    );
    kv(
        &mut |w| w.kv_u32("llama.expert_count", EXPERTS as u32),
        &mut w,
    );
    kv(&mut |w| w.kv_u32("llama.expert_used_count", 2), &mut w);
    kv(
        &mut |w| w.kv_u32("llama.expert_feed_forward_length", FFN_EXPERT as u32),
        &mut w,
    );

    // Vocabulary: 3 specials, "▁", all 256 bytes, then single chars.
    let mut pieces = vec![
        "<unk>".to_string(),
        "<s>".to_string(),
        "</s>".to_string(),
        "▁".to_string(),
    ];
    pieces.extend((0..=255u16).map(|b| format!("<0x{b:02X}>")));
    let alphabet: Vec<char> = "abcdefghijklmnopqrstuvwxyz0123456789 .,!".chars().collect();
    pieces.extend(alphabet.iter().map(|c| c.to_string()));
    assert_eq!(pieces.len(), VOCAB);
    let mut types = vec![2, 3, 3, 1];
    types.extend(std::iter::repeat_n(6, 256));
    types.extend(std::iter::repeat_n(1, alphabet.len()));
    let scores = vec![0.0f32; VOCAB];
    kv(
        &mut |w| w.kv_arr_str("tokenizer.ggml.tokens", &pieces),
        &mut w,
    );
    kv(
        &mut |w| w.kv_arr_f32("tokenizer.ggml.scores", &scores),
        &mut w,
    );
    kv(
        &mut |w| w.kv_arr_i32("tokenizer.ggml.token_type", &types),
        &mut w,
    );
    kv(&mut |w| w.kv_str("tokenizer.ggml.model", "llama"), &mut w);
    kv(&mut |w| w.kv_u32("tokenizer.ggml.bos_token_id", 1), &mut w);
    kv(&mut |w| w.kv_u32("tokenizer.ggml.eos_token_id", 2), &mut w);
    kv(
        &mut |w| w.kv_u32("tokenizer.ggml.unknown_token_id", 0),
        &mut w,
    );

    let mut rng = Lcg(0x5eed);
    let mut mat = |w: &mut Writer, name: &str, dims: &[u64]| {
        let n: u64 = dims.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| rng.next_f32() * 0.3).collect();
        w.tensor_f32(name, dims, &vals);
    };

    // Global tensors: dims are innermost-first.
    mat(&mut w, "token_embd.weight", &[HIDDEN as u64, VOCAB as u64]);
    mat(&mut w, "output_norm.weight", &[HIDDEN as u64]);
    if explicit {
        mat(&mut w, "output.weight", &[HIDDEN as u64, VOCAB as u64]);
    }
    for i in 0..LAYERS {
        let p = |s: &str| format!("blk.{i}.{s}");
        mat(&mut w, &p("attn_norm.weight"), &[HIDDEN as u64]);
        mat(&mut w, &p("attn_q.weight"), &[HIDDEN as u64, HIDDEN as u64]);
        mat(&mut w, &p("attn_k.weight"), &[HIDDEN as u64, HIDDEN as u64]);
        mat(&mut w, &p("attn_v.weight"), &[HIDDEN as u64, HIDDEN as u64]);
        mat(
            &mut w,
            &p("attn_output.weight"),
            &[HIDDEN as u64, HIDDEN as u64],
        );
        mat(&mut w, &p("ffn_norm.weight"), &[HIDDEN as u64]);
        mat(
            &mut w,
            &p("ffn_gate_inp.weight"),
            &[HIDDEN as u64, EXPERTS as u64],
        );
        mat(
            &mut w,
            &p("ffn_gate_exps.weight"),
            &[HIDDEN as u64, FFN_EXPERT as u64, EXPERTS as u64],
        );
        mat(
            &mut w,
            &p("ffn_up_exps.weight"),
            &[HIDDEN as u64, FFN_EXPERT as u64, EXPERTS as u64],
        );
        mat(
            &mut w,
            &p("ffn_down_exps.weight"),
            &[FFN_EXPERT as u64, HIDDEN as u64, EXPERTS as u64],
        );
    }
    w.finish(n_kv)
}

#[test]
fn tied_output_uses_embedding_rows() {
    let bytes = fixture_with_head(false);
    let g = Gguf::parse(&bytes).unwrap();
    let m = Model::load(&g).unwrap();
    let mut cache = KvCache::new(&m.cfg);
    let logits = m.forward(1, 0, &mut cache);
    assert_eq!(logits.len(), VOCAB);
    assert!(logits.iter().all(|v| v.is_finite()));
    assert!(logits.windows(2).any(|v| v[0] != v[1]));
}

/// The fixture file at a stable path, written exactly once per process.
/// A rename (not a rewrite in place) keeps a concurrent mapping valid.
fn fixture_path() -> std::path::PathBuf {
    use std::sync::OnceLock;
    static PATH: OnceLock<std::path::PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/moe-fixture.gguf");
        let tmp = path.with_extension("gguf.tmp");
        std::fs::write(&tmp, build_fixture()).unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        path
    })
    .clone()
}

#[test]
fn runs_a_synthetic_moe_model() {
    // Kept at a stable path so the llama.cpp parity run can use the same file.
    let path = fixture_path();

    let file = GgufFile::open(&path).unwrap();
    let g: Gguf = file.parse().unwrap();
    assert_eq!(
        g.get("llama.expert_count").and_then(|v| v.as_u32()),
        Some(EXPERTS as u32)
    );

    let model = Model::load(&g).unwrap();
    assert_eq!(model.cfg.n_experts, EXPERTS);
    assert_eq!(model.cfg.n_experts_used, 2);
    assert_eq!(model.cfg.ffn_expert, FFN_EXPERT);

    let mut cache = KvCache::new(&model.cfg);
    let logits = model.forward(5, 0, &mut cache);
    assert_eq!(logits.len(), VOCAB);
    assert!(logits.iter().all(|v| v.is_finite()));
    // A different token must produce different logits.
    let mut cache2 = KvCache::new(&model.cfg);
    let logits2 = model.forward(6, 0, &mut cache2);
    assert_ne!(argmax(&logits), usize::MAX);
    assert_ne!(logits, logits2);
}

#[test]
fn a_mapped_model_computes_the_same_logits_as_a_copied_one() {
    let path = fixture_path();
    let file = GgufFile::open(&path).unwrap();
    let g = file.parse().unwrap();

    let copied = Model::load(&g).unwrap();
    let mapped = Model::load_mapped(&g, file.mapping()).unwrap();

    let mut c1 = KvCache::new(&copied.cfg);
    let mut c2 = KvCache::new(&mapped.cfg);
    for (pos, token) in [5u32, 17, 42, 3].into_iter().enumerate() {
        let a = copied.forward(token, pos, &mut c1);
        let b = mapped.forward(token, pos, &mut c2);
        assert_eq!(a, b, "logits differ at position {pos}");
    }
}
