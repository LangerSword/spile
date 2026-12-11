//! Reads the Qwen4 config out of a hand-written `qwen4exp` GGUF fixture.

use spile::gguf::Gguf;
use spile::qwen4::{LayerKind, Qwen4Config};

// ---------------------------------------------------------------------------
// A metadata-only GGUF writer (no tensors), independent of the reader.
// ---------------------------------------------------------------------------

struct W {
    out: Vec<u8>,
    n_kv: u64,
}

impl W {
    fn new() -> Self {
        let mut out = Vec::new();
        out.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // GGUF
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // tensors
        out.extend_from_slice(&0u64.to_le_bytes()); // kv count, patched at the end
        Self { out, n_kv: 0 }
    }

    fn key(&mut self, k: &str) {
        self.out.extend_from_slice(&(k.len() as u64).to_le_bytes());
        self.out.extend_from_slice(k.as_bytes());
        self.n_kv += 1;
    }

    fn u32(&mut self, k: &str, v: u32) {
        self.key(k);
        self.out.extend_from_slice(&4u32.to_le_bytes());
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    fn f32(&mut self, k: &str, v: f32) {
        self.key(k);
        self.out.extend_from_slice(&6u32.to_le_bytes());
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    fn str(&mut self, k: &str, v: &str) {
        self.key(k);
        self.out.extend_from_slice(&8u32.to_le_bytes());
        self.out.extend_from_slice(&(v.len() as u64).to_le_bytes());
        self.out.extend_from_slice(v.as_bytes());
    }

    fn arr_u32(&mut self, k: &str, vs: &[u32]) {
        self.key(k);
        self.out.extend_from_slice(&9u32.to_le_bytes());
        self.out.extend_from_slice(&4u32.to_le_bytes());
        self.out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
        for v in vs {
            self.out.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn arr_u64(&mut self, k: &str, vs: &[u64]) {
        self.key(k);
        self.out.extend_from_slice(&9u32.to_le_bytes());
        self.out.extend_from_slice(&10u32.to_le_bytes());
        self.out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
        for v in vs {
            self.out.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn arr_bool(&mut self, k: &str, vs: &[bool]) {
        self.key(k);
        self.out.extend_from_slice(&9u32.to_le_bytes());
        self.out.extend_from_slice(&7u32.to_le_bytes());
        self.out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
        for v in vs {
            self.out.push(*v as u8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        // Patch the KV count (offset 16) and pad to the default alignment.
        let n = self.n_kv.to_le_bytes();
        self.out[16..24].copy_from_slice(&n);
        let pad = (32 - self.out.len() % 32) % 32;
        self.out.extend(std::iter::repeat_n(0u8, pad));
        self.out
    }
}

const N_LAYERS: usize = 41;

fn fixture() -> Vec<u8> {
    let mut w = W::new();
    w.str("general.architecture", "qwen4exp");
    w.u32("qwen4exp.block_count", N_LAYERS as u32);
    w.u32("qwen4exp.context_length", 1_048_576);
    w.u32("qwen4exp.embedding_length", 2048);
    w.u32("qwen4exp.attention.head_count", 16);
    w.u32("qwen4exp.attention.head_count_kv", 2);
    w.u32("qwen4exp.attention.key_length", 256);
    w.u32("qwen4exp.attention.value_length", 256);
    w.u32("qwen4exp.rope.dimension_count", 64);
    w.arr_u32("qwen4exp.rope.dimension_sections", &[11, 11, 10, 0]);
    w.f32("qwen4exp.rope.freq_base", 10_000_000.0);
    w.f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    w.u32("qwen4exp.expert_count", 256);
    w.u32("qwen4exp.expert_used_count", 8);
    w.u32("qwen4exp.expert_feed_forward_length", 512);
    w.u32("qwen4exp.expert_shared_feed_forward_length", 512);
    w.u32("qwen4exp.nextn_predict_layers", 1);
    w.u32("qwen4exp.ssm.conv_kernel", 4);
    w.u32("qwen4exp.ssm.state_size", 128);
    w.u32("qwen4exp.ssm.group_count", 16);
    w.u32("qwen4exp.ssm.time_step_rank", 32);
    w.u32("qwen4exp.ssm.inner_size", 4096);
    // Every fourth block (3, 7, ... 39) and the MTP block are full attention.
    let recurrent: Vec<bool> = (0..N_LAYERS)
        .map(|i| !(i % 4 == 3 || i == N_LAYERS - 1))
        .collect();
    w.arr_bool("qwen4exp.attention.recurrent_layers", &recurrent);
    w.u32("qwen4exp.full_attention_interval", 4);
    w.u32("qwen4exp.hyper_connection.count", 4);
    w.u32("qwen4exp.hyper_connection.low_rank", 256);
    w.u32("qwen4exp.attention.indexer.head_count", 4);
    w.u32("qwen4exp.attention.indexer.key_length", 128);
    w.u32("qwen4exp.attention.indexer.top_k", 2048);
    // u64 elements, like the real checkpoint's numeric arrays.
    w.arr_u64("qwen4exp.attention.compress_ratios", &[1u64; N_LAYERS]);
    w.arr_u32("qwen4exp.ple.layers", &[1]);
    w.u32("qwen4exp.ple.ngram_size", 3);
    w.u32("qwen4exp.ple.heads_per_ngram", 8);
    w.u32("qwen4exp.ple.conv_kernel", 4);
    w.u32("qwen4exp.embedding_length_per_layer_input", 128);
    w.arr_u32("qwen4exp.ple.head_offsets", &[0, 10000019, 20000038]);
    w.arr_u32(
        "qwen4exp.ple.head_vocab_sizes",
        &[10000019, 10000019, 10000019],
    );
    w.arr_u64(
        "qwen4exp.ple.layer_multipliers",
        &[23703573157769, 20109073645365, 8052911324071],
    );
    let pieces: Vec<&str> = vec!["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"];
    w.key("tokenizer.ggml.tokens");
    let mut arr = 9u32.to_le_bytes().to_vec();
    arr.extend_from_slice(&8u32.to_le_bytes());
    arr.extend_from_slice(&(pieces.len() as u64).to_le_bytes());
    for p in &pieces {
        arr.extend_from_slice(&(p.len() as u64).to_le_bytes());
        arr.extend_from_slice(p.as_bytes());
    }
    w.out.extend_from_slice(&arr);
    w.finish()
}

#[test]
fn parses_every_qwen4exp_key() {
    let buf = fixture();
    let g = Gguf::parse(&buf).unwrap();
    let c = Qwen4Config::from_gguf(&g).unwrap();
    assert_eq!(c.n_layers, 41);
    assert_eq!(c.hidden, 2048);
    assert_eq!(c.n_heads, 16);
    assert_eq!(c.n_kv_heads, 2);
    // head_dim comes from the metadata, not hidden / heads (2048/16 = 128).
    assert_eq!(c.head_dim, 256);
    assert_eq!(c.value_dim, 256);
    assert_eq!(c.rope_dim, 64);
    assert_eq!(c.rope_sections, vec![11, 11, 10, 0]);
    assert_eq!(c.theta, 10_000_000.0);
    assert_eq!(c.eps, 1e-6);
    assert_eq!(c.n_experts, 256);
    assert_eq!(c.n_experts_used, 8);
    assert_eq!(c.ffn_expert, 512);
    assert_eq!(c.ffn_shared, 512);
    assert_eq!(c.n_nextn, 1);
    assert_eq!(c.ssm_conv, 4);
    assert_eq!(c.ssm_state, 128);
    assert_eq!(c.ssm_groups, 16);
    assert_eq!(c.ssm_dt_rank, 32);
    assert_eq!(c.ssm_inner, 4096);
    assert_eq!(c.full_attn_interval, 4);
    assert_eq!(c.hc_count, 4);
    assert_eq!(c.hc_lowrank, 256);
    assert_eq!(c.indexer_heads, 4);
    assert_eq!(c.indexer_key_dim, 128);
    assert_eq!(c.indexer_top_k, 2048);
    assert_eq!(c.compress_ratios.len(), 41);
    assert_eq!(c.ple_layers, vec![1]);
    assert_eq!(c.ple_ngram, 3);
    assert_eq!(c.ple_heads_per_ngram, 8);
    assert_eq!(c.ple_conv, 4);
    assert_eq!(c.ple_embd, 128);
    assert_eq!(c.ple_head_offsets, vec![0, 10000019, 20000038]);
    assert_eq!(c.ple_head_vocab_sizes, vec![10000019, 10000019, 10000019]);
    assert_eq!(
        c.ple_layer_multipliers,
        vec![23703573157769, 20109073645365, 8052911324071]
    );
    assert_eq!(c.ctx, 1_048_576);
    assert_eq!(c.vocab, 8);
}

#[test]
fn classifies_blocks_from_the_recurrent_flags() {
    let buf = fixture();
    let g = Gguf::parse(&buf).unwrap();
    let c = Qwen4Config::from_gguf(&g).unwrap();
    assert_eq!(c.layer_kind(0), LayerKind::Recurrent);
    assert_eq!(c.layer_kind(3), LayerKind::Attention);
    assert_eq!(c.layer_kind(4), LayerKind::Recurrent);
    assert_eq!(c.layer_kind(39), LayerKind::Attention);
    assert_eq!(c.layer_kind(40), LayerKind::Attention);
    // 10 full-attention blocks among the 40, plus the MTP block.
    assert_eq!(c.n_attention_layers(), 11);
}

#[test]
fn rejects_a_checkpoint_missing_a_key() {
    let mut w = W::new();
    w.str("general.architecture", "qwen4exp");
    let buf = w.finish();
    let g = Gguf::parse(&buf).unwrap();
    assert!(Qwen4Config::from_gguf(&g).is_err());
}
