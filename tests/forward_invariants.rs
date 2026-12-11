//! Behavioural invariants of the forward pass that hold regardless of the
//! exact numerics: KV-cache capacity must not matter, later tokens must not
//! change an earlier prediction, and a long run must stay finite.
//!
//! These run against a real tiny llama model. Machines without it skip.

use std::path::PathBuf;
use std::sync::OnceLock;

use spile::gguf::{Gguf, GgufFile};
use spile::model::{argmax, KvCache, Model};

const MODEL_REL: &str = "Models/tinyllamas/stories15M-q4_0.gguf";

fn model_path() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/lakshaya".into());
    PathBuf::from(home).join(MODEL_REL)
}

/// The model, loaded once per test process. `None` when the file is absent.
fn shared_model() -> Option<&'static Model> {
    static MODEL: OnceLock<Option<Model>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let path = model_path();
            if !path.is_file() {
                return None;
            }
            let file = GgufFile::open(&path).unwrap();
            let g: Gguf = file.parse().unwrap();
            Some(Model::load(&g).unwrap())
        })
        .as_ref()
}

/// Token id `i` wrapped into the vocabulary.
fn token(model: &Model, i: usize) -> u32 {
    (i % model.cfg.vocab) as u32
}

/// (1) The KV cache is pure history: a bigger allocation must not change a
/// single logit.
#[test]
fn kv_cache_capacity_does_not_change_logits() {
    let Some(model) = shared_model() else {
        eprintln!(
            "skipping: tiny llama model not found at {}",
            model_path().display()
        );
        return;
    };

    let prompt: Vec<u32> = (0..12).map(|i| token(model, i * 37 + 5)).collect();
    let mut small = KvCache::with_ctx(&model.cfg, 128);
    let mut large = KvCache::with_ctx(&model.cfg, 512);
    assert_eq!(small.capacity(), 128);
    assert_eq!(large.capacity(), 512);

    for (pos, &tok) in prompt.iter().enumerate() {
        let a = model.forward(tok, pos, &mut small);
        let b = model.forward(tok, pos, &mut large);
        assert_eq!(
            a, b,
            "logits differ at position {pos} between a 128 and a 512 token cache"
        );
    }
    assert_eq!(small.len(), prompt.len());
    assert_eq!(large.len(), prompt.len());
}

/// (2) Causality: what follows the prefix cannot change the prediction made
/// at the end of the prefix.
#[test]
fn later_tokens_do_not_change_an_earlier_prediction() {
    let Some(model) = shared_model() else {
        eprintln!(
            "skipping: tiny llama model not found at {}",
            model_path().display()
        );
        return;
    };

    let prefix: Vec<u32> = [11usize, 22, 33, 44, 55]
        .iter()
        .map(|&i| token(model, i))
        .collect();
    let cont_a: Vec<u32> = [66usize, 77, 88].iter().map(|&i| token(model, i)).collect();
    let cont_b: Vec<u32> = [99usize, 111, 123]
        .iter()
        .map(|&i| token(model, i))
        .collect();
    assert_ne!(cont_a, cont_b);

    // The prefix alone: the prediction after its last token.
    let mut prefix_cache = KvCache::new(&model.cfg);
    let mut prefix_logits = Vec::new();
    for (pos, &tok) in prefix.iter().enumerate() {
        prefix_logits = model.forward(tok, pos, &mut prefix_cache);
    }

    // The same prefix inside longer prompts that continue differently.
    for cont in [&cont_a, &cont_b] {
        let mut cache = KvCache::new(&model.cfg);
        let mut at_prefix_end = Vec::new();
        let prompt: Vec<u32> = prefix.iter().chain(cont.iter()).copied().collect();
        for (pos, &tok) in prompt.iter().enumerate() {
            let logits = model.forward(tok, pos, &mut cache);
            if pos + 1 == prefix.len() {
                at_prefix_end = logits;
            }
        }
        assert_eq!(
            argmax(&at_prefix_end),
            argmax(&prefix_logits),
            "continuation {cont:?} changed the argmax of the prefix"
        );
        assert_eq!(
            at_prefix_end, prefix_logits,
            "continuation {cont:?} changed the prefix logits"
        );
    }
}

/// (3) A 64-token run produces finite logits at every position.
#[test]
fn logits_are_finite_over_a_64_token_run() {
    let Some(model) = shared_model() else {
        eprintln!(
            "skipping: tiny llama model not found at {}",
            model_path().display()
        );
        return;
    };

    let mut cache = KvCache::with_ctx(&model.cfg, 64);
    for pos in 0..64 {
        let tok = token(model, pos * 131 + 7);
        let logits = model.forward(tok, pos, &mut cache);
        assert_eq!(logits.len(), model.cfg.vocab);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite logit at position {pos}"
        );
    }
    assert_eq!(cache.len(), 64);
}
