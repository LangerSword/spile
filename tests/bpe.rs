//! GPT-2 byte-level BPE: pre-tokenizer split, merge ranks, byte fallback, and
//! the `tokenizer.ggml.model` dispatch in `Tokenizer::from_gguf`.

use spile::gguf::Gguf;
use spile::tokenizer::Tokenizer;

const NORMAL: i32 = 1;
const CONTROL: i32 = 3;

fn to_vec(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// A tiny byte-level vocabulary over "abc", space, a contraction and a digit,
/// with merges ranked so that composed pieces are only reachable in order.
fn mini() -> Tokenizer {
    let pieces = to_vec(&[
        "<unk>",   // 0
        "a",       // 1
        "b",       // 2
        "c",       // 3
        "Ġ",       // 4 (space)
        "ab",      // 5
        "abc",     // 6
        "Ġa",      // 7
        "Ġb",      // 8
        "Ġab",     // 9
        "<|end|>", // 10
        "ĠĠ",      // 11
        "s",       // 12
        "'s",      // 13
        "1",       // 14
    ]);
    let mut types = vec![NORMAL; pieces.len()];
    types[10] = CONTROL;
    let merges = to_vec(&[
        "a b",  // 0 -> ab
        "ab c", // 1 -> abc
        "Ġ a",  // 2 -> Ġa
        "Ġ b",  // 3 -> Ġb
        "Ġa b", // 4 -> Ġab
        "Ġ Ġ",  // 5 -> ĠĠ
        "' s",  // 6 -> 's
        "Ġ ab", // 7 -> Ġab, only after ab exists
    ]);
    Tokenizer::from_bpe_parts(pieces, types, merges, None, None, Some(0))
}

/// GPT-2's bytes_to_unicode, written independently of the implementation:
/// printable Latin-1 maps to itself, every other byte to U+0100 + n.
fn gpt2_bytes() -> Vec<char> {
    let mut bs: Vec<u32> = (0x21..=0x7E)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = vec!['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        map[b as usize] = char::from_u32(c).unwrap();
    }
    map
}

/// Every mapped byte as its own piece, so ids are byte values.
fn byte_vocab() -> Tokenizer {
    let pieces: Vec<String> = gpt2_bytes().iter().map(|c| c.to_string()).collect();
    let types = vec![NORMAL; pieces.len()];
    Tokenizer::from_bpe_parts(pieces, types, Vec::new(), None, None, None)
}

#[test]
fn merges_by_rank_into_hand_merged_words() {
    let t = mini();
    // "a b" (rank 0) then "ab c" (rank 1).
    assert_eq!(t.encode("abc", false), vec![6]);
    // "ab" is a token, but " c" starts a new word: no merge across the split.
    assert_eq!(t.encode("ab c", false), vec![5, 4, 3]);
    // " a" is one word (the leading space joins the letter run) and merges to "Ġa".
    assert_eq!(t.encode(" a", false), vec![7]);
    // " ab": "a b" (rank 0) runs first, leaving "Ġ ab" (rank 7) as the only way
    // to reach "Ġab" - rank order, not greedy left-to-right, decides.
    assert_eq!(t.encode(" ab", false), vec![9]);
}

#[test]
fn whitespace_split_follows_the_lookahead_rule() {
    let t = mini();
    // Two spaces before a word: \s+(?!\S) backtracks to one, leaving the
    // second to attach to "b" as " b" -> "Ġb"; "Ġ Ġ" never gets a chance.
    assert_eq!(t.encode("a  b", false), vec![1, 4, 8]);
    // Trailing whitespace is a single \s+ run, so the same two spaces merge.
    assert_eq!(t.encode("a  ", false), vec![1, 11]);
}

#[test]
fn contractions_are_their_own_word() {
    let t = mini();
    assert_eq!(t.encode("a's", false), vec![1, 13]);
}

#[test]
fn digits_are_single_char_words() {
    let t = mini();
    assert_eq!(t.encode("a1", false), vec![1, 14]);
}

#[test]
fn decode_drops_control_tokens_unless_asked() {
    let t = mini();
    assert_eq!(t.decode(&[1, 10, 2], false), "ab");
    assert_eq!(t.decode(&[1, 10, 2], true), "a<|end|>b");
}

#[test]
fn unknown_multibyte_char_falls_back_to_byte_tokens() {
    let t = byte_vocab();
    // "é" is U+00E9: two UTF-8 bytes, each mapped to its own piece. With no
    // merges it comes out as two byte-level ids, in byte order.
    let ids = t.encode("é", false);
    assert_eq!(ids, vec![0xC3, 0xA9]);
    // Decoding maps the pieces straight back to the original bytes and text.
    assert_eq!(t.decode_bytes(&ids, false), "é".as_bytes());
    assert_eq!(t.decode(&ids, false), "é");
    // The whole pipeline round-trips multi-byte text, spaces included.
    assert_eq!(t.decode(&t.encode("héllo ✓", false), false), "héllo ✓");
}

#[test]
fn a_missing_byte_piece_falls_back_to_unk() {
    let map = gpt2_bytes();
    // Drop the piece for byte 0xA9 ('©') and keep unk as the last id.
    let kept: Vec<char> = (0..256).filter(|&b| b != 0xA9).map(|b| map[b]).collect();
    let mut pieces: Vec<String> = kept.iter().map(|c| c.to_string()).collect();
    pieces.push("<unk>".to_string());
    let unk = pieces.len() as u32 - 1;
    let types = vec![NORMAL; pieces.len()];
    let t = Tokenizer::from_bpe_parts(pieces, types, Vec::new(), None, None, Some(unk));
    let id_of = |c: char| kept.iter().position(|&k| k == c).unwrap() as u32;
    assert_eq!(t.encode("é", false), vec![id_of(map[0xC3]), unk]);
}

#[test]
fn repeated_words_are_cached_and_encode_the_same() {
    let t = mini();
    let text = "hello world hello world hello world";
    let first = t.encode(text, false);
    let entries = t.bpe_cache_entries();
    let second = t.encode(text, false);
    assert_eq!(first, second, "the cache must not change the ids");
    assert!(entries > 0, "words should have been cached");
    // The second pass added no new words.
    assert_eq!(t.bpe_cache_entries(), entries);
}

#[test]
fn add_special_prepends_bos_only_when_the_checkpoint_has_one() {
    let pieces = to_vec(&["<s>", "a"]);
    let types = vec![NORMAL; 2];
    let t = Tokenizer::from_bpe_parts(pieces, types, Vec::new(), Some(0), None, None);
    assert_eq!(t.encode("a", true), vec![0, 1]);
    assert_eq!(t.encode("a", false), vec![1]);
    // mini() has no BOS, like the Qwen4 checkpoint.
    assert_eq!(mini().encode("a", true), vec![1]);
}

// ---------------------------------------------------------------------------
// A metadata-only GGUF writer, independent of the reader.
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

    fn str(&mut self, k: &str, v: &str) {
        self.key(k);
        self.out.extend_from_slice(&8u32.to_le_bytes());
        self.out.extend_from_slice(&(v.len() as u64).to_le_bytes());
        self.out.extend_from_slice(v.as_bytes());
    }

    fn arr_str(&mut self, k: &str, vs: &[&str]) {
        self.key(k);
        self.out.extend_from_slice(&9u32.to_le_bytes());
        self.out.extend_from_slice(&8u32.to_le_bytes());
        self.out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
        for v in vs {
            self.out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            self.out.extend_from_slice(v.as_bytes());
        }
    }

    fn arr_i32(&mut self, k: &str, vs: &[i32]) {
        self.key(k);
        self.out.extend_from_slice(&9u32.to_le_bytes());
        self.out.extend_from_slice(&5u32.to_le_bytes());
        self.out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
        for v in vs {
            self.out.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn arr_f32(&mut self, k: &str, vs: &[f32]) {
        self.key(k);
        self.out.extend_from_slice(&9u32.to_le_bytes());
        self.out.extend_from_slice(&6u32.to_le_bytes());
        self.out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
        for v in vs {
            self.out.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn finish(mut self) -> Vec<u8> {
        let n = self.n_kv.to_le_bytes();
        self.out[16..24].copy_from_slice(&n);
        let pad = (32 - self.out.len() % 32) % 32;
        self.out.extend(std::iter::repeat_n(0u8, pad));
        self.out
    }
}

#[test]
fn from_gguf_reads_the_model_kind() {
    // "gpt2" plus merges builds a BPE tokenizer; no scores are needed.
    let mut w = W::new();
    w.str("tokenizer.ggml.model", "gpt2");
    w.arr_str("tokenizer.ggml.tokens", &["a", "b", "ab"]);
    w.arr_i32("tokenizer.ggml.token_type", &[NORMAL, NORMAL, NORMAL]);
    w.arr_str("tokenizer.ggml.merges", &["a b"]);
    let buf = w.finish();
    let g = Gguf::parse(&buf).unwrap();
    let t = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(t.encode("ab", false), vec![2]);

    // "llama" (or an absent model) stays SPM: it reads scores and prepends
    // the escaped space.
    let mut w = W::new();
    w.str("tokenizer.ggml.model", "llama");
    w.arr_str("tokenizer.ggml.tokens", &["▁", "a"]);
    w.arr_f32("tokenizer.ggml.scores", &[0.0, 0.0]);
    w.arr_i32("tokenizer.ggml.token_type", &[NORMAL, NORMAL]);
    let buf = w.finish();
    let g = Gguf::parse(&buf).unwrap();
    let t = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(t.encode("a", false), vec![0, 1]);
}
