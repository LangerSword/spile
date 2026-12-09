//! SentencePiece (SPM) tokenizer read from GGUF metadata, matching llama.cpp's
//! `llm_tokenizer_spm_session` + `normalize()`.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::gguf::Gguf;

/// tokenizer.ggml.token_type values
const TOKEN_TYPE_CONTROL: i32 = 3;
const TOKEN_TYPE_BYTE: i32 = 6;

const ESCAPED_SPACE: &str = "▁";

pub struct Tokenizer {
    pieces: Vec<String>,
    scores: Vec<f32>,
    types: Vec<i32>,
    piece_to_id: HashMap<String, u32>,
    /// "<0xNN>" piece id per byte, for the byte fallback.
    byte_to_id: [Option<u32>; 256],
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub unk: Option<u32>,
    /// SPM normalisation: prepend an escaped space before the first word.
    add_space_prefix: bool,
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Option<Self> {
        let pieces: Vec<String> = g
            .get("tokenizer.ggml.tokens")?
            .as_str_array()?
            .into_iter()
            .map(str::to_string)
            .collect();
        let scores: Vec<f32> = g
            .get("tokenizer.ggml.scores")?
            .as_array()?
            .iter()
            .map(|v| v.as_f32().unwrap_or(0.0))
            .collect();
        let types: Vec<i32> = g
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .map(|v| match v {
                        crate::gguf::Value::I32(t) => *t,
                        _ => 1,
                    })
                    .collect()
            })
            .unwrap_or_else(|| vec![1; pieces.len()]);
        let id = |key: &str| g.get(key).and_then(|v| v.as_u32());
        Some(Self::from_parts(
            pieces,
            scores,
            types,
            id("tokenizer.ggml.bos_token_id"),
            id("tokenizer.ggml.eos_token_id"),
            id("tokenizer.ggml.unknown_token_id"),
        ))
    }

    pub fn from_parts(
        pieces: Vec<String>,
        scores: Vec<f32>,
        types: Vec<i32>,
        bos: Option<u32>,
        eos: Option<u32>,
        unk: Option<u32>,
    ) -> Self {
        assert_eq!(pieces.len(), scores.len());
        assert_eq!(pieces.len(), types.len());
        // Later duplicates win, like llama.cpp's token_to_id built in id order.
        let piece_to_id: HashMap<String, u32> =
            pieces.iter().enumerate().map(|(i, p)| (p.clone(), i as u32)).collect();
        let mut byte_to_id = [None; 256];
        for (id, piece) in pieces.iter().enumerate() {
            if types[id] == TOKEN_TYPE_BYTE {
                if let Some(hex) = piece.strip_prefix("<0x").and_then(|p| p.strip_suffix('>')) {
                    if let Ok(b) = u8::from_str_radix(hex, 16) {
                        byte_to_id[b as usize] = Some(id as u32);
                    }
                }
            }
        }
        Self { pieces, scores, types, piece_to_id, byte_to_id, bos, eos, unk, add_space_prefix: true }
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn piece(&self, id: u32) -> Option<&str> {
        self.pieces.get(id as usize).map(String::as_str)
    }

    /// Encode text the way llama.cpp's SPM path does; `add_special` prepends BOS.
    pub fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special {
            if let Some(bos) = self.bos {
                out.push(bos);
            }
        }
        let normalized = self.normalize(text);
        self.encode_normalized(&normalized, &mut out);
        out
    }

    /// Spaces become "▁", and one "▁" is prepended before the first word.
    fn normalize(&self, input: &str) -> String {
        let space = if self.add_space_prefix { ESCAPED_SPACE } else { " " };
        let mut normalized = String::with_capacity(input.len() * 2);
        let mut is_space_prepended = false;
        let mut processing_non_ws = false;
        for c in input.chars() {
            if c != ' ' {
                if !processing_non_ws {
                    processing_non_ws = true;
                    if self.add_space_prefix && !is_space_prepended {
                        normalized.push_str(space);
                        is_space_prepended = true;
                    }
                }
                normalized.push(c);
            } else {
                processing_non_ws = false;
                normalized.push_str(space);
            }
        }
        normalized
    }

    fn encode_normalized(&self, text: &str, out: &mut Vec<u32>) {
        // Symbols are UTF-8 characters, chained as a doubly linked list.
        struct Sym {
            start: usize,
            n: usize,
            prev: Option<usize>,
            next: Option<usize>,
        }
        #[derive(PartialEq)]
        struct Bigram {
            left: usize,
            right: usize,
            score: f32,
            size: usize,
        }
        // Highest score first; on a tie the lowest left index, like llama.cpp.
        impl Eq for Bigram {}
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Bigram {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering {
                self.score
                    .total_cmp(&o.score)
                    .then_with(|| Reverse(self.left).cmp(&Reverse(o.left)))
            }
        }

        let mut symbols = Vec::new();
        let mut offs = 0;
        for index in 0..text.chars().count() {
            let len = text[offs..].chars().next().unwrap().len_utf8();
            symbols.push(Sym {
                start: offs,
                n: len,
                prev: index.checked_sub(1),
                next: if offs + len == text.len() { None } else { Some(index + 1) },
            });
            offs += len;
        }

        let mut queue: BinaryHeap<Bigram> = BinaryHeap::new();
        let mut rev_merge: HashMap<String, (usize, usize)> = HashMap::new();

        let try_add = |left: Option<usize>, right: Option<usize>,
                           symbols: &[Sym], queue: &mut BinaryHeap<Bigram>,
                           rev_merge: &mut HashMap<String, (usize, usize)>| {
            let (Some(left), Some(right)) = (left, right) else { return };
            let s = &text[symbols[left].start..symbols[left].start + symbols[left].n + symbols[right].n];
            let Some(&token) = self.piece_to_id.get(s) else { return };
            queue.push(Bigram { left, right, score: self.scores[token as usize], size: s.len() });
            rev_merge.insert(s.to_string(), (left, right));
        };

        for i in 1..symbols.len() {
            try_add(Some(i - 1), Some(i), &symbols, &mut queue, &mut rev_merge);
        }

        while let Some(b) = queue.pop() {
            if symbols[b.left].n == 0 || symbols[b.right].n == 0
                || symbols[b.left].n + symbols[b.right].n != b.size
            {
                continue;
            }
            symbols[b.left].n += symbols[b.right].n;
            symbols[b.right].n = 0;
            symbols[b.left].next = symbols[b.right].next;
            if let Some(nx) = symbols[b.right].next {
                symbols[nx].prev = Some(b.left);
            }
            try_add(symbols[b.left].prev, Some(b.left), &symbols, &mut queue, &mut rev_merge);
            try_add(Some(b.left), symbols[b.left].next, &symbols, &mut queue, &mut rev_merge);
        }

        // Walk the merged chain in order; each symbol splits on its own stack.
        let mut i = 0;
        loop {
            let mut todo: Vec<usize> = vec![i];
            while let Some(idx) = todo.pop() {
                let s = &text[symbols[idx].start..symbols[idx].start + symbols[idx].n];
                if let Some(&token) = self.piece_to_id.get(s) {
                    out.push(token);
                } else if let Some(&(l, r)) = rev_merge.get(s) {
                    todo.push(r);
                    todo.push(l);
                } else {
                    for byte in s.as_bytes() {
                        if let Some(id) = self.byte_to_id[*byte as usize] {
                            out.push(id);
                        } else if let Some(unk) = self.unk {
                            out.push(unk);
                        }
                    }
                }
            }
            match symbols[i].next {
                Some(nx) => i = nx,
                None => break,
            }
        }
    }

    /// Detokenize to raw bytes; special tokens are dropped unless `special` is set.
    /// Bytes, not text: a byte-fallback token can be half of a UTF-8 sequence.
    pub fn decode_bytes(&self, ids: &[u32], special: bool) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        for &id in ids {
            let Some(piece) = self.piece(id) else { continue };
            let ty = self.types[id as usize];
            if ty == TOKEN_TYPE_BYTE {
                if let Some(hex) = piece.strip_prefix("<0x").and_then(|p| p.strip_suffix('>')) {
                    if let Ok(b) = u8::from_str_radix(hex, 16) {
                        out.push(b);
                        continue;
                    }
                }
            }
            if ty == TOKEN_TYPE_CONTROL {
                if special {
                    out.extend_from_slice(piece.as_bytes());
                }
                continue;
            }
            out.extend_from_slice(piece.replace(ESCAPED_SPACE, " ").as_bytes());
        }
        out
    }

    /// Detokenize to text, replacing any invalid UTF-8 with U+FFFD.
    pub fn decode(&self, ids: &[u32], special: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, special)).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(pieces: &[&str], scores: &[f32], types: &[i32]) -> Tokenizer {
        Tokenizer::from_parts(
            pieces.iter().map(|s| s.to_string()).collect(),
            scores.to_vec(),
            types.to_vec(),
            Some(1),
            Some(2),
            Some(0),
        )
    }

    #[test]
    fn normalizes_spaces_to_escaped_space_and_prepends_one() {
        let t = tok(&["▁", "a"], &[0.0, 0.0], &[1, 1]);
        assert_eq!(t.normalize("a b"), "▁a▁b");
        assert_eq!(t.normalize(" a"), "▁▁a");
    }

    #[test]
    fn merges_the_highest_scoring_pair_first() {
        // "ab" scores above "▁a", so "▁ab" is reachable only via "ab" first.
        let t = tok(
            &["▁", "a", "b", "ab", "▁a", "▁ab"],
            &[0.0, 0.0, 0.0, -1.0, -2.0, -3.0],
            &[1; 6],
        );
        assert_eq!(t.encode("ab", false), vec![5]);
        // Without "▁ab" the merge stops at "▁" + "ab".
        let t2 = tok(&["▁", "a", "b", "ab", "▁a"], &[0.0, 0.0, 0.0, -1.0, -2.0], &[1; 5]);
        assert_eq!(t2.encode("ab", false), vec![0, 3]);
    }

    #[test]
    fn add_special_prepends_bos() {
        let t = tok(&["▁", "a"], &[0.0, 0.0], &[1, 1]);
        assert_eq!(t.encode("a", true), vec![1, 0, 1]);
        assert_eq!(t.encode("a", false), vec![0, 1]);
    }

    #[test]
    fn falls_back_to_byte_tokens_for_unknown_text() {
        let mut pieces = vec!["▁".to_string(), "a".to_string()];
        let mut scores = vec![0.0, 0.0];
        let mut types = vec![1, 1];
        let byte_pieces: Vec<String> = (0..=255u16).map(|b| format!("<0x{b:02X}>")).collect();
        for p in &byte_pieces {
            pieces.push(p.clone());
            scores.push(0.0);
            types.push(TOKEN_TYPE_BYTE);
        }
        let t = Tokenizer::from_parts(pieces, scores, types, None, None, None);
        let ids = t.encode("az", false);
        // "▁" then "a" (a real piece) then the bytes of "z".
        assert_eq!(&ids[..2], &[0, 1]);
        let z = b'z' as usize;
        assert_eq!(ids[2..], [2 + z as u32]);
        assert_eq!(t.decode(&ids, false), " az");
    }

    #[test]
    fn decode_keeps_raw_bytes_until_the_end() {
        let mut pieces = vec!["▁".to_string(), "hi".to_string()];
        let mut scores = vec![0.0, 0.0];
        let mut types = vec![1, 1];
        for p in ["<0xD3>", "<0x81>"] {
            pieces.push(p.to_string());
            scores.push(0.0);
            types.push(TOKEN_TYPE_BYTE);
        }
        let t = Tokenizer::from_parts(pieces, scores, types, None, None, None);
        // 0xD3 0x81 is only valid UTF-8 as part of a longer sequence: bytes must survive.
        assert_eq!(t.decode_bytes(&[0, 1, 2, 3], false), b" hi\xd3\x81".to_vec());
        // A lone 0xD3 is invalid UTF-8, so as text it comes back as a replacement character.
        assert!(t.decode(&[2], false).contains('\u{FFFD}'));
    }

    #[test]
    fn decode_joins_bytes_and_drops_control_tokens() {
        let t = tok(&["▁", "hi", "<s>"], &[0.0, 0.0, 0.0], &[1, 1, TOKEN_TYPE_CONTROL]);
        assert_eq!(t.decode(&[2, 0, 1], false), " hi");
        assert_eq!(t.decode(&[2, 0, 1], true), "<s> hi");
    }
}
