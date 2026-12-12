//! Tokenizers read from GGUF metadata: SentencePiece (SPM) unigram and GPT-2
//! byte-level BPE, matching llama.cpp's `llm_tokenizer_spm_session` /
//! `llm_tokenizer_bpe_session` + `normalize()`.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::gguf::Gguf;

/// tokenizer.ggml.token_type values
const TOKEN_TYPE_CONTROL: i32 = 3;
const TOKEN_TYPE_BYTE: i32 = 6;

const ESCAPED_SPACE: &str = "▁";

/// Which algorithm `encode` runs.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// SentencePiece unigram: score-ranked merges over a whole normalized string.
    Spm,
    /// GPT-2 byte-level BPE: rank-ordered merges over pre-tokenized words.
    Bpe,
}

pub struct Tokenizer {
    kind: Kind,
    pieces: Vec<String>,
    scores: Vec<f32>,
    types: Vec<i32>,
    piece_to_id: HashMap<String, u32>,
    /// "left right" -> rank (its index in tokenizer.ggml.merges), for BPE.
    bpe_ranks: HashMap<(String, String), usize>,
    /// GPT-2 byte -> unicode char, for BPE encoding.
    byte_encoder: [char; 256],
    /// Unicode char -> GPT-2 byte, the inverse, for BPE decoding.
    byte_decoder: HashMap<char, u8>,
    /// Byte-encoded word -> merged ids: agent traffic repeats the same words
    /// constantly, and merges are the expensive part (the idea from GigaToken).
    bpe_cache: std::sync::Mutex<HashMap<String, Vec<u32>>>,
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
        let bos = id("tokenizer.ggml.bos_token_id");
        let eos = id("tokenizer.ggml.eos_token_id");
        let unk = id("tokenizer.ggml.unknown_token_id");
        // "llama" (or absent) is SPM; "gpt2" is byte-level BPE.
        let model = g
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if model == "gpt2" {
            let merges: Vec<String> = g
                .get("tokenizer.ggml.merges")
                .and_then(|v| v.as_str_array())
                .map(|a| a.into_iter().map(str::to_string).collect())
                .unwrap_or_default();
            return Some(Self::from_bpe_parts(pieces, types, merges, bos, eos, unk));
        }
        let scores: Vec<f32> = g
            .get("tokenizer.ggml.scores")?
            .as_array()?
            .iter()
            .map(|v| v.as_f32().unwrap_or(0.0))
            .collect();
        Some(Self::from_parts(pieces, scores, types, bos, eos, unk))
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
        let piece_to_id: HashMap<String, u32> = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (p.clone(), i as u32))
            .collect();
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
        Self {
            kind: Kind::Spm,
            pieces,
            scores,
            types,
            piece_to_id,
            bpe_ranks: HashMap::new(),
            byte_encoder: gpt2_byte_encoder(),
            byte_decoder: HashMap::new(),
            bpe_cache: std::sync::Mutex::new(HashMap::new()),
            byte_to_id,
            bos,
            eos,
            unk,
            add_space_prefix: true,
        }
    }

    /// A GPT-2 byte-level BPE vocabulary: pieces are already in byte-encoded
    /// form ("Ġ" for a space), and each merge is "left right".
    pub fn from_bpe_parts(
        pieces: Vec<String>,
        types: Vec<i32>,
        merges: Vec<String>,
        bos: Option<u32>,
        eos: Option<u32>,
        unk: Option<u32>,
    ) -> Self {
        assert_eq!(pieces.len(), types.len());
        let scores = vec![0.0; pieces.len()];
        let mut t = Self::from_parts(pieces, scores, types, bos, eos, unk);
        t.kind = Kind::Bpe;
        t.add_space_prefix = false;
        // A merge's rank is its index. Split on the first space after the
        // first byte: 0x20 never occurs inside a multi-byte UTF-8 sequence,
        // so the split is always on a char boundary.
        for (rank, merge) in merges.iter().enumerate() {
            let sep = merge
                .as_bytes()
                .iter()
                .skip(1)
                .position(|&b| b == b' ')
                .map(|i| i + 1);
            if let Some(sep) = sep {
                let (left, right) = (merge[..sep].to_string(), merge[sep + 1..].to_string());
                t.bpe_ranks.insert((left, right), rank);
            }
        }
        t.byte_encoder = gpt2_byte_encoder();
        t.byte_decoder = t
            .byte_encoder
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        t
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn piece(&self, id: u32) -> Option<&str> {
        self.pieces.get(id as usize).map(String::as_str)
    }

    /// Id of an exact piece string (special tokens included), for callers
    /// that assemble token sequences themselves (chat templates).
    pub fn id_for_piece(&self, piece: &str) -> Option<u32> {
        self.piece_to_id.get(piece).copied()
    }

    /// Encode text like llama.cpp's SPM or BPE path; `add_special` prepends BOS.
    pub fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special {
            if let Some(bos) = self.bos {
                out.push(bos);
            }
        }
        match self.kind {
            Kind::Spm => {
                let normalized = self.normalize(text);
                self.encode_normalized(&normalized, &mut out);
            }
            Kind::Bpe => self.encode_bpe(text, &mut out),
        }
        out
    }

    /// Byte-level BPE: pre-tokenize, byte-encode each word, merge by rank,
    /// then map to ids with a byte fallback. Merged words are cached.
    fn encode_bpe(&self, text: &str, out: &mut Vec<u32>) {
        let mut cache = self.bpe_cache.lock().unwrap_or_else(|e| e.into_inner());
        for word in qwen_split(text) {
            let word: String = word
                .as_bytes()
                .iter()
                .map(|&b| self.byte_encoder[b as usize])
                .collect();
            if let Some(ids) = cache.get(&word) {
                out.extend_from_slice(ids);
                continue;
            }
            let ids = self.bpe_word(&word);
            if cache.len() >= 65536 {
                cache.clear();
            }
            cache.insert(word, ids.clone());
            out.extend_from_slice(&ids);
        }
    }

    /// Number of cached words (a diagnostic).
    pub fn bpe_cache_entries(&self) -> usize {
        self.bpe_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Merge one byte-encoded word and map its symbols to ids.
    fn bpe_word(&self, word: &str) -> Vec<u32> {
        let mut out = Vec::new();
        {
            // Symbols are the word's chars, chained as a linked list.
            let chars: Vec<char> = word.chars().collect();
            let mut prev: Vec<Option<usize>> = (0..chars.len()).map(|i| i.checked_sub(1)).collect();
            let mut next: Vec<Option<usize>> = (0..chars.len())
                .map(|i| {
                    if i + 1 == chars.len() {
                        None
                    } else {
                        Some(i + 1)
                    }
                })
                .collect();
            let mut alive = vec![true; chars.len()];
            let mut text_of: Vec<String> = chars.iter().map(char::to_string).collect();

            // A binary heap of (rank, left) keeps the lowest rank first; on a
            // tie the lowest left index, like llama.cpp's comparator.
            let mut queue: BinaryHeap<Reverse<(usize, usize, usize, usize)>> = BinaryHeap::new();
            // Stale entries are skipped by size; (left, right, size) is the key.
            let rank_of = |left: &str, right: &str| -> Option<usize> {
                self.bpe_ranks
                    .get(&(left.to_string(), right.to_string()))
                    .copied()
            };
            for i in 1..chars.len() {
                if let Some(rank) = rank_of(&text_of[i - 1], &text_of[i]) {
                    let size = text_of[i - 1].len() + text_of[i].len();
                    queue.push(Reverse((rank, i - 1, i, size)));
                }
            }

            while let Some(Reverse((_rank, left, right, size))) = queue.pop() {
                if !alive[left]
                    || !alive[right]
                    || next[left] != Some(right)
                    || text_of[left].len() + text_of[right].len() != size
                {
                    continue;
                }
                // Merge right into left.
                let right_text = text_of[right].clone();
                text_of[left].push_str(&right_text);
                alive[right] = false;
                next[left] = next[right];
                if let Some(nx) = next[right] {
                    prev[nx] = Some(left);
                }
                if let Some(p) = prev[left] {
                    if let Some(rank) = rank_of(&text_of[p], &text_of[left]) {
                        let size = text_of[p].len() + text_of[left].len();
                        queue.push(Reverse((rank, p, left, size)));
                    }
                }
                if let Some(nx) = next[left] {
                    if let Some(rank) = rank_of(&text_of[left], &text_of[nx]) {
                        let size = text_of[left].len() + text_of[nx].len();
                        queue.push(Reverse((rank, left, nx, size)));
                    }
                }
            }

            // Each surviving symbol is a piece; unknown pieces fall back to
            // their bytes, then to unk.
            for (i, sym) in text_of.iter().enumerate() {
                if !alive[i] {
                    continue;
                }
                if let Some(&id) = self.piece_to_id.get(sym) {
                    out.push(id);
                } else {
                    for ch in sym.chars() {
                        let byte = self.byte_decoder.get(&ch).copied();
                        match byte.and_then(|b| {
                            self.piece_to_id
                                .get(&self.byte_encoder[b as usize].to_string())
                                .copied()
                        }) {
                            Some(id) => out.push(id),
                            None => {
                                if let Some(unk) = self.unk {
                                    out.push(unk);
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Spaces become "▁", and one "▁" is prepended before the first word.
    fn normalize(&self, input: &str) -> String {
        let space = if self.add_space_prefix {
            ESCAPED_SPACE
        } else {
            " "
        };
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
                next: if offs + len == text.len() {
                    None
                } else {
                    Some(index + 1)
                },
            });
            offs += len;
        }

        let mut queue: BinaryHeap<Bigram> = BinaryHeap::new();
        let mut rev_merge: HashMap<String, (usize, usize)> = HashMap::new();

        let try_add = |left: Option<usize>,
                       right: Option<usize>,
                       symbols: &[Sym],
                       queue: &mut BinaryHeap<Bigram>,
                       rev_merge: &mut HashMap<String, (usize, usize)>| {
            let (Some(left), Some(right)) = (left, right) else {
                return;
            };
            let s = &text
                [symbols[left].start..symbols[left].start + symbols[left].n + symbols[right].n];
            let Some(&token) = self.piece_to_id.get(s) else {
                return;
            };
            queue.push(Bigram {
                left,
                right,
                score: self.scores[token as usize],
                size: s.len(),
            });
            rev_merge.insert(s.to_string(), (left, right));
        };

        for i in 1..symbols.len() {
            try_add(Some(i - 1), Some(i), &symbols, &mut queue, &mut rev_merge);
        }

        while let Some(b) = queue.pop() {
            if symbols[b.left].n == 0
                || symbols[b.right].n == 0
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
            try_add(
                symbols[b.left].prev,
                Some(b.left),
                &symbols,
                &mut queue,
                &mut rev_merge,
            );
            try_add(
                Some(b.left),
                symbols[b.left].next,
                &symbols,
                &mut queue,
                &mut rev_merge,
            );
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
            let Some(piece) = self.piece(id) else {
                continue;
            };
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
            match self.kind {
                // The piece text is the byte mapping's output: map it back.
                Kind::Bpe => out.extend(
                    piece
                        .chars()
                        .filter_map(|c| self.byte_decoder.get(&c).copied()),
                ),
                Kind::Spm => out.extend_from_slice(piece.replace(ESCAPED_SPACE, " ").as_bytes()),
            }
        }
        out
    }

    /// Detokenize to text, replacing any invalid UTF-8 with U+FFFD.
    pub fn decode(&self, ids: &[u32], special: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, special)).into_owned()
    }
}

/// GPT-2's `bytes_to_unicode`: printable Latin-1 maps to itself, every other
/// byte to U+0100 + n, in byte order.
fn gpt2_byte_encoder() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut taken = [false; 256];
    for b in (0x21..=0x7E).chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        map[b as usize] = char::from_u32(b as u32).unwrap();
        taken[b as usize] = true;
    }
    let mut n = 0;
    for b in 0..256 {
        if !taken[b] {
            map[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    map
}

/// The Qwen-family pre-tokenizer split (llama.cpp's Qwen2 regex, which
/// `tokenizer.ggml.pre = "qwen4"` also selects):
/// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
/// |[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*
/// |\s*[\r\n]+|\s+(?!\S)|\s+`
/// Hand-rolled over char classes; letters are `char::is_alphabetic`, numbers
/// `char::is_numeric` (llama.cpp's `\p{N}` table), whitespace `char::is_whitespace`.
fn qwen_split(text: &str) -> Vec<&str> {
    let c: Vec<char> = text.chars().collect();
    let at = |i: usize| -> Option<char> { c.get(i).copied() };
    let is_letter = |ch: Option<char>| ch.is_some_and(char::is_alphabetic);
    let is_number = |ch: Option<char>| ch.is_some_and(char::is_numeric);
    let is_space = |ch: Option<char>| ch.is_some_and(char::is_whitespace);
    let is_word = |ch: Option<char>| is_letter(ch) || is_number(ch) || is_space(ch);
    let byte_len = |a: usize, b: usize| -> usize { c[a..b].iter().map(|ch| ch.len_utf8()).sum() };

    // Word boundaries in char indices, translated to byte offsets at the end.
    let mut bounds: Vec<usize> = Vec::new();
    let mut pos = 0;
    while pos < c.len() {
        let ch = c[pos];
        let end;
        // Contraction: 's 't 'm 'd, or 're 've 'll, case-insensitive.
        if ch == '\'' {
            let n1 = at(pos + 1).map(|x| x.to_ascii_lowercase());
            if matches!(n1, Some('s' | 't' | 'm' | 'd')) {
                end = pos + 2;
            } else {
                let n2 = at(pos + 2).map(|x| x.to_ascii_lowercase());
                if matches!(
                    (n1, n2),
                    (Some('r' | 'v'), Some('e')) | (Some('l'), Some('l'))
                ) {
                    end = pos + 3;
                } else {
                    end = pos + 1;
                }
            }
            bounds.push(end);
            pos = end;
            continue;
        }
        // [^\r\n\p{L}\p{N}]?\p{L}+ : an optional lead char, then a letter run.
        if ch != '\r'
            && ch != '\n'
            && !ch.is_numeric()
            && (ch.is_alphabetic() || is_letter(at(pos + 1)))
        {
            let mut p = pos + 1;
            while is_letter(at(p)) {
                p += 1;
            }
            end = p;
            bounds.push(end);
            pos = end;
            continue;
        }
        // \p{N} : single digits.
        if ch.is_numeric() {
            end = pos + 1;
            bounds.push(end);
            pos = end;
            continue;
        }
        //  ?[^\s\p{L}\p{N}]+[\r\n]* : punctuation runs, with trailing newlines.
        let lead = if ch == ' ' { 1 } else { 0 };
        let first = at(pos + lead);
        if !is_word(first) {
            let mut p = pos + lead;
            while matches!(at(p), Some(x) if !x.is_whitespace() && !x.is_alphabetic() && !x.is_numeric())
            {
                p += 1;
            }
            while matches!(at(p), Some('\r' | '\n')) {
                p += 1;
            }
            end = p;
            bounds.push(end);
            pos = end;
            continue;
        }
        // Whiteness runs: \s*[\r\n]+, then \s+(?!\S), then \s+.
        let mut p = pos;
        let mut last_r_or_n = None;
        while is_space(at(p)) {
            if matches!(at(p), Some('\r' | '\n')) {
                last_r_or_n = Some(p + 1);
            }
            p += 1;
        }
        let n_ws = p - pos;
        end = if let Some(last) = last_r_or_n {
            last
        } else if n_ws > 1 && at(pos + n_ws).is_some() {
            pos + n_ws - 1
        } else if n_ws > 0 {
            p
        } else {
            pos + 1
        };
        bounds.push(end);
        pos = end;
    }

    let mut words = Vec::with_capacity(bounds.len());
    let mut char_start = 0;
    let mut byte_start = 0;
    for b in bounds {
        let byte_end = byte_start + byte_len(char_start, b);
        words.push(&text[byte_start..byte_end]);
        char_start = b;
        byte_start = byte_end;
    }
    words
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
        let t2 = tok(
            &["▁", "a", "b", "ab", "▁a"],
            &[0.0, 0.0, 0.0, -1.0, -2.0],
            &[1; 5],
        );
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
        assert_eq!(
            t.decode_bytes(&[0, 1, 2, 3], false),
            b" hi\xd3\x81".to_vec()
        );
        // A lone 0xD3 is invalid UTF-8, so as text it comes back as a replacement character.
        assert!(t.decode(&[2], false).contains('\u{FFFD}'));
    }

    #[test]
    fn decode_joins_bytes_and_drops_control_tokens() {
        let t = tok(
            &["▁", "hi", "<s>"],
            &[0.0, 0.0, 0.0],
            &[1, 1, TOKEN_TYPE_CONTROL],
        );
        assert_eq!(t.decode(&[2, 0, 1], false), " hi");
        assert_eq!(t.decode(&[2, 0, 1], true), "<s> hi");
    }
}
