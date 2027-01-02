//! Native English PnC (Punctuation, Capitalization & Quote-Span) Transformer (`.tpnc`, `TPNC1` + `TVOC`).
//!
//! Pure Rust, zero dependencies, `no_std + alloc` compatible, zero `unsafe`.
//! Supports `q4g64`, `q8row`, and `f16` weights, factorized embeddings (`emb_dim`), `ShiftConv3`,
//! QK-Norm + interleaved RoPE, bias-free 4D prosody/pause channel, Coupled Refinement Head,
//! `char16` / `subword3` casing, 5-state BIOES Viterbi quote decoding with whole-utterance quote
//! suppression, and audio-grounded Zapformer `?`/`!`/`?!` anchor preservation.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
use crate::compat::{F32Ext, F64Ext};
use crate::kernels::{self, Linear, Packed, Quant, QuantF, Weight};
use crate::Word;

const PUNCT_LABELS: [&str; 7] = ["", ",", ".", "?", "!", ":", "—"];
const CASE_LOWER: usize = 0;
const CASE_UPPER: usize = 2;

const Q_O: usize = 0;
const Q_B: usize = 1;
const Q_I: usize = 2;
const Q_E: usize = 3;
const Q_S: usize = 4;
const NUM_QUOTE: usize = 5;

const DEFAULT_MAX_SUBWORDS: usize = 384;

/// Configuration parsed from the `TPNC1` JSON header.
#[derive(Clone, Debug)]
pub struct TpncConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub num_punct: usize,
    pub num_case: usize,
    pub char16: bool,
    pub char_case_slots: usize,
    pub use_quote_head: bool,
    pub num_quote: usize,
    pub max_len: usize,
    pub prosody_dim: usize,
    pub prosody_hidden: usize,
    pub qk_norm: bool,
    pub emb_dim: usize,
    pub conv_kernel: usize,
    pub coupled_refine: bool,
    pub group_size: usize,
}

/// Options controlling PnC restoration on words or text.
#[derive(Clone, Copy, Debug)]
pub struct TpncOptions {
    /// End-of-utterance flag (`Some(true)` = finished sentence, `Some(false)` / `None` = open/unspecified).
    pub is_eou: Option<bool>,
    /// Suppress final terminal punctuation (`,`, `.`, `?`, `!`, `:`) on open/unfinished text.
    pub streaming: bool,
    /// Allow an unclosed opening quote at the end of live partial text (must be `false` for committed/final output).
    pub allow_open_quotes: bool,
    /// Feed `Word.start`/`Word.end` inter-word gaps into the prosody head. Keep `false` for raw transducer
    /// emission timestamps (where single-token words have 40 ms spans followed by voiced gaps); enable only
    /// when words carry true forced-alignment acoustic boundaries.
    pub use_timestamps: bool,
    /// Trailing silence in seconds after the final word (used only when `use_timestamps` is true).
    pub trailing_silence_s: f32,
    /// Whether to emit balanced quote spans when the model has a quote head.
    pub emit_quotes: bool,
    /// Whether to suppress outer quotes wrapping the entire utterance with no framing text outside.
    pub suppress_whole_utt_quotes: bool,
}

impl Default for TpncOptions {
    fn default() -> Self {
        Self {
            is_eou: Some(true),
            streaming: false,
            allow_open_quotes: false,
            use_timestamps: false,
            trailing_silence_s: 0.0,
            emit_quotes: true,
            suppress_whole_utt_quotes: true,
        }
    }
}

// ---------------------------------------------------------------------------------------------- tokenizer

struct TrieNode {
    edge_start: u32,
    edge_end: u32,
    piece_id: u32, // u32::MAX if not a terminal piece
    score: f32,
}

/// Pure-Rust SentencePiece Unigram (Viterbi) tokenizer using a compact flat UTF-8 byte trie.
struct SpTokenizer {
    pieces: Vec<String>,
    nodes: Vec<TrieNode>,
    edges: Vec<(u8, u32)>,
    unk_id: usize,
    unk_score: f32,
    add_dummy_prefix: bool,
}

impl SpTokenizer {
    fn build(pieces: Vec<String>, scores: &[f32], types: &[u8], unk_id: usize, add_dummy_prefix: bool) -> Result<Self, &'static str> {
        let n = pieces.len();
        if n == 0 || scores.len() != n || types.len() != n || unk_id >= n {
            return Err("tpnc: invalid tokenizer vocabulary");
        }

        // Dynamic trie during construction, then compacted into flat CSR arrays.
        struct BuildNode {
            children: Vec<(u8, usize)>,
            piece_id: u32,
            score: f32,
        }
        let mut bnodes: Vec<BuildNode> = vec![BuildNode {
            children: Vec::new(),
            piece_id: u32::MAX,
            score: 0.0,
        }];
        let mut min_score = f32::INFINITY;

        for id in 0..n {
            let ptype = types[id];
            // 1 = NORMAL, 4 = USER_DEFINED
            if ptype != 1 && ptype != 4 {
                continue;
            }
            let sc = if ptype == 4 { 0.0 } else { scores[id] };
            if !sc.is_finite() {
                return Err("tpnc: non-finite tokenizer score");
            }
            if ptype == 1 && sc < min_score {
                min_score = sc;
            }
            let bytes = pieces[id].as_bytes();
            if bytes.is_empty() {
                continue;
            }
            let mut cur = 0usize;
            for &b in bytes {
                if let Some(&(_, nxt)) = bnodes[cur].children.iter().find(|&&(ch, _)| ch == b) {
                    cur = nxt;
                } else {
                    let nxt = bnodes.len();
                    bnodes[cur].children.push((b, nxt));
                    bnodes.push(BuildNode {
                        children: Vec::new(),
                        piece_id: u32::MAX,
                        score: 0.0,
                    });
                    cur = nxt;
                }
            }
            // Keep first ID on duplicate pieces (matches SentencePiece DoubleArray insertion order)
            if bnodes[cur].piece_id == u32::MAX {
                bnodes[cur].piece_id = id as u32;
                bnodes[cur].score = sc;
            }
        }

        if !min_score.is_finite() {
            min_score = -10.0;
        }
        let unk_score = min_score - 10.0;

        let total_edges: usize = bnodes.iter().map(|nd| nd.children.len()).sum();
        let mut nodes = Vec::with_capacity(bnodes.len());
        let mut edges = Vec::with_capacity(total_edges);
        for mut nd in bnodes {
            nd.children.sort_unstable_by_key(|&(b, _)| b);
            let start = edges.len() as u32;
            for (b, nxt) in nd.children {
                edges.push((b, nxt as u32));
            }
            let end = edges.len() as u32;
            nodes.push(TrieNode {
                edge_start: start,
                edge_end: end,
                piece_id: nd.piece_id,
                score: nd.score,
            });
        }

        Ok(Self {
            pieces,
            nodes,
            edges,
            unk_id,
            unk_score,
            add_dummy_prefix,
        })
    }

    /// Parse trailing `TVOC` binary section starting at `data[off..]`.
    fn from_tvoc(data: &[u8], expected_vocab: usize) -> Result<(Self, usize), &'static str> {
        if data.len() < 16 || &data[0..4] != b"TVOC" {
            return Err("tpnc: missing or invalid TVOC vocab section");
        }
        let vocab_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        let unk_id = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        let flags = u32::from_le_bytes([data[12], data[13], data[14], data[15]]);
        if vocab_size != expected_vocab || vocab_size == 0 || vocab_size > 262_144 || unk_id >= vocab_size {
            return Err("tpnc: invalid TVOC header");
        }
        let add_dummy_prefix = (flags & 1) != 0;
        let mut off = 16usize;
        let mut pieces = Vec::with_capacity(vocab_size);
        let mut scores = Vec::with_capacity(vocab_size);
        let mut types = Vec::with_capacity(vocab_size);
        for _ in 0..vocab_size {
            if off + 3 > data.len() {
                return Err("tpnc: truncated TVOC entry");
            }
            let ptype = data[off];
            let plen = u16::from_le_bytes([data[off + 1], data[off + 2]]) as usize;
            off += 3;
            let end = off.checked_add(plen).and_then(|x| x.checked_add(4)).ok_or("tpnc: TVOC offset overflow")?;
            if end > data.len() {
                return Err("tpnc: truncated TVOC piece");
            }
            let piece = core::str::from_utf8(&data[off..off + plen]).map_err(|_| "tpnc: invalid TVOC utf8")?;
            off += plen;
            let sc = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            off += 4;
            pieces.push(String::from(piece));
            scores.push(sc);
            types.push(ptype);
        }
        let tok = Self::build(pieces, &scores, &types, unk_id, add_dummy_prefix)?;
        Ok((tok, off))
    }

    /// Parse a SentencePiece `.vocab` TSV file (`piece\tscore` per line).
    fn from_vocab_tsv(tsv: &str, expected_vocab: usize) -> Result<Self, &'static str> {
        let mut pieces = Vec::with_capacity(expected_vocab);
        let mut scores = Vec::with_capacity(expected_vocab);
        let mut types = Vec::with_capacity(expected_vocab);
        let mut unk_id = None;
        for line in tsv.lines() {
            if line.is_empty() {
                continue;
            }
            let Some(tab) = line.rfind('\t') else {
                return Err("tpnc: malformed vocab TSV line");
            };
            let piece = &line[..tab];
            let sc: f32 = line[tab + 1..].trim().parse().map_err(|_| "tpnc: bad vocab TSV score")?;
            let id = pieces.len();
            let ptype = if piece == "<unk>" {
                unk_id = Some(id);
                2u8
            } else if piece == "<pad>" || piece == "<s>" || piece == "</s>" {
                3u8
            } else {
                1u8
            };
            pieces.push(String::from(piece));
            scores.push(sc);
            types.push(ptype);
        }
        if pieces.len() != expected_vocab {
            return Err("tpnc: vocab TSV size mismatch");
        }
        Self::build(pieces, &scores, &types, unk_id.unwrap_or(1), true)
    }

    #[inline]
    fn step(&self, node: usize, b: u8) -> Option<usize> {
        let nd = &self.nodes[node];
        let slice = &self.edges[nd.edge_start as usize..nd.edge_end as usize];
        if slice.len() <= 8 {
            for &(ch, nxt) in slice {
                if ch == b {
                    return Some(nxt as usize);
                }
            }
            None
        } else {
            slice.binary_search_by_key(&b, |&(ch, _)| ch).ok().map(|idx| slice[idx].1 as usize)
        }
    }

    /// Lightweight `nmt_nfkc` normalization for single lowercased words + dummy prefix `▁`.
    fn normalize_word(&self, w_low: &str) -> String {
        let mut out = String::with_capacity(w_low.len() + 4);
        if self.add_dummy_prefix {
            out.push('\u{2581}');
        }
        for ch in w_low.chars() {
            match ch {
                '\u{2026}' => out.push_str("..."), // …
                '\u{FB00}' => out.push_str("ff"),
                '\u{FB01}' => out.push_str("fi"),
                '\u{FB02}' => out.push_str("fl"),
                '\u{FB03}' => out.push_str("ffi"),
                '\u{FB04}' => out.push_str("ffl"),
                '\u{00B2}' => out.push('2'),
                '\u{00B3}' => out.push('3'),
                '\u{00B9}' => out.push('1'),
                '\u{00A0}' | '\u{200B}' | '\u{FEFF}' => {}
                c => out.push(c),
            }
        }
        out
    }

    /// Exact SentencePiece Unigram Viterbi encoding of one already-lowercased word (no spaces).
    /// Returns `(token_ids, piece_strings)` matching `spm.SentencePieceProcessor.encode(w_low)`.
    fn encode_word_raw(&self, w_low: &str) -> (Vec<usize>, Vec<String>) {
        let norm = self.normalize_word(w_low);
        if norm.is_empty() || (self.add_dummy_prefix && norm == "\u{2581}") {
            return (Vec::new(), Vec::new());
        }
        let bytes = norm.as_bytes();
        let n = bytes.len();
        const NEG_INF: f32 = -1e30;
        let mut best_score = vec![NEG_INF; n + 1];
        let mut best_prev = vec![0usize; n + 1];
        let mut best_id = vec![self.unk_id; n + 1];
        best_score[0] = 0.0;

        for (i, ch) in norm.char_indices() {
            let cur_sc = best_score[i];
            if cur_sc <= NEG_INF * 0.5 {
                continue;
            }
            let char_end = i + ch.len_utf8();
            let mut node = 0usize;
            let mut has_single = false;
            for j in i..n {
                let Some(nxt) = self.step(node, bytes[j]) else {
                    break;
                };
                node = nxt;
                let pid = self.nodes[node].piece_id;
                if pid != u32::MAX {
                    let end = j + 1;
                    if end == char_end {
                        has_single = true;
                    }
                    let cand = cur_sc + self.nodes[node].score;
                    if cand > best_score[end] {
                        best_score[end] = cand;
                        best_prev[end] = i;
                        best_id[end] = pid as usize;
                    }
                }
            }
            if !has_single {
                let cand = cur_sc + self.unk_score;
                if cand > best_score[char_end] {
                    best_score[char_end] = cand;
                    best_prev[char_end] = i;
                    best_id[char_end] = self.unk_id;
                }
            }
        }

        // Backtrack
        let mut rev: Vec<(usize, usize, usize)> = Vec::new();
        let mut pos = n;
        while pos > 0 {
            let prev = best_prev[pos];
            rev.push((best_id[pos], prev, pos));
            pos = prev;
        }
        rev.reverse();

        // Merge consecutive <unk> pieces (matches SentencePiece C++)
        let mut ids = Vec::with_capacity(rev.len());
        let mut pieces: Vec<String> = Vec::with_capacity(rev.len());
        for (pid, a, b) in rev {
            if pid == self.unk_id && ids.last() == Some(&self.unk_id) {
                if let Some(last) = pieces.last_mut() {
                    last.push_str(&norm[a..b]);
                }
            } else {
                ids.push(pid);
                if pid == self.unk_id {
                    pieces.push(String::from(&norm[a..b]));
                } else {
                    pieces.push(self.pieces[pid].clone());
                }
            }
        }
        (ids, pieces)
    }

    /// Tokenize one word (no spaces) into `(sp_ids, char_spans)` partitioning `[0, word.chars().count())`.
    /// Exact parity with `pnc_codec.word_subword_spans`.
    fn word_subword_spans(&self, word: &str) -> (Vec<usize>, Vec<(usize, usize)>) {
        let n = word.chars().count();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        let w_low = word.to_lowercase();
        let (ids, pieces) = self.encode_word_raw(&w_low);
        if ids.is_empty() {
            return (vec![self.unk_id], vec![(0, n)]);
        }

        let strip_piece = |j: usize, p: &str| -> String {
            if j == 0 {
                if let Some(rest) = p.strip_prefix('\u{2581}') {
                    return String::from(rest);
                }
            }
            p.replace('\u{2581}', "")
        };

        // Fast exact path when no <unk> and piece char lengths sum to n
        if !ids.contains(&self.unk_id) {
            let mut spans = Vec::with_capacity(ids.len());
            let mut pos = 0usize;
            let mut ok = true;
            for (j, p) in pieces.iter().enumerate() {
                let s = strip_piece(j, p);
                let end = pos + s.chars().count();
                if end > n {
                    ok = false;
                    break;
                }
                spans.push((pos, end));
                pos = end;
            }
            if ok && pos == n {
                return (ids, spans);
            }
        }

        // Exact fallback alignment for <unk> or NFKC length-change edge cases
        let w_low_chars: Vec<char> = w_low.chars().collect();
        let mut spans = Vec::with_capacity(ids.len());
        let mut pos = 0usize;
        let m = pieces.len();
        for j in 0..m {
            let pid = ids[j];
            if pid != self.unk_id {
                let s = strip_piece(j, &pieces[j]);
                let end = n.min(pos + s.chars().count());
                spans.push((pos, end));
                pos = end;
            } else {
                let mut next_pos = n;
                for k in j + 1..m {
                    if ids[k] != self.unk_id {
                        let ns: Vec<char> = pieces[k].replace('\u{2581}', "").chars().collect();
                        if !ns.is_empty() {
                            let start = if pos < n { pos + 1 } else { pos };
                            if start + ns.len() <= w_low_chars.len() {
                                for idx in start..=w_low_chars.len() - ns.len() {
                                    if w_low_chars[idx..idx + ns.len()] == ns[..] {
                                        next_pos = idx;
                                        break;
                                    }
                                }
                            }
                        }
                        break;
                    }
                }
                next_pos = next_pos.clamp(pos, n);
                spans.push((pos, next_pos));
                pos = next_pos;
            }
        }
        if spans.is_empty() {
            return (vec![self.unk_id], vec![(0, n)]);
        }
        spans[0].0 = 0;
        if let Some(last) = spans.last_mut() {
            last.1 = n;
        }
        (ids, spans)
    }
}

// ---------------------------------------------------------------------------------------------- model weights

enum EmbTable {
    Q4 {
        packed: Vec<u8>,
        scales: Vec<f32>,
        group: usize,
        dim: usize,
        vocab: usize,
    },
    Q8 {
        q: Vec<i8>,
        scales: Vec<f32>,
        dim: usize,
        vocab: usize,
    },
    F32 {
        data: Vec<f32>,
        dim: usize,
        vocab: usize,
    },
}

impl EmbTable {
    fn dim(&self) -> usize {
        match self {
            EmbTable::Q4 { dim, .. } | EmbTable::Q8 { dim, .. } | EmbTable::F32 { dim, .. } => *dim,
        }
    }

    fn row_into(&self, id: usize, out: &mut [f32]) {
        match self {
            EmbTable::Q4 { packed, scales, group, dim, vocab } => {
                let r = id.min(vocab - 1);
                let base = r * *dim;
                for c in 0..*dim {
                    let idx = base + c;
                    let byte = packed[idx >> 1];
                    let nib = if (idx & 1) == 0 { byte & 0x0f } else { byte >> 4 };
                    out[c] = (nib as i32 - 8) as f32 * scales[idx / *group];
                }
            }
            EmbTable::Q8 { q, scales, dim, vocab } => {
                let r = id.min(vocab - 1);
                let sc = scales[r];
                let row = &q[r * *dim..(r + 1) * *dim];
                for c in 0..*dim {
                    out[c] = row[c] as f32 * sc;
                }
            }
            EmbTable::F32 { data, dim, vocab } => {
                let r = id.min(vocab - 1);
                out.copy_from_slice(&data[r * *dim..(r + 1) * *dim]);
            }
        }
    }
}

struct ShiftConv3 {
    wl: Vec<f32>,
    wc: Vec<f32>,
    wr: Vec<f32>,
    b: Vec<f32>,
}

struct Layer {
    n1: Vec<f32>,
    qkv: Linear,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    wo: Linear,
    n2: Vec<f32>,
    w13: Linear,
    dw_conv: Option<ShiftConv3>,
    w2: Linear,
}

struct CoupledRefine {
    head_punct_pre: Linear,
    head_quote_pre: Option<Linear>,
    refine_fc1: Linear,
    refine_fc2: Linear,
    refine_norm: Vec<f32>,
}

/// Loaded English PnC Transformer model (`TPNC1` + `TVOC`). Read-only and thread-safe (`Send + Sync`).
pub struct Tpnc {
    pub cfg: TpncConfig,
    lang: Option<String>,
    tok: SpTokenizer,
    emb: EmbTable,
    emb_proj: Option<Linear>,
    pros_lin: Linear,
    pros_mlp1: Linear,
    pros_mlp2: Linear,
    rope_cos: Vec<f32>, // [max_len, head_dim / 2]
    rope_sin: Vec<f32>, // [max_len, head_dim / 2]
    layers: Vec<Layer>,
    norm: Vec<f32>,
    refine: Option<CoupledRefine>,
    head_punct: Linear,
    head_case: Linear,
    head_quote: Option<Linear>,
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[inline]
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[inline]
fn log1p_f32(x: f32) -> f32 {
    (1.0f64 + x.max(0.0) as f64).ln() as f32
}

// ---------------------------------------------------------------------------------------------- mini JSON parser

/// Find the byte slice of a `{...}` object value for `"key": { ... }`, respecting quoted strings and nesting.
fn find_json_object<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let needle = crate::compat::cat3("\"", key, "\":");
    let pos = find_key_outside_strings(s, &needle)?;
    let rest = s[pos + needle.len()..].trim_start();
    if !rest.starts_with('{') {
        return None;
    }
    let end = find_matching_delim(rest, b'{', b'}')?;
    Some(&rest[1..end])
}

/// Find the byte slice of a `[...]` array value for `"key": [ ... ]`, respecting quoted strings and nesting.
fn find_json_array<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let needle = crate::compat::cat3("\"", key, "\":");
    let pos = find_key_outside_strings(s, &needle)?;
    let rest = s[pos + needle.len()..].trim_start();
    if !rest.starts_with('[') {
        return None;
    }
    let end = find_matching_delim(rest, b'[', b']')?;
    Some(&rest[1..end])
}

fn find_key_outside_strings(s: &str, needle: &str) -> Option<usize> {
    let b = s.as_bytes();
    let nb = needle.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < b.len() {
        match b[i] {
            b'"' => {
                if depth <= 1 && b[i..].starts_with(nb) {
                    return Some(i);
                }
                i += 1;
                while i < b.len() {
                    if b[i] == b'\\' {
                        i += 2;
                    } else if b[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

fn find_matching_delim(s: &str, open: u8, close: u8) -> Option<usize> {
    let b = s.as_bytes();
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        match b[i] {
            b'"' => {
                i += 1;
                while i < b.len() {
                    if b[i] == b'\\' {
                        i += 2;
                    } else if b[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            c if c == open => {
                depth += 1;
                i += 1;
            }
            c if c == close => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

fn find_json_usize(s: &str, key: &str) -> Option<usize> {
    let needle = crate::compat::cat3("\"", key, "\":");
    let pos = s.find(&needle)? + needle.len();
    let rest = s[pos..].trim_start();
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<usize>().ok()
}

fn find_json_bool(s: &str, key: &str) -> Option<bool> {
    let needle = crate::compat::cat3("\"", key, "\":");
    let pos = s.find(&needle)? + needle.len();
    let rest = s[pos..].trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn find_json_str(s: &str, key: &str) -> Option<String> {
    let needle = crate::compat::cat3("\"", key, "\":");
    let pos = s.find(&needle)? + needle.len();
    let rest = s[pos..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let b = rest.as_bytes();
    let mut out = String::new();
    let mut i = 1usize;
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            match b[i + 1] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'n' => out.push('\n'),
                b't' => out.push('\t'),
                other => out.push(other as char),
            }
            i += 2;
        } else if b[i] == b'"' {
            return Some(out);
        } else {
            let ch = rest[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

enum RawDtype {
    Q4G64,
    Q8Row,
    F16,
}

struct TensorSpec {
    name: String,
    dtype: RawDtype,
    shape: Vec<usize>,
    numel: usize,
    n_packed: usize,
    n_scales: usize,
    n_bytes: usize,
}

enum RawTensor<'a> {
    Q4 {
        shape: Vec<usize>,
        packed: &'a [u8],
        scales: Vec<f32>,
    },
    Q8 {
        shape: Vec<usize>,
        q: &'a [u8],
        scales: Vec<f32>,
    },
    F32 {
        shape: Vec<usize>,
        vals: Vec<f32>,
    },
}

fn parse_tensors_header(hdr: &str) -> Option<Vec<TensorSpec>> {
    let arr = find_json_array(hdr, "tensors")?;
    let mut cur = arr;
    let mut out = Vec::new();
    while let Some(b1) = cur.find('{') {
        let sub = &cur[b1..];
        let b2 = find_matching_delim(sub, b'{', b'}')?;
        let obj = &sub[1..b2];
        let name = find_json_str(obj, "name")?;
        let dtype_s = find_json_str(obj, "dtype")?;
        let dtype = match dtype_s.as_str() {
            "q4g64" => RawDtype::Q4G64,
            "q8row" => RawDtype::Q8Row,
            "f16" => RawDtype::F16,
            _ => return None,
        };
        let shape_arr = find_json_array(obj, "shape")?;
        let mut shape = Vec::new();
        let mut numel = 1usize;
        for part in shape_arr.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let d = p.parse::<usize>().ok()?;
            shape.push(d);
            numel = numel.checked_mul(d)?;
        }
        if shape.is_empty() || numel == 0 {
            return None;
        }
        let (n_packed, n_scales, n_bytes) = match dtype {
            RawDtype::Q4G64 | RawDtype::Q8Row => (find_json_usize(obj, "n_packed")?, find_json_usize(obj, "n_scales")?, 0),
            RawDtype::F16 => (0, 0, find_json_usize(obj, "n_bytes")?),
        };
        out.push(TensorSpec {
            name,
            dtype,
            shape,
            numel,
            n_packed,
            n_scales,
            n_bytes,
        });
        cur = &sub[b2 + 1..];
    }
    Some(out)
}

fn parse_config(hdr: &str) -> Result<TpncConfig, &'static str> {
    let cfg = find_json_object(hdr, "config").ok_or("tpnc: missing config object")?;
    let group_size = find_json_usize(hdr, "group_size").unwrap_or(64);
    let vocab_size = find_json_usize(cfg, "vocab_size").ok_or("tpnc: missing vocab_size")?;
    let d_model = find_json_usize(cfg, "d_model").ok_or("tpnc: missing d_model")?;
    let n_layers = find_json_usize(cfg, "n_layers").ok_or("tpnc: missing n_layers")?;
    let n_heads = find_json_usize(cfg, "n_heads").ok_or("tpnc: missing n_heads")?;
    let d_ff = find_json_usize(cfg, "d_ff").ok_or("tpnc: missing d_ff")?;
    let num_punct = find_json_usize(cfg, "num_punct").unwrap_or(7);
    let num_case = find_json_usize(cfg, "num_case").unwrap_or(3);
    let case_mode = find_json_str(cfg, "case_mode").unwrap_or_else(|| String::from("subword3"));
    let char_case_slots = find_json_usize(cfg, "char_case_slots").unwrap_or(16);
    let use_quote_head = find_json_bool(cfg, "use_quote_head").unwrap_or(false);
    let num_quote = find_json_usize(cfg, "num_quote").unwrap_or(5);
    let max_len = find_json_usize(cfg, "max_len").unwrap_or(512);
    let prosody_dim = find_json_usize(cfg, "prosody_dim").unwrap_or(4);
    let prosody_hidden = find_json_usize(cfg, "prosody_hidden").unwrap_or(32);
    let qk_norm = find_json_bool(cfg, "qk_norm").unwrap_or(true);
    let emb_dim = find_json_usize(cfg, "emb_dim").unwrap_or(0);
    let conv_kernel = find_json_usize(cfg, "conv_kernel").unwrap_or(0);
    let coupled_refine = find_json_bool(cfg, "coupled_refine").unwrap_or(false);

    if vocab_size == 0
        || vocab_size > 262_144
        || d_model == 0
        || d_model > 4096
        || n_layers == 0
        || n_layers > 32
        || n_heads == 0
        || !d_model.is_multiple_of(n_heads)
        || !(d_model / n_heads).is_multiple_of(2)
        || d_ff == 0
        || d_ff > 16384
        || num_punct != 7
        || num_case == 0
        || char_case_slots == 0
        || (use_quote_head && num_quote != NUM_QUOTE)
        || max_len == 0
        || max_len > 4096
        || prosody_dim != 4
        || prosody_hidden == 0
        || prosody_hidden > 1024
        || group_size == 0
        || !group_size.is_multiple_of(16)
    {
        return Err("tpnc: invalid config dimensions");
    }

    Ok(TpncConfig {
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        d_ff,
        num_punct,
        num_case,
        char16: case_mode == "char16",
        char_case_slots,
        use_quote_head,
        num_quote,
        max_len,
        prosody_dim,
        prosody_hidden,
        qk_norm,
        emb_dim,
        conv_kernel,
        coupled_refine,
        group_size,
    })
}

fn decode_f16_vec(raw: &[u8]) -> Result<Vec<f32>, &'static str> {
    if !raw.len().is_multiple_of(2) {
        return Err("tpnc: odd f16 byte length");
    }
    let n = raw.len() / 2;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let v = f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
        if !v.is_finite() {
            return Err("tpnc: non-finite f16 weight");
        }
        out.push(v);
    }
    Ok(out)
}

impl Tpnc {
    /// Load a self-contained `.tpnc` binary (`TPNC1` + embedded trailing `TVOC` SentencePiece vocabulary).
    #[cold]
    pub fn from_bytes(data: &[u8]) -> Result<Tpnc, &'static str> {
        Self::parse_inner(data, None)
    }

    /// Load a bare `.tpnc` binary (without embedded `TVOC`) alongside a SentencePiece `.vocab` TSV string.
    #[cold]
    pub fn from_bytes_with_vocab(data: &[u8], vocab_tsv: &str) -> Result<Tpnc, &'static str> {
        Self::parse_inner(data, Some(vocab_tsv))
    }

    #[cold]
    fn parse_inner(data: &[u8], external_vocab_tsv: Option<&str>) -> Result<Tpnc, &'static str> {
        if data.len() < 12 || &data[0..8] != b"TPNC1\0\0\0" {
            return Err("tpnc: not a TPNC1 model");
        }
        let hlen = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        if hlen > data.len() - 12 || hlen > 4 * 1024 * 1024 {
            return Err("tpnc: truncated or oversized header");
        }
        let hdr = core::str::from_utf8(&data[12..12 + hlen]).map_err(|_| "tpnc: invalid header utf8")?;
        let cfg = parse_config(hdr)?;
        let lang = find_json_object(hdr, "meta").and_then(|m| find_json_str(m, "lang")).filter(|s| !s.is_empty());
        let specs = parse_tensors_header(hdr).ok_or("tpnc: invalid tensors header")?;
        if specs.is_empty() || specs.len() > 512 {
            return Err("tpnc: invalid tensor count");
        }

        let gs = cfg.group_size;
        let mut off = 12 + hlen;
        let mut raw_map: Vec<(String, RawTensor<'_>)> = Vec::with_capacity(specs.len());

        for sp in &specs {
            if sp.numel > 32_000_000 {
                return Err("tpnc: oversized tensor");
            }
            match sp.dtype {
                RawDtype::Q4G64 => {
                    let end = off
                        .checked_add(sp.n_packed)
                        .and_then(|x| x.checked_add(sp.n_scales))
                        .ok_or("tpnc: offset overflow")?;
                    let need_groups = sp.numel.div_ceil(gs);
                    let need_packed = (need_groups * gs).div_ceil(2);
                    if end > data.len() || sp.n_packed < need_packed || sp.n_scales != need_groups * 2 {
                        return Err("tpnc: truncated q4g64 tensor");
                    }
                    let packed = &data[off..off + sp.n_packed];
                    let scales = decode_f16_vec(&data[off + sp.n_packed..end])?;
                    off = end;
                    raw_map.push((sp.name.clone(), RawTensor::Q4 { shape: sp.shape.clone(), packed, scales }));
                }
                RawDtype::Q8Row => {
                    let end = off
                        .checked_add(sp.n_packed)
                        .and_then(|x| x.checked_add(sp.n_scales))
                        .ok_or("tpnc: offset overflow")?;
                    let rows = sp.shape[0];
                    if end > data.len() || sp.n_packed != sp.numel || sp.n_scales != rows * 2 {
                        return Err("tpnc: truncated q8row tensor");
                    }
                    let q = &data[off..off + sp.n_packed];
                    let scales = decode_f16_vec(&data[off + sp.n_packed..end])?;
                    off = end;
                    raw_map.push((sp.name.clone(), RawTensor::Q8 { shape: sp.shape.clone(), q, scales }));
                }
                RawDtype::F16 => {
                    let expect = sp.numel.checked_mul(2).ok_or("tpnc: size overflow")?;
                    let end = off.checked_add(sp.n_bytes).ok_or("tpnc: offset overflow")?;
                    if end > data.len() || sp.n_bytes != expect {
                        return Err("tpnc: truncated f16 tensor");
                    }
                    let vals = decode_f16_vec(&data[off..end])?;
                    off = end;
                    raw_map.push((sp.name.clone(), RawTensor::F32 { shape: sp.shape.clone(), vals }));
                }
            }
        }

        // Parse embedded TVOC section (or external vocab TSV when testing standalone .tpnc)
        let tok = if off < data.len() {
            let (t, used) = SpTokenizer::from_tvoc(&data[off..], cfg.vocab_size)?;
            if off + used != data.len() {
                return Err("tpnc: trailing bytes after TVOC section");
            }
            t
        } else if let Some(tsv) = external_vocab_tsv {
            SpTokenizer::from_vocab_tsv(tsv, cfg.vocab_size)?
        } else {
            return Err("tpnc: missing embedded tokenizer vocab (TVOC)");
        };

        fn take_raw<'a>(map: &mut Vec<(String, RawTensor<'a>)>, name: &str) -> Result<RawTensor<'a>, &'static str> {
            let pos = map.iter().position(|(k, _)| k == name).ok_or("tpnc: missing tensor")?;
            Ok(map.swap_remove(pos).1)
        }

        let take_vec = |map: &mut Vec<(String, RawTensor<'_>)>, name: &str, expect: usize| -> Result<Vec<f32>, &'static str> {
            let raw = take_raw(map, name)?;
            let v = match raw {
                RawTensor::F32 { vals, .. } => vals,
                RawTensor::Q4 { packed, scales, shape } => {
                    let n: usize = shape.iter().product();
                    let mut out = Vec::with_capacity(n);
                    for idx in 0..n {
                        let byte = packed[idx >> 1];
                        let nib = if (idx & 1) == 0 { byte & 0x0f } else { byte >> 4 };
                        out.push((nib as i32 - 8) as f32 * scales[idx / gs]);
                    }
                    out
                }
                RawTensor::Q8 { q, scales, shape } => {
                    let rows = shape[0];
                    let cols = q.len() / rows;
                    let mut out = Vec::with_capacity(q.len());
                    for r in 0..rows {
                        let sc = scales[r];
                        for c in 0..cols {
                            out.push(q[r * cols + c] as i8 as f32 * sc);
                        }
                    }
                    out
                }
            };
            if v.len() != expect {
                return Err("tpnc: unexpected vector tensor size");
            }
            Ok(v)
        };

        let take_linear = |map: &mut Vec<(String, RawTensor<'_>)>, name: &str, bias: bool, n: usize, k: usize| -> Result<Linear, &'static str> {
            let wname = crate::compat::cat2(name, ".weight");
            let raw = take_raw(map, &wname)?;
            let b = if bias {
                Some(take_vec(map, &crate::compat::cat2(name, ".bias"), n)?)
            } else {
                None
            };
            let w = match raw {
                RawTensor::Q4 { shape, packed, scales } => {
                    if shape.len() != 2 || shape[0] != n || shape[1] != k {
                        return Err("tpnc: unexpected linear weight shape");
                    }
                    let g_eff = gcd(k, gs);
                    if g_eff >= 16 && g_eff.is_multiple_of(16) {
                        Weight::Int(Quant::new(
                            n,
                            k,
                            g_eff,
                            true,
                            |r, c| {
                                let idx = r * k + c;
                                let byte = packed[idx >> 1];
                                let nib = if (idx & 1) == 0 { byte & 0x0f } else { byte >> 4 };
                                (nib as i8) - 8
                            },
                            |r, g| scales[(r * k + g * g_eff) / gs],
                        ))
                    } else {
                        let mut f = Vec::with_capacity(n * k);
                        for idx in 0..n * k {
                            let byte = packed[idx >> 1];
                            let nib = if (idx & 1) == 0 { byte & 0x0f } else { byte >> 4 };
                            f.push((nib as i32 - 8) as f32 * scales[idx / gs]);
                        }
                        Weight::F32(Packed::from_rows(&f, n, k))
                    }
                }
                RawTensor::Q8 { shape, q, scales } => {
                    if shape.len() != 2 || shape[0] != n || shape[1] != k {
                        return Err("tpnc: unexpected linear weight shape");
                    }
                    Weight::I8(QuantF::new(n, k, |r, c| q[r * k + c] as i8, |r| scales[r]))
                }
                RawTensor::F32 { shape, vals } => {
                    if shape.len() != 2 || shape[0] != n || shape[1] != k {
                        return Err("tpnc: unexpected linear weight shape");
                    }
                    Weight::F32(Packed::from_rows(&vals, n, k))
                }
            };
            Ok(Linear { w, b })
        };

        let emb_w = if cfg.emb_dim > 0 { cfg.emb_dim } else { cfg.d_model };
        let emb = match take_raw(&mut raw_map, "emb.weight")? {
            RawTensor::Q4 { shape, packed, scales } => {
                if shape != [cfg.vocab_size, emb_w] {
                    return Err("tpnc: unexpected emb.weight shape");
                }
                EmbTable::Q4 {
                    packed: packed.to_vec(),
                    scales,
                    group: gs,
                    dim: emb_w,
                    vocab: cfg.vocab_size,
                }
            }
            RawTensor::Q8 { shape, q, scales } => {
                if shape != [cfg.vocab_size, emb_w] {
                    return Err("tpnc: unexpected emb.weight shape");
                }
                EmbTable::Q8 {
                    q: q.iter().map(|&b| b as i8).collect(),
                    scales,
                    dim: emb_w,
                    vocab: cfg.vocab_size,
                }
            }
            RawTensor::F32 { shape, vals } => {
                if shape != [cfg.vocab_size, emb_w] {
                    return Err("tpnc: unexpected emb.weight shape");
                }
                EmbTable::F32 {
                    data: vals,
                    dim: emb_w,
                    vocab: cfg.vocab_size,
                }
            }
        };

        let emb_proj = if cfg.emb_dim > 0 {
            Some(take_linear(&mut raw_map, "emb_proj", false, cfg.d_model, cfg.emb_dim)?)
        } else {
            None
        };

        let pros_lin = take_linear(&mut raw_map, "pros_lin", false, cfg.d_model, cfg.prosody_dim)?;
        let pros_mlp1 = take_linear(&mut raw_map, "pros_mlp1", false, cfg.prosody_hidden, cfg.prosody_dim)?;
        let pros_mlp2 = take_linear(&mut raw_map, "pros_mlp2", false, cfg.d_model, cfg.prosody_hidden)?;

        let head_dim = cfg.d_model / cfg.n_heads;
        let half = head_dim / 2;
        let mut rope_cos = Vec::with_capacity(cfg.max_len * half);
        let mut rope_sin = Vec::with_capacity(cfg.max_len * half);
        let mut inv_freq = Vec::with_capacity(half);
        for k in 0..half {
            inv_freq.push(1.0f64 / 10000.0f64.powf((2 * k) as f64 / head_dim as f64));
        }
        for pos in 0..cfg.max_len {
            let pf = pos as f64;
            for &inv in &inv_freq {
                let ang = pf * inv;
                rope_cos.push(ang.cos() as f32);
                rope_sin.push(ang.sin() as f32);
            }
        }

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = crate::compat::cat_idx("layers.", l, "");
            let n1 = take_vec(&mut raw_map, &crate::compat::cat2(&p, ".n1.weight"), cfg.d_model)?;
            let qkv = take_linear(&mut raw_map, &crate::compat::cat2(&p, ".qkv"), false, 3 * cfg.d_model, cfg.d_model)?;
            let (q_norm, k_norm) = if cfg.qk_norm {
                (
                    Some(take_vec(&mut raw_map, &crate::compat::cat2(&p, ".q_norm.weight"), head_dim)?),
                    Some(take_vec(&mut raw_map, &crate::compat::cat2(&p, ".k_norm.weight"), head_dim)?),
                )
            } else {
                (None, None)
            };
            let wo = take_linear(&mut raw_map, &crate::compat::cat2(&p, ".wo"), false, cfg.d_model, cfg.d_model)?;
            let n2 = take_vec(&mut raw_map, &crate::compat::cat2(&p, ".n2.weight"), cfg.d_model)?;
            let w13 = take_linear(&mut raw_map, &crate::compat::cat2(&p, ".w13"), false, 2 * cfg.d_ff, cfg.d_model)?;
            let dw_conv = if cfg.conv_kernel > 0 {
                Some(ShiftConv3 {
                    wl: take_vec(&mut raw_map, &crate::compat::cat2(&p, ".dw_conv.wl"), cfg.d_ff)?,
                    wc: take_vec(&mut raw_map, &crate::compat::cat2(&p, ".dw_conv.wc"), cfg.d_ff)?,
                    wr: take_vec(&mut raw_map, &crate::compat::cat2(&p, ".dw_conv.wr"), cfg.d_ff)?,
                    b: take_vec(&mut raw_map, &crate::compat::cat2(&p, ".dw_conv.b"), cfg.d_ff)?,
                })
            } else {
                None
            };
            let w2 = take_linear(&mut raw_map, &crate::compat::cat2(&p, ".w2"), false, cfg.d_model, cfg.d_ff)?;
            layers.push(Layer {
                n1,
                qkv,
                q_norm,
                k_norm,
                wo,
                n2,
                w13,
                dw_conv,
                w2,
            });
        }

        let norm = take_vec(&mut raw_map, "norm.weight", cfg.d_model)?;
        let refine = if cfg.coupled_refine {
            let head_punct_pre = take_linear(&mut raw_map, "head_punct_pre", true, cfg.num_punct, cfg.d_model)?;
            let head_quote_pre = if cfg.use_quote_head {
                Some(take_linear(&mut raw_map, "head_quote_pre", true, cfg.num_quote, cfg.d_model)?)
            } else {
                None
            };
            let c_per = cfg.num_punct + if cfg.use_quote_head { cfg.num_quote } else { 0 };
            let refine_fc1 = take_linear(&mut raw_map, "refine_fc1", true, cfg.d_model, cfg.d_model + 3 * c_per)?;
            let refine_fc2 = take_linear(&mut raw_map, "refine_fc2", false, cfg.d_model, cfg.d_model)?;
            let refine_norm = take_vec(&mut raw_map, "refine_norm.weight", cfg.d_model)?;
            Some(CoupledRefine {
                head_punct_pre,
                head_quote_pre,
                refine_fc1,
                refine_fc2,
                refine_norm,
            })
        } else {
            None
        };

        let head_punct = take_linear(&mut raw_map, "head_punct", true, cfg.num_punct, cfg.d_model)?;
        let case_out = if cfg.char16 { cfg.char_case_slots } else { cfg.num_case };
        let head_case = take_linear(&mut raw_map, "head_case", true, case_out, cfg.d_model)?;
        let head_quote = if cfg.use_quote_head {
            Some(take_linear(&mut raw_map, "head_quote", true, cfg.num_quote, cfg.d_model)?)
        } else {
            None
        };

        Ok(Tpnc {
            cfg,
            lang,
            tok,
            emb,
            emb_proj,
            pros_lin,
            pros_mlp1,
            pros_mlp2,
            rope_cos,
            rope_sin,
            layers,
            norm,
            refine,
            head_punct,
            head_case,
            head_quote,
        })
    }

    /// Whether this PnC model applies to the given language code (e.g. `"en"`, `"en_gb"`, `"en-US"`).
    /// When no language restriction is stored in metadata, returns `true` for all languages of the `.tzf`.
    pub fn applies_to(&self, lang_code: &str) -> bool {
        match self.lang.as_deref() {
            None => true,
            Some(l) => {
                let base = lang_code.split(['-', '_']).next().unwrap_or("");
                l.eq_ignore_ascii_case(base) || l.eq_ignore_ascii_case(lang_code)
            }
        }
    }

    /// Tokenize a single word into `(subword_ids, char_spans)` (useful for testing tokenizer parity).
    pub fn tokenize_word(&self, word: &str) -> (Vec<usize>, Vec<(usize, usize)>) {
        self.tok.word_subword_spans(word)
    }

    /// Run the `PnCTransformer` forward pass for `sub_ids` (`T`) and `prosody` (`T x 4`).
    /// Returns `(punct_logits [T * num_punct], case_logits [T * case_out], quote_logits Option<[T * num_quote]>)`.
    fn forward(&self, sub_ids: &[usize], prosody: &[[f32; 4]]) -> (Vec<f32>, Vec<f32>, Option<Vec<f32>>) {
        let t = sub_ids.len();
        let d = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let dh = d / h;
        let half = dh / 2;
        let d_ff = self.cfg.d_ff;

        // 1. Token embeddings + optional factorized projection
        let emb_w = self.emb.dim();
        let mut e = vec![0.0f32; t * emb_w];
        for (i, &id) in sub_ids.iter().enumerate() {
            self.emb.row_into(id, &mut e[i * emb_w..(i + 1) * emb_w]);
        }
        let mut x = match &self.emb_proj {
            Some(proj) => proj.apply(&e, t),
            None => e,
        };

        // 2. Bias-free 4D prosody channel (exact 0.0 when all prosody inputs are 0.0)
        let has_pros = prosody.iter().any(|p| p[0] != 0.0 || p[1] != 0.0 || p[2] != 0.0 || p[3] != 0.0);
        if has_pros {
            let mut pf = Vec::with_capacity(t * 4);
            for p in prosody {
                pf.extend_from_slice(p);
            }
            let p1 = self.pros_lin.apply(&pf, t);
            let mut ph = self.pros_mlp1.apply(&pf, t);
            silu_inplace(&mut ph);
            let p2 = self.pros_mlp2.apply(&ph, t);
            for i in 0..x.len() {
                x[i] += p1[i] + p2[i];
            }
        }

        // Scratch buffers reused across all layers
        let mut u = vec![0.0f32; t * d];
        let mut qh = vec![0.0f32; t * dh];
        let mut kh = vec![0.0f32; t * dh];
        let mut attn_out = vec![0.0f32; t * d];
        let mut scores = vec![0.0f32; t];
        let mut ff_mid = vec![0.0f32; t * d_ff];
        let inv_sqrt_dh = 1.0 / (dh as f32).sqrt();

        // 3. Transformer blocks
        for blk in &self.layers {
            rms_norm_rows(&x, t, d, &blk.n1, &mut u);
            let qkv = blk.qkv.apply(&u, t);

            attn_out.fill(0.0);
            for head in 0..h {
                let ho = head * dh;
                // Extract Q_h and K_h, apply optional QK RMSNorm + interleaved RoPE
                for pos in 0..t {
                    let q_src = &qkv[pos * 3 * d + ho..pos * 3 * d + ho + dh];
                    let k_src = &qkv[pos * 3 * d + d + ho..pos * 3 * d + d + ho + dh];
                    let q_dst = &mut qh[pos * dh..(pos + 1) * dh];
                    let k_dst = &mut kh[pos * dh..(pos + 1) * dh];
                    if let Some(ref qw) = blk.q_norm {
                        rms_norm_row(q_src, qw, q_dst);
                    } else {
                        q_dst.copy_from_slice(q_src);
                    }
                    if let Some(ref kw) = blk.k_norm {
                        rms_norm_row(k_src, kw, k_dst);
                    } else {
                        k_dst.copy_from_slice(k_src);
                    }
                    if pos < self.cfg.max_len {
                        let cos = &self.rope_cos[pos * half..(pos + 1) * half];
                        let sin = &self.rope_sin[pos * half..(pos + 1) * half];
                        apply_rope_interleaved(q_dst, cos, sin);
                        apply_rope_interleaved(k_dst, cos, sin);
                    } else {
                        apply_rope_dynamic(q_dst, pos, dh);
                        apply_rope_dynamic(k_dst, pos, dh);
                    }
                }

                // Bidirectional scaled dot-product attention
                kernels::vector(#[inline(always)] || {
                    for i in 0..t {
                        let qi = &qh[i * dh..(i + 1) * dh];
                        for j in 0..t {
                            let kj = &kh[j * dh..(j + 1) * dh];
                            let mut dot = 0.0f32;
                            for c in 0..dh {
                                dot += qi[c] * kj[c];
                            }
                            scores[j] = dot * inv_sqrt_dh;
                        }
                        kernels::softmax_inplace(&mut scores);
                        let dst = &mut attn_out[i * d + ho..i * d + ho + dh];
                        for j in 0..t {
                            let w = scores[j];
                            let vj = &qkv[j * 3 * d + 2 * d + ho..j * 3 * d + 2 * d + ho + dh];
                            for c in 0..dh {
                                dst[c] += w * vj[c];
                            }
                        }
                    }
                });
            }

            let o = blk.wo.apply(&attn_out, t);
            for i in 0..x.len() {
                x[i] += o[i];
            }

            // Pre-norm + SwiGLU (+ optional ShiftConv3)
            rms_norm_rows(&x, t, d, &blk.n2, &mut u);
            let gv = blk.w13.apply(&u, t);
            if let Some(ref conv) = blk.dw_conv {
                kernels::vector(#[inline(always)] || {
                    for pos in 0..t {
                        let g = &gv[pos * 2 * d_ff..pos * 2 * d_ff + d_ff];
                        let cur = &gv[pos * 2 * d_ff + d_ff..(pos + 1) * 2 * d_ff];
                        let dst = &mut ff_mid[pos * d_ff..(pos + 1) * d_ff];
                        if pos > 0 && pos + 1 < t {
                            let prev = &gv[(pos - 1) * 2 * d_ff + d_ff..pos * 2 * d_ff];
                            let next = &gv[(pos + 1) * 2 * d_ff + d_ff..(pos + 2) * 2 * d_ff];
                            for c in 0..d_ff {
                                let v = cur[c] + prev[c] * conv.wl[c] + cur[c] * conv.wc[c] + next[c] * conv.wr[c] + conv.b[c];
                                let gc = g[c];
                                dst[c] = (gc * kernels::sigmoid(gc)) * v;
                            }
                        } else if pos > 0 {
                            let prev = &gv[(pos - 1) * 2 * d_ff + d_ff..pos * 2 * d_ff];
                            for c in 0..d_ff {
                                let v = cur[c] + prev[c] * conv.wl[c] + cur[c] * conv.wc[c] + conv.b[c];
                                let gc = g[c];
                                dst[c] = (gc * kernels::sigmoid(gc)) * v;
                            }
                        } else if pos + 1 < t {
                            let next = &gv[(pos + 1) * 2 * d_ff + d_ff..(pos + 2) * 2 * d_ff];
                            for c in 0..d_ff {
                                let v = cur[c] + cur[c] * conv.wc[c] + next[c] * conv.wr[c] + conv.b[c];
                                let gc = g[c];
                                dst[c] = (gc * kernels::sigmoid(gc)) * v;
                            }
                        } else {
                            for c in 0..d_ff {
                                let v = cur[c] + cur[c] * conv.wc[c] + conv.b[c];
                                let gc = g[c];
                                dst[c] = (gc * kernels::sigmoid(gc)) * v;
                            }
                        }
                    }
                });
            } else {
                kernels::vector(#[inline(always)] || {
                    for pos in 0..t {
                        let g = &gv[pos * 2 * d_ff..pos * 2 * d_ff + d_ff];
                        let v = &gv[pos * 2 * d_ff + d_ff..(pos + 1) * 2 * d_ff];
                        let dst = &mut ff_mid[pos * d_ff..(pos + 1) * d_ff];
                        for c in 0..d_ff {
                            let gc = g[c];
                            dst[c] = (gc * kernels::sigmoid(gc)) * v[c];
                        }
                    }
                });
            }
            let o2 = blk.w2.apply(&ff_mid, t);
            for i in 0..x.len() {
                x[i] += o2[i];
            }
        }

        // 4. Final RMSNorm
        rms_norm_rows(&x, t, d, &self.norm, &mut u);
        x.copy_from_slice(&u);

        // 5. Optional Coupled Refinement Head (v5)
        if let Some(ref rf) = self.refine {
            let np = self.cfg.num_punct;
            let nq = if rf.head_quote_pre.is_some() { self.cfg.num_quote } else { 0 };
            let c_per = np + nq;
            let mut p0 = rf.head_punct_pre.apply(&x, t);
            for pos in 0..t {
                kernels::softmax_inplace(&mut p0[pos * np..(pos + 1) * np]);
            }
            let mut q0 = rf.head_quote_pre.as_ref().map(|hq| hq.apply(&x, t));
            if let Some(ref mut q0v) = q0 {
                for pos in 0..t {
                    kernels::softmax_inplace(&mut q0v[pos * nq..(pos + 1) * nq]);
                }
            }
            let mut pq = vec![0.0f32; t * c_per];
            for pos in 0..t {
                pq[pos * c_per..pos * c_per + np].copy_from_slice(&p0[pos * np..(pos + 1) * np]);
                if let Some(ref q0v) = q0 {
                    pq[pos * c_per + np..(pos + 1) * c_per].copy_from_slice(&q0v[pos * nq..(pos + 1) * nq]);
                }
            }
            let cat_dim = d + 3 * c_per;
            let mut cat_in = vec![0.0f32; t * cat_dim];
            for pos in 0..t {
                let row = &mut cat_in[pos * cat_dim..(pos + 1) * cat_dim];
                row[0..d].copy_from_slice(&x[pos * d..(pos + 1) * d]);
                row[d..d + c_per].copy_from_slice(&pq[pos * c_per..(pos + 1) * c_per]);
                if pos > 0 {
                    row[d + c_per..d + 2 * c_per].copy_from_slice(&pq[(pos - 1) * c_per..pos * c_per]);
                }
                if pos + 1 < t {
                    row[d + 2 * c_per..d + 3 * c_per].copy_from_slice(&pq[(pos + 1) * c_per..(pos + 2) * c_per]);
                }
            }
            let mut h1 = rf.refine_fc1.apply(&cat_in, t);
            silu_inplace(&mut h1);
            let h2 = rf.refine_fc2.apply(&h1, t);
            for i in 0..x.len() {
                x[i] += h2[i];
            }
            rms_norm_rows(&x, t, d, &rf.refine_norm, &mut u);
            x.copy_from_slice(&u);
        }

        // 6. Final output heads
        let lp = self.head_punct.apply(&x, t);
        let lc = self.head_case.apply(&x, t);
        let lq = self.head_quote.as_ref().map(|hq| hq.apply(&x, t));
        (lp, lc, lq)
    }

    /// Update `words` in-place with restored punctuation, capitalization, and balanced quotes,
    /// preserving `words.len()`, `word.start`, `word.end`, and `word.join` 1:1.
    pub fn apply_words(&self, words: &mut [Word]) {
        self.apply_words_with_options(words, TpncOptions::default());
    }

    /// Update `words` in-place with explicit [`TpncOptions`], preserving `start`, `end`, `join` 1:1.
    pub fn apply_words_with_options(&self, words: &mut [Word], opts: TpncOptions) {
        // Collect indices of non-empty, non-newline words so layout tokens stay untouched.
        let mut active_idx: Vec<usize> = Vec::with_capacity(words.len());
        let mut clean_words: Vec<String> = Vec::with_capacity(words.len());
        let mut anchors: Vec<&'static str> = Vec::with_capacity(words.len());

        let mut folded_empty_idx: Vec<usize> = Vec::new();
        for (i, w) in words.iter().enumerate() {
            if w.text.is_empty() || w.text == "\n" || w.text == "\n\n" {
                continue;
            }
            let (core, qe) = peel_acoustic_qe(&w.text);
            if core.is_empty() {
                // Standalone '?'/'!' word: fold anchor onto previous active word and clear duplicate token
                if !qe.is_empty() {
                    if let Some(prev_a) = anchors.last_mut() {
                        *prev_a = merge_qe(*prev_a, qe);
                        folded_empty_idx.push(i);
                    }
                }
                continue;
            }
            active_idx.push(i);
            clean_words.push(String::from(core));
            anchors.push(qe);
        }

        let n = active_idx.len();
        if n == 0 {
            return;
        }

        // Compute prosody from real word timestamps only when explicitly requested (true forced-alignment
        // boundaries); otherwise use clean pure-text + EOU prosody so TDT emission gaps do not cause false splits.
        let has_timestamps = opts.use_timestamps && active_idx.iter().any(|&i| words[i].end > words[i].start);
        let timings = if has_timestamps {
            let is_eou = opts.is_eou == Some(true);
            let mut tm = Vec::with_capacity(n);
            for k in 0..n {
                let wi = active_idx[k];
                let s_i = words[wi].start;
                let e_i = words[wi].end;
                let wd = (e_i - s_i).max(0.04);
                let pb = if k > 0 {
                    (s_i - words[active_idx[k - 1]].end).max(0.0)
                } else {
                    0.0
                };
                let pa = if k + 1 < n {
                    (words[active_idx[k + 1]].start - e_i).max(0.0)
                } else {
                    opts.trailing_silence_s.max(if is_eou { 0.8 } else { 0.0 })
                };
                let ef = if is_eou && k == n - 1 { 1.0 } else { 0.0 };
                tm.push([pb, pa, wd, ef]);
            }
            Some(tm)
        } else {
            default_pure_text_timings(n, opts.is_eou, opts.streaming)
        };

        let restored = self.restore_clean_words(&clean_words, &anchors, timings.as_deref(), opts, true);
        for (k, &orig_i) in active_idx.iter().enumerate() {
            words[orig_i].text = restored[k].clone();
        }
        for orig_i in folded_empty_idx {
            words[orig_i].text.clear();
        }
    }

    /// Restore PnC on a raw whitespace-separated string (exact API parity with `apply_pnc.py`).
    pub fn restore_text(&self, text: &str, opts: TpncOptions) -> String {
        let raw_words: Vec<&str> = text.split_whitespace().collect();
        if raw_words.is_empty() {
            return String::new();
        }
        let mut clean_words: Vec<String> = Vec::with_capacity(raw_words.len());
        let mut anchors: Vec<&'static str> = Vec::with_capacity(raw_words.len());
        for w in raw_words {
            let (core, qe) = peel_acoustic_qe(w);
            if core.is_empty() {
                if !qe.is_empty() {
                    if let Some(prev_a) = anchors.last_mut() {
                        *prev_a = merge_qe(*prev_a, qe);
                    }
                }
                continue;
            }
            clean_words.push(String::from(core));
            anchors.push(qe);
        }
        if clean_words.is_empty() {
            return String::new();
        }
        let timings = default_pure_text_timings(clean_words.len(), opts.is_eou, opts.streaming);
        let out_words = self.restore_clean_words(&clean_words, &anchors, timings.as_deref(), opts, false);
        out_words.join(" ")
    }

    /// Restore PnC on raw words with explicit `(start_s, end_s)` word timestamps.
    pub fn restore_with_timestamps(&self, words: &[&str], timestamps: &[(f32, f32)], opts: TpncOptions) -> String {
        let n = words.len().min(timestamps.len());
        if n == 0 {
            return String::new();
        }
        let mut clean_words = Vec::with_capacity(n);
        let mut anchors = Vec::with_capacity(n);
        let mut kept_ts = Vec::with_capacity(n);

        for i in 0..n {
            let (core, qe) = peel_acoustic_qe(words[i]);
            if core.is_empty() {
                if !qe.is_empty() {
                    if let Some(prev_a) = anchors.last_mut() {
                        *prev_a = merge_qe(*prev_a, qe);
                    }
                }
                continue;
            }
            clean_words.push(String::from(core));
            anchors.push(qe);
            kept_ts.push(timestamps[i]);
        }
        let m = clean_words.len();
        if m == 0 {
            return String::new();
        }
        let is_eou = opts.is_eou == Some(true);
        let mut timings = Vec::with_capacity(m);
        for i in 0..m {
            let (s_i, e_i) = kept_ts[i];
            let wd = (e_i - s_i).max(0.04);
            let pb = if i > 0 { (s_i - kept_ts[i - 1].1).max(0.0) } else { 0.0 };
            let pa = if i + 1 < m {
                (kept_ts[i + 1].0 - e_i).max(0.0)
            } else {
                opts.trailing_silence_s.max(if is_eou { 0.8 } else { 0.0 })
            };
            let ef = if is_eou && i == m - 1 { 1.0 } else { 0.0 };
            timings.push([pb, pa, wd, ef]);
        }
        let out_words = self.restore_clean_words(&clean_words, &anchors, Some(&timings), opts, false);
        out_words.join(" ")
    }

    /// Core chunked inference & reconstruction over clean words.
    /// When `one_to_one == true`, `out.len() == clean_words.len()` (em-dash is kept attached as `"word —"`).
    /// When `one_to_one == false`, em-dash is emitted as a separate `"—"` token (joining with `" "` gives identical text).
    fn restore_clean_words(
        &self,
        clean_words: &[String],
        anchors: &[&'static str],
        timings: Option<&[[f32; 4]]>,
        opts: TpncOptions,
        one_to_one: bool,
    ) -> Vec<String> {
        let n = clean_words.len();
        let max_sw = DEFAULT_MAX_SUBWORDS.min(self.cfg.max_len);
        let mut all_out: Vec<String> = Vec::with_capacity(n);
        let mut start_w = 0usize;
        let mut cap_first = false;

        while start_w < n {
            let mut sub_ids: Vec<usize> = Vec::new();
            let mut pros: Vec<[f32; 4]> = Vec::new();
            let mut w_slices: Vec<(usize, usize)> = Vec::new();
            let mut w_spans: Vec<Vec<(usize, usize)>> = Vec::new();

            for wi in start_w..n {
                let (ids, spans) = self.tok.word_subword_spans(&clean_words[wi]);
                if sub_ids.len() + ids.len() > max_sw && wi > start_w {
                    break;
                }
                // Guard against a single pathologically long word exceeding cfg.max_len
                let take_m = ids.len().min(self.cfg.max_len.saturating_sub(sub_ids.len()));
                if take_m == 0 {
                    break;
                }
                let s0 = sub_ids.len();
                sub_ids.extend_from_slice(&ids[..take_m]);
                let s1 = sub_ids.len();
                let mut sp_adj = spans[..take_m].to_vec();
                if take_m < ids.len() {
                    if let Some(last) = sp_adj.last_mut() {
                        last.1 = clean_words[wi].chars().count();
                    }
                }
                w_slices.push((s0, s1));
                w_spans.push(sp_adj);

                if let Some(tm) = timings {
                    let [pb, pa, wd, ef] = tm[wi];
                    let l_pb = log1p_f32(pb);
                    let l_pa = log1p_f32(pa);
                    let l_wd = log1p_f32(wd);
                    for j in 0..take_m {
                        pros.push([
                            if j == 0 { l_pb } else { 0.0 },
                            if j == take_m - 1 { l_pa } else { 0.0 },
                            l_wd,
                            if j == take_m - 1 { ef } else { 0.0 },
                        ]);
                    }
                } else {
                    for _ in 0..take_m {
                        pros.push([0.0; 4]);
                    }
                }
            }

            let chunk_n = w_slices.len();
            if chunk_n == 0 || sub_ids.is_empty() {
                for wi in start_w..n {
                    all_out.push(crate::compat::cat2(&clean_words[wi], anchors[wi]));
                }
                break;
            }

            let (lp, lc, lq) = self.forward(&sub_ids, &pros);
            let np = self.cfg.num_punct;
            let t = sub_ids.len();
            let mut pp = Vec::with_capacity(t);
            for pos in 0..t {
                pp.push(argmax(&lp[pos * np..(pos + 1) * np]));
            }

            let open_stream = opts.streaming && opts.is_eou != Some(true);
            let allow_open_q = opts.allow_open_quotes && open_stream;
            let wq = if opts.emit_quotes && self.cfg.use_quote_head {
                lq.as_ref().map(|lqv| {
                    let nq = self.cfg.num_quote;
                    let mut w_logits = Vec::with_capacity(chunk_n);
                    for &(_, s1) in &w_slices {
                        let base = (s1 - 1) * nq;
                        w_logits.push([lqv[base], lqv[base + 1], lqv[base + 2], lqv[base + 3], lqv[base + 4]]);
                    }
                    viterbi_quote_decode(&w_logits, allow_open_q, opts.suppress_whole_utt_quotes)
                })
            } else {
                None
            };

            let case_stride = if self.cfg.char16 { self.cfg.char_case_slots } else { self.cfg.num_case };
            let mut prev_punct_id = 0usize;
            let mut prev_had_aq = cap_first;

            for local_i in 0..chunk_n {
                let wi = start_w + local_i;
                let chars: Vec<char> = clean_words[wi].chars().collect();
                let (s0, s1) = w_slices[local_i];
                let mut cased = String::with_capacity(clean_words[wi].len());
                if self.cfg.char16 {
                    let mut char_logits = vec![0.0f32; chars.len()];
                    for (j, &(c0, c1)) in w_spans[local_i].iter().enumerate() {
                        let lo = c0.min(chars.len());
                        let hi = c1.min(chars.len());
                        let logits = &lc[(s0 + j) * case_stride..(s0 + j + 1) * case_stride];
                        if !logits.is_empty() {
                            let limit = logits.len() - 1;
                            for (k, ci) in (lo..hi).enumerate() {
                                char_logits[ci] = logits[k.min(limit)];
                            }
                        }
                    }
                    apply_char_case_word_map(&chars, &char_logits, &mut cased);
                } else {
                    for (j, &(c0, c1)) in w_spans[local_i].iter().enumerate() {
                        let seg = &chars[c0.min(chars.len())..c1.min(chars.len())];
                        let logits = &lc[(s0 + j) * case_stride..(s0 + j + 1) * case_stride];
                        let cid = argmax(logits);
                        apply_subword_case_span(seg, cid, &mut cased);
                    }
                }
                if prev_had_aq {
                    cased = capitalize_first_alpha(&cased);
                }

                let aq = anchors[wi];
                let (p, eff_pid) = if !aq.is_empty() {
                    (aq, if aq.contains('?') { 3usize } else { 4usize })
                } else {
                    let mut pid = pp[s1 - 1];
                    if local_i == chunk_n - 1 {
                        if pid == 6 {
                            pid = 0;
                        } else if open_stream && (1..=5).contains(&pid) {
                            pid = 0;
                        }
                    }
                    (PUNCT_LABELS[pid], pid)
                };

                let qid = wq.as_ref().map_or(Q_O, |v| v[local_i]);
                let open_q = matches!(qid, Q_B | Q_S);
                let close_q = matches!(qid, Q_E | Q_S);

                let mut tok = String::with_capacity(cased.len() + 6);
                if open_q {
                    tok.push('"');
                }
                tok.push_str(&cased);

                if p == "—" {
                    if close_q {
                        tok.push('"');
                    }
                    if one_to_one {
                        tok.push_str(" —");
                        all_out.push(tok);
                    } else {
                        all_out.push(tok);
                        all_out.push(String::from("—"));
                    }
                } else if !p.is_empty() {
                    let p_add = if cased.ends_with(p) { "" } else { p };
                    if close_q {
                        if p == ":" {
                            tok.push('"');
                            tok.push_str(p_add);
                        } else if p == "," || p == "." {
                            tok.push_str(p_add);
                            tok.push('"');
                        } else if qid == Q_E || prev_punct_id == 1 || prev_punct_id == 5 {
                            tok.push_str(p_add);
                            tok.push('"');
                        } else {
                            tok.push('"');
                            tok.push_str(p_add);
                        }
                    } else {
                        tok.push_str(p_add);
                    }
                    all_out.push(tok);
                } else {
                    if close_q {
                        tok.push('"');
                    }
                    all_out.push(tok);
                }

                prev_punct_id = eff_pid;
                prev_had_aq = !aq.is_empty();
            }

            cap_first = !anchors[start_w + chunk_n - 1].is_empty();
            start_w += chunk_n;
        }
        all_out
    }
}

// ---------------------------------------------------------------------------------------------- math & codec helpers

fn default_pure_text_timings(n: usize, is_eou: Option<bool>, streaming: bool) -> Option<Vec<[f32; 4]>> {
    if streaming && is_eou != Some(true) {
        Some(vec![[0.0, 0.0, 0.25, 0.0]; n])
    } else if is_eou == Some(true) {
        let mut tm = vec![[0.0, 0.0, 0.0, 0.0]; n];
        if let Some(last) = tm.last_mut() {
            last[3] = 1.0;
        }
        Some(tm)
    } else {
        None
    }
}

#[inline]
fn argmax(v: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &val) in v.iter().enumerate() {
        if val > best_v {
            best_v = val;
            best_i = i;
        }
    }
    best_i
}

#[inline]
fn silu_inplace(x: &mut [f32]) {
    kernels::map(x, |v| v * kernels::sigmoid(v));
}

#[inline]
fn rms_norm_row(x: &[f32], w: &[f32], out: &mut [f32]) {
    let d = x.len();
    let ss = kernels::sum_sq(x);
    let scale = 1.0 / (ss / d as f32 + 1e-6).sqrt();
    for i in 0..d {
        out[i] = x[i] * scale * w[i];
    }
}

fn rms_norm_rows(x: &[f32], t: usize, d: usize, w: &[f32], out: &mut [f32]) {
    for i in 0..t {
        rms_norm_row(&x[i * d..(i + 1) * d], w, &mut out[i * d..(i + 1) * d]);
    }
}

#[inline]
fn apply_rope_interleaved(v: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for k in 0..half {
        let x1 = v[2 * k];
        let x2 = v[2 * k + 1];
        let c = cos[k];
        let s = sin[k];
        v[2 * k] = x1 * c - x2 * s;
        v[2 * k + 1] = x1 * s + x2 * c;
    }
}

fn apply_rope_dynamic(v: &mut [f32], pos: usize, head_dim: usize) {
    let half = head_dim / 2;
    let pf = pos as f64;
    for k in 0..half {
        let inv = 1.0f64 / 10000.0f64.powf((2 * k) as f64 / head_dim as f64);
        let ang = pf * inv;
        let c = ang.cos() as f32;
        let s = ang.sin() as f32;
        let x1 = v[2 * k];
        let x2 = v[2 * k + 1];
        v[2 * k] = x1 * c - x2 * s;
        v[2 * k + 1] = x1 * s + x2 * c;
    }
}

fn canon_qe(has_q: bool, has_e: bool) -> &'static str {
    if has_q && has_e {
        "?!"
    } else if has_q {
        "?"
    } else if has_e {
        "!"
    } else {
        ""
    }
}

fn merge_qe(a: &str, b: &str) -> &'static str {
    let has_q = a.contains('?') || b.contains('?');
    let has_e = a.contains('!') || b.contains('!');
    canon_qe(has_q, has_e)
}

/// Peel trailing `?`/`!` intonation anchors off a raw word (matching `apply_pnc.extract_acoustic_qe`).
fn peel_acoustic_qe(w: &str) -> (&str, &'static str) {
    let trimmed = w.trim_end_matches(['?', '!']);
    let trail = &w[trimmed.len()..];
    let qe = if trail.is_empty() {
        ""
    } else {
        canon_qe(trail.contains('?'), trail.contains('!'))
    };
    let core = trimmed.trim_start_matches(['?', '!']);
    (core, qe)
}

/// Log-likelihood prior penalty (`nats`) required for a plain alphabetic word (no `-`/`'`) to emit
/// non-canonical mixed case instead of snapping to the highest-likelihood canonical pattern
/// (`lower`, `Title`, `UPPER`, or plural acronym `UPPER + 's'`). Eliminates borderline per-character
/// sigmoid chimeras (e.g. `oK`, `bA`, `DIy`, `PiN`, `GoV`, `aKa`) while preserving confident mixed case
/// (`pH`, `PhD`, `iOS`, `iPhone`, `eBay`, `macOS`, `GitHub`, `OpenAI`, `NGOs`, `DLCs`).
const MIXED_CASE_PRIOR: f32 = 0.65;

fn apply_char_case_word_map(chars: &[char], char_logits: &[f32], out: &mut String) {
    if chars.is_empty() {
        return;
    }
    let has_sep = chars.iter().any(|&c| matches!(c, '-' | '\'' | '’'));
    let alpha_idx: Vec<usize> = chars.iter().enumerate().filter_map(|(i, c)| c.is_alphabetic().then_some(i)).collect();
    let m = alpha_idx.len();
    let mut bits: Vec<bool> = alpha_idx.iter().map(|&i| char_logits[i] > 0.0).collect();

    if m >= 2 && !has_sep {
        let is_lower = bits.iter().all(|&b| !b);
        let is_upper = bits.iter().all(|&b| b);
        let is_title = bits[0] && bits[1..].iter().all(|&b| !b);
        let ends_s = chars[alpha_idx[m - 1]].eq_ignore_ascii_case(&'s');
        let is_plural_acr = m >= 3 && ends_s && bits[..m - 1].iter().all(|&b| b) && !bits[m - 1];

        if !(is_lower || is_upper || is_title || is_plural_acr) {
            // Exact Bernoulli log-likelihood cost Delta(y*, c) = sum_{k: bits[k] != c[k]} |logit_k|
            let mut cost_lower = 0.0f32;
            let mut cost_upper = 0.0f32;
            let mut cost_title = 0.0f32;
            let mut cost_plural_acr = 0.0f32;
            for (k, &ci) in alpha_idx.iter().enumerate() {
                let mag = char_logits[ci].abs();
                let b = bits[k];
                if b {
                    cost_lower += mag;
                } else {
                    cost_upper += mag;
                }
                if b != (k == 0) {
                    cost_title += mag;
                }
                if b != (k + 1 < m) {
                    cost_plural_acr += mag;
                }
            }
            let mut best_cost = cost_lower;
            let mut best_kind = 0u8; // 0=lower, 1=Title, 2=UPPER, 3=UPPER+'s'
            if cost_title < best_cost {
                best_cost = cost_title;
                best_kind = 1;
            }
            if cost_upper < best_cost {
                best_cost = cost_upper;
                best_kind = 2;
            }
            if m >= 3 && ends_s && cost_plural_acr < best_cost {
                best_cost = cost_plural_acr;
                best_kind = 3;
            }
            if best_cost < MIXED_CASE_PRIOR {
                for (k, b) in bits.iter_mut().enumerate() {
                    *b = match best_kind {
                        0 => false,
                        1 => k == 0,
                        2 => true,
                        _ => k + 1 < m,
                    };
                }
            }
        }
    }

    let mut ak = 0usize;
    for &ch in chars {
        if ch.is_alphabetic() {
            if bits[ak] {
                out.extend(ch.to_uppercase());
            } else {
                out.extend(ch.to_lowercase());
            }
            ak += 1;
        } else {
            out.push(ch);
        }
    }
}

fn apply_subword_case_span(seg: &[char], case_id: usize, out: &mut String) {
    if seg.is_empty() {
        return;
    }
    if case_id == CASE_LOWER {
        for &ch in seg {
            out.extend(ch.to_lowercase());
        }
    } else if case_id == CASE_UPPER {
        for &ch in seg {
            out.extend(ch.to_uppercase());
        }
    } else {
        // CASE_TITLE: uppercase the first alphabetic char, lowercase the rest
        let mut done = false;
        for &ch in seg {
            if !done && ch.is_alphabetic() {
                out.extend(ch.to_uppercase());
                done = true;
            } else {
                out.extend(ch.to_lowercase());
            }
        }
    }
}

/// Capitalize first alphabetic char if word has no uppercase letters yet (preserves `iPhone`/`macOS`/`USA`).
fn capitalize_first_alpha(w: &str) -> String {
    if w.is_empty() || w.chars().any(|c| c.is_uppercase()) {
        return String::from(w);
    }
    let mut out = String::with_capacity(w.len());
    let mut done = false;
    for ch in w.chars() {
        if !done && ch.is_alphabetic() {
            out.extend(ch.to_uppercase());
            done = true;
        } else {
            out.push(ch);
        }
    }
    out
}

/// Drop outer dialogue quote wraps covering the entire utterance with zero framing text outside.
pub(crate) fn suppress_whole_utterance_quotes(path: &mut [usize]) {
    if !path.is_empty() && path.iter().all(|&q| q != Q_O) {
        path.fill(Q_O);
    }
}

/// Exact 5-state BIOES Viterbi decoder over word-level quote logits `[L][5]`.
pub(crate) fn viterbi_quote_decode(word_quote_logits: &[[f32; 5]], streaming: bool, suppress_whole_utt: bool) -> Vec<usize> {
    let l = word_quote_logits.len();
    if l == 0 {
        return Vec::new();
    }
    const NEG_INF: f64 = -1e18;
    const VALID_PREV: [&[usize]; 5] = [
        &[Q_O, Q_E, Q_S], // Q_O
        &[Q_O, Q_E, Q_S], // Q_B
        &[Q_B, Q_I],      // Q_I
        &[Q_B, Q_I],      // Q_E
        &[Q_O, Q_E, Q_S], // Q_S
    ];

    let mut dp = vec![[NEG_INF; NUM_QUOTE]; l];
    let mut bp = vec![[0usize; NUM_QUOTE]; l];

    for &s in &[Q_O, Q_B, Q_S] {
        dp[0][s] = word_quote_logits[0][s] as f64;
    }

    for t in 1..l {
        let row = word_quote_logits[t];
        for s in 0..NUM_QUOTE {
            let mut best_v = NEG_INF;
            let mut best_p = 0usize;
            for &ps in VALID_PREV[s] {
                let v = dp[t - 1][ps];
                if v > best_v {
                    best_v = v;
                    best_p = ps;
                }
            }
            dp[t][s] = best_v + row[s] as f64;
            bp[t][s] = best_p;
        }
    }

    let valid_end: &[usize] = if streaming {
        &[Q_O, Q_B, Q_I, Q_E, Q_S]
    } else {
        &[Q_O, Q_E, Q_S]
    };
    let mut best_last = valid_end[0];
    let mut best_score = dp[l - 1][best_last];
    for &s in &valid_end[1..] {
        if dp[l - 1][s] > best_score {
            best_score = dp[l - 1][s];
            best_last = s;
        }
    }

    let mut path = vec![0usize; l];
    path[l - 1] = best_last;
    for t in (1..l).rev() {
        path[t - 1] = bp[t][path[t]];
    }
    if suppress_whole_utt {
        suppress_whole_utterance_quotes(&mut path);
    }
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tpnc_rejects_corrupt_files() {
        assert!(Tpnc::from_bytes(&[]).is_err());
        assert!(Tpnc::from_bytes(b"TPNC1\0\0\0").is_err());
        assert!(Tpnc::from_bytes(b"BADMAGIC12345678").is_err());
        // Huge header length
        let bad_hdr = b"TPNC1\0\0\0\xff\xff\xff\xff";
        assert!(Tpnc::from_bytes(bad_hdr).is_err());
        // Valid magic, bad JSON
        let mut bad_js = b"TPNC1\0\0\0".to_vec();
        bad_js.extend_from_slice(&4u32.to_le_bytes());
        bad_js.extend_from_slice(b"{bad");
        assert!(Tpnc::from_bytes(&bad_js).is_err());
        // Bare .tpnc without TVOC section must fail cleanly in from_bytes
        if let Ok(raw) = std::fs::read("/data/en_pnc/exports/pnc_s_v5_qat_q4g64.tpnc") {
            assert!(Tpnc::from_bytes(&raw).is_err());
            assert!(Tpnc::from_bytes(&raw[..100]).is_err());
        }
    }

    #[test]
    fn viterbi_quote_decode_and_whole_utt_suppression() {
        // Whole utterance wrapped in quotes [B, I, E] -> suppressed to [O, O, O]
        let whole = [
            [0.0, 5.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0, 0.0],
        ];
        assert_eq!(viterbi_quote_decode(&whole, false, true), vec![Q_O, Q_O, Q_O]);
        assert_eq!(viterbi_quote_decode(&whole, false, false), vec![Q_B, Q_I, Q_E]);

        // Attributed quote: He said, "hello world." -> [O, O, B, E] preserved!
        let attributed = [
            [5.0, 0.0, 0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0, 0.0],
        ];
        assert_eq!(viterbi_quote_decode(&attributed, false, true), vec![Q_O, Q_O, Q_B, Q_E]);

        // Streaming allows open quote [O, B, I] when attribution is present; non-streaming closes it
        let open_q = [
            [5.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 1.0, 0.0],
        ];
        assert_eq!(viterbi_quote_decode(&open_q, true, true), vec![Q_O, Q_B, Q_I]);
        assert_eq!(viterbi_quote_decode(&open_q, false, true), vec![Q_O, Q_B, Q_E]);
    }

    #[test]
    fn tpnc_apply_words_preserves_metadata_1_to_1() {
        let model_path = "/data/en_pnc/exports/pnc_s_v5_qat_q4g64.tpnc";
        let vocab_path = "/data/en_pnc/tok/en_pnc_unigram10k.vocab";
        let (Ok(bytes), Ok(tsv)) = (std::fs::read(model_path), std::fs::read_to_string(vocab_path)) else {
            return;
        };
        let pnc = Tpnc::from_bytes_with_vocab(&bytes, &tsv).expect("load pnc_s_v5");
        let raw = ["ask", "chatgpt", "how", "much", "an", "iphone", "costs"];
        let mut words: Vec<Word> = raw
            .iter()
            .enumerate()
            .map(|(i, &w)| Word {
                text: String::from(w),
                start: i as f32 * 0.3,
                end: i as f32 * 0.3 + 0.25,
                join: i == 3, // synthetic join flag to verify preservation
            })
            .collect();
        pnc.apply_words(&mut words);
        assert_eq!(words.len(), raw.len());
        for (i, w) in words.iter().enumerate() {
            assert!((w.start - i as f32 * 0.3).abs() < 1e-6);
            assert!((w.end - (i as f32 * 0.3 + 0.25)).abs() < 1e-6);
            assert_eq!(w.join, i == 3);
        }
        let joined = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
        assert!(joined.starts_with("Ask ChatGPT"), "got: {joined}");
        assert!(joined.contains("iPhone"), "got: {joined}");
    }

    #[test]
    fn tpnc_tvoc_roundtrip_and_tzf8_embed() {
        let model_path = "/data/en_pnc/exports/pnc_s_v5_qat_q4g64.tpnc";
        let vocab_path = "/data/en_pnc/tok/en_pnc_unigram10k.vocab";
        let (Ok(raw_tpnc), Ok(tsv)) = (std::fs::read(model_path), std::fs::read_to_string(vocab_path)) else {
            return;
        };
        // Construct binary TVOC section from .vocab TSV and append to TPNC1
        let mut tvoc = b"TVOC".to_vec();
        let mut entries: Vec<(u8, &str, f32)> = Vec::new();
        let mut unk_id = 1u32;
        for line in tsv.lines() {
            if line.is_empty() {
                continue;
            }
            let tab = line.rfind('\t').unwrap();
            let piece = &line[..tab];
            let sc: f32 = line[tab + 1..].trim().parse().unwrap();
            let ptype = if piece == "<unk>" {
                unk_id = entries.len() as u32;
                2u8
            } else if piece == "<pad>" {
                3u8
            } else {
                1u8
            };
            entries.push((ptype, piece, sc));
        }
        tvoc.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        tvoc.extend_from_slice(&unk_id.to_le_bytes());
        tvoc.extend_from_slice(&0x0Fu32.to_le_bytes());
        for (ptype, piece, sc) in entries {
            tvoc.push(ptype);
            tvoc.extend_from_slice(&(piece.len() as u16).to_le_bytes());
            tvoc.extend_from_slice(piece.as_bytes());
            tvoc.extend_from_slice(&sc.to_le_bytes());
        }
        let mut self_contained = raw_tpnc;
        self_contained.extend_from_slice(&tvoc);

        // Verify exact from_bytes loading, corrupt tail rejection, and acoustic ?! + quote + casing behavior
        let pnc = Tpnc::from_bytes(&self_contained).expect("load self-contained TPNC1+TVOC");
        let mut bad_tail = self_contained.clone();
        bad_tail.push(0);
        assert!(Tpnc::from_bytes(&bad_tail).is_err());

        let out_q = pnc.restore_text("he turned to me and said i will be there at five thirty", TpncOptions::default());
        assert_eq!(out_q, r#"He turned to me and said, "I will be there at five thirty.""#);

        let out_aq = pnc.restore_text("you're good? yeah i'm fine thanks", TpncOptions::default());
        assert!(out_aq.starts_with("You're good? Yeah"), "got: {out_aq}");

        // Principled MAP mixed-case prior eliminates borderline chimeras without hardcoding word exceptions,
        // while preserving confident mixed-case brands, units, and plural acronyms
        assert_eq!(pnc.restore_text("i am ok", TpncOptions::default()), "I am OK.");
        let map_probe = pnc.restore_text("we talked about ok and pin and gov and diy yesterday", TpncOptions::default());
        assert!(!map_probe.contains("oK") && !map_probe.contains("PiN") && !map_probe.contains("GoV") && !map_probe.contains("DIy"), "got: {map_probe}");
        let valid_mixed = pnc.restore_text("she earned a phd and tested the ph of ios and iphone on github", TpncOptions::default());
        assert!(valid_mixed.contains("PhD") && valid_mixed.contains("pH") && valid_mixed.contains("iOS") && valid_mixed.contains("iPhone") && valid_mixed.contains("GitHub"), "got: {valid_mixed}");

        // Standalone acoustic punctuation folds cleanly without duplicating tokens
        let mut sw = vec![
            Word { text: String::from("stop"), start: 0.0, end: 0.2, join: false },
            Word { text: String::from("!"), start: 0.2, end: 0.25, join: false },
            Word { text: String::from("what"), start: 0.3, end: 0.5, join: false },
            Word { text: String::from("happened"), start: 0.5, end: 0.8, join: false },
            Word { text: String::from("?"), start: 0.8, end: 0.85, join: false },
        ];
        pnc.apply_words(&mut sw);
        let non_empty: Vec<&str> = sw.iter().map(|w| w.text.as_str()).filter(|s| !s.is_empty()).collect();
        assert_eq!(non_empty, vec!["Stop!", "What", "happened?"]);

        // Committed unfinished mode (streaming=true, allow_open_quotes=false) must NEVER emit an unbalanced quote
        let unbal = pnc.restore_text(
            "prof pamela ferguson of the university of dundee notes journalists do seem to be walking a dangerous line if publishing photos etc of suspects",
            TpncOptions { is_eou: Some(false), streaming: true, allow_open_quotes: false, ..TpncOptions::default() },
        );
        assert_eq!(unbal.matches('"').count() % 2, 0, "unbalanced quotes in committed output: {unbal}");

        // TZF8 container roundtrip on a real TZF7 model if present
        let tzf7_path = "/data/en_pnc/demo/en_zap2_raw_2k_42000_cpo_int4.tzf";
        if let Ok(tzf7) = std::fs::read(tzf7_path) {
            if tzf7.starts_with(b"TZF7") {
                // Truncated TZF8 missing the 4-byte pnc_len field must be rejected (never silently drop PnC)
                let mut trunc_tzf8 = Vec::with_capacity(tzf7.len());
                trunc_tzf8.extend_from_slice(b"TZF8");
                trunc_tzf8.extend_from_slice(&tzf7[4..]);
                assert!(crate::model::Model::from_bytes(&trunc_tzf8).is_err());

                let mut tzf8 = Vec::with_capacity(tzf7.len() + 4 + self_contained.len());
                tzf8.extend_from_slice(b"TZF8");
                tzf8.extend_from_slice(&tzf7[4..]);
                tzf8.extend_from_slice(&(self_contained.len() as u32).to_le_bytes());
                tzf8.extend_from_slice(&self_contained);
                let model = crate::model::Model::from_bytes(&tzf8).expect("load packed TZF8");
                assert!(model.has_pnc());
                assert!(model.pnc.as_ref().unwrap().applies_to("en"));
                // Extra trailing byte must fail
                tzf8.push(0x42);
                assert!(crate::model::Model::from_bytes(&tzf8).is_err());
            }
        }
    }
}
