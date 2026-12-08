//! Zero-dependency HuggingFace `tokenizer.json` loader: **byte-level BPE**,
//! the tokenizer family used by Llama-3 and Qwen3 (and GPT-2).
//!
//! Clean-room implementation of exactly the pieces those models exercise:
//!
//! * `model.type == "BPE"` with `vocab` (token string → id) and `merges`
//!   (either `"A B"` strings or `["A", "B"]` pairs), including
//!   `ignore_merges` (Llama-3 sets it: a pre-token already in the vocab is
//!   returned whole, no merge loop).
//! * `pre_tokenizer` = `{"type": "ByteLevel", "add_prefix_space": …,
//!   "use_regex": …}` — the GPT-2 split pattern
//!   `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
//!   implemented as a hand-rolled scanner over Unicode scalars (std's
//!   `is_alphabetic` / `is_numeric` for `\p{L}` / `\p{N}`; see the caveat
//!   in [`pretokenize`]), then the GPT-2 `bytes_to_unicode` byte codec.
//! * `added_tokens` — BOS / EOS / EOT-style specials extracted from the
//!   input before BPE and re-emitted as their own ids.
//! * `post_processor` = `TemplateProcessing` (Llama-3 prepends
//!   `<|begin_of_text|>` via `single[0].SpecialToken`) or a `Sequence`
//!   wrapping it; Qwen3's post-processor adds nothing, so no BOS is
//!   prepended — matching raw HF behavior for both.
//! * A sibling `tokenizer_config.json` (same directory) is read when
//!   present to resolve `eos_token` for generation stopping.
//!
//! Deliberately out of scope (documented): `Precompiled` charsmap
//! normalization (Llama-3 / Qwen3 NMT-style normalizers are identity for
//! ASCII input) and non-BPE model types (`WordPiece` / `Unigram` / BERT) —
//! the two target architectures are byte-level BPE.

use littlebit_format::json::Json;
use std::collections::HashMap;
use std::path::Path;

/// Tokenizer load / encode errors.
#[derive(Debug)]
pub struct TokenizerError(pub String);

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tokenizer: {}", self.0)
    }
}

impl std::error::Error for TokenizerError {}

fn err<T>(msg: impl Into<String>) -> Result<T, TokenizerError> {
    Err(TokenizerError(msg.into()))
}

/// One `added_tokens` entry.
#[derive(Clone, Debug)]
struct AddedToken {
    content: String,
    id: u32,
    special: bool,
}

/// A loaded byte-level BPE tokenizer.
#[derive(Clone, Debug)]
pub struct Tokenizer {
    /// BPE vocab: byte-level unicode token string → id.
    vocab: HashMap<String, u32>,
    /// id → piece (BPE tokens and added-token contents merged).
    pieces: Vec<String>,
    /// id → is-special (added token with `special: true`).
    specials: Vec<bool>,
    /// Single byte-level unicode char → id (fast path for the merge loop).
    char_vocab: HashMap<char, u32>,
    /// `(left id, right id) → (merged id, rank)`.
    merges: HashMap<(u32, u32), (u32, usize)>,
    /// added-token content → (id, special).
    added_lookup: HashMap<String, (u32, bool)>,
    /// added-token contents, longest first (greedy input splitting).
    added_contents: Vec<String>,
    /// GPT-2 byte → unicode code point.
    byte_to_cp: [u32; 256],
    /// unicode code point → byte (inverse byte-level map).
    cp_to_byte: HashMap<u32, u8>,
    /// A pre-token already in the vocab is returned whole (Llama-3 style).
    ignore_merges: bool,
    /// Prepend one space to the input before splitting (ByteLevel flag).
    add_prefix_space: bool,
    /// Apply the GPT-2 regex split (false = whole input is one pre-token).
    use_regex: bool,
    /// BOS id implied by the post-processor template (Llama-3 style).
    bos: Option<u32>,
    /// EOS id from the sibling `tokenizer_config.json` (generation stop).
    pub eos: Option<u32>,
}

impl Tokenizer {
    /// Load `tokenizer.json` (plus optional sibling `tokenizer_config.json`
    /// for the EOS token).
    pub fn from_path(path: &Path) -> Result<Self, TokenizerError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| TokenizerError(format!("cannot read {}: {e}", path.display())))?;
        let root = Json::parse(&text).map_err(|e| TokenizerError(format!("{e}")))?;
        Self::from_json(
            &root,
            // Sibling tokenizer_config.json → eos_token.
            path.parent()
                .map(|d| d.join("tokenizer_config.json"))
                .and_then(|p| std::fs::read_to_string(p).ok())
                .as_deref()
                .and_then(|s| Json::parse(s).ok())
                .as_ref(),
        )
    }

    /// Build from an already-parsed `tokenizer.json` value (and optional
    /// parsed `tokenizer_config.json` for `eos_token`).
    pub fn from_json(root: &Json, cfg: Option<&Json>) -> Result<Self, TokenizerError> {
        // ---- model (byte-level BPE) ----------------------------------------
        let model = root
            .get("model")
            .ok_or_else(|| TokenizerError("missing 'model' section".into()))?;
        let mtype = model.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if mtype != "BPE" {
            return err(format!(
                "unsupported tokenizer model type '{mtype}' (byte-level BPE only)"
            ));
        }
        let vocab_json = model
            .get("vocab")
            .and_then(|v| v.as_obj())
            .ok_or_else(|| TokenizerError("model.vocab missing or not an object".into()))?;

        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(vocab_json.len());
        let mut max_id = 0u32;
        let mut min_id = u32::MAX;
        for (tok, id) in vocab_json {
            let id = id
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| TokenizerError(format!("vocab['{tok}'] has a non-integer id")))?;
            vocab.insert(tok.clone(), id);
            max_id = max_id.max(id);
            min_id = min_id.min(id);
        }

        // ---- merges --------------------------------------------------------
        let mut merges: HashMap<(u32, u32), (u32, usize)> = HashMap::new();
        if let Some(mlist) = model.get("merges").and_then(|m| m.as_arr()) {
            for (rank, entry) in mlist.iter().enumerate() {
                let (a, b) = match entry {
                    Json::Str(s) => {
                        // "A B" — split on the FIRST space (tokens may
                        // contain… no space, but be safe: split once).
                        match s.split_once(' ') {
                            Some((a, b)) if !a.is_empty() && !b.is_empty() => {
                                (a.to_string(), b.to_string())
                            }
                            _ => return err(format!("malformed merge entry #{rank}: '{s}'")),
                        }
                    }
                    Json::Arr(pair) => {
                        if pair.len() == 2
                            && pair[0].as_str().is_some()
                            && pair[1].as_str().is_some()
                        {
                            (
                                pair[0].as_str().unwrap().to_string(),
                                pair[1].as_str().unwrap().to_string(),
                            )
                        } else {
                            return err(format!("malformed merge entry #{rank} (not a pair)"));
                        }
                    }
                    _ => return err(format!("malformed merge entry #{rank}")),
                };
                let (la, lb) = match (vocab.get(&a), vocab.get(&b)) {
                    (Some(&la), Some(&lb)) => (la, lb),
                    _ => continue, // merge for a token outside the vocab: skip
                };
                let merged = format!("{a}{b}");
                if let Some(&mid) = vocab.get(&merged) {
                    // First merge wins on duplicates (HF builds the same way).
                    merges.entry((la, lb)).or_insert((mid, rank));
                }
            }
        }
        let ignore_merges = model
            .get("ignore_merges")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        // ---- pre-tokenizer (ByteLevel) -------------------------------------
        let (mut add_prefix_space, mut use_regex) = (false, true);
        if let Some(pt) = root.get("pre_tokenizer") {
            if pt.get("type").and_then(|t| t.as_str()) == Some("ByteLevel") {
                add_prefix_space = pt
                    .get("add_prefix_space")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                use_regex = pt
                    .get("use_regex")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
            }
        }

        // ---- added tokens ---------------------------------------------------
        let mut added: Vec<AddedToken> = Vec::new();
        if let Some(at) = root.get("added_tokens").and_then(|t| t.as_arr()) {
            for e in at {
                let content = match e.get("content").and_then(|c| c.as_str()) {
                    Some(c) => c.to_string(),
                    None => continue,
                };
                let id = match e.get("id").and_then(|i| i.as_u64()) {
                    Some(id) => id,
                    None => continue,
                };
                let Ok(id) = u32::try_from(id) else { continue };
                let special = e.get("special").and_then(|s| s.as_bool()).unwrap_or(false);
                added.push(AddedToken { content, id, special });
                max_id = max_id.max(id);
                min_id = min_id.min(id);
            }
        }
        if added.is_empty() && min_id == u32::MAX {
            return err("empty vocab");
        }
        let mut added_lookup: HashMap<String, (u32, bool)> = HashMap::new();
        for a in &added {
            added_lookup.insert(a.content.clone(), (a.id, a.special));
        }
        let mut added_contents: Vec<String> = added.iter().map(|a| a.content.clone()).collect();
        added_contents.sort_by_key(|c| std::cmp::Reverse(c.len())); // longest first

        // ---- byte-level codec ----------------------------------------------
        let (byte_to_cp, cp_to_byte) = bytes_to_unicode();
        let mut char_vocab: HashMap<char, u32> = HashMap::new();
        let mut byte_ids = [u32::MAX; 256];
        for (b, &cp) in byte_to_cp.iter().enumerate() {
            let c = char::from_u32(cp).expect("byte-level code point");
            let key = c.to_string();
            if let Some(&id) = vocab.get(&key) {
                char_vocab.insert(c, id);
                byte_ids[b] = id;
            }
        }

        // ---- decode tables --------------------------------------------------
        let n = max_id as usize + 1;
        let mut pieces = vec![String::new(); n];
        let mut specials = vec![false; n];
        let mut have_piece = vec![false; n];
        for (tok, &id) in &vocab {
            let i = id as usize;
            if i < n && !have_piece[i] {
                pieces[i] = tok.clone();
                have_piece[i] = true;
            }
        }
        for a in &added {
            let i = a.id as usize;
            if i < n {
                pieces[i] = a.content.clone();
                have_piece[i] = true;
                specials[i] = a.special;
            }
        }

        // ---- BOS from the post-processor template ----------------------------
        let bos = Self::template_bos(root, &vocab, &added_lookup);

        // ---- EOS from the sibling tokenizer_config.json -----------------------
        let mut eos = None;
        if let Some(cfg) = cfg {
            eos = Self::config_token_id(cfg, "eos_token", &vocab, &added_lookup);
        }

        Ok(Self {
            vocab,
            pieces,
            specials,
            char_vocab,
            merges,
            added_lookup,
            added_contents,
            byte_to_cp,
            cp_to_byte,
            ignore_merges,
            add_prefix_space,
            use_regex,
            bos,
            eos,
        })
    }

    /// `post_processor` → BOS id: `TemplateProcessing.single[0].SpecialToken`
    /// (Llama-3); `Sequence` processors are searched recursively (Qwen-style
    /// wrappers). `None` when the template adds nothing (Qwen3: no BOS).
    fn template_bos(
        root: &Json,
        vocab: &HashMap<String, u32>,
        added: &HashMap<String, (u32, bool)>,
    ) -> Option<u32> {
        let pp = root.get("post_processor")?;
        let resolve = |s: &str| -> Option<u32> {
            added.get(s).map(|&(id, _)| id).or_else(|| vocab.get(s).copied())
        };
        let from_template = |pp: &Json| -> Option<u32> {
            if pp.get("type").and_then(|t| t.as_str()) != Some("TemplateProcessing") {
                return None;
            }
            let single = pp.get("single")?.as_arr()?;
            let first = single.first()?;
            let st = first.get("SpecialToken")?;
            let id = st.get("id").and_then(|i| i.as_str())?;
            resolve(id)
        };
        if let Some(id) = from_template(pp) {
            return Some(id);
        }
        if pp.get("type").and_then(|t| t.as_str()) == Some("Sequence") {
            if let Some(list) = pp.get("processors").and_then(|p| p.as_arr()) {
                for p in list {
                    if let Some(id) = from_template(p) {
                        return Some(id);
                    }
                }
            }
        }
        None
    }

    /// `tokenizer_config.json` `bos_token` / `eos_token` → id (string or
    /// `{"content": …}` object forms).
    fn config_token_id(
        cfg: &Json,
        key: &str,
        vocab: &HashMap<String, u32>,
        added: &HashMap<String, (u32, bool)>,
    ) -> Option<u32> {
        let t = cfg.get(key)?;
        let content = match t {
            Json::Str(s) => s.clone(),
            Json::Obj(_) => t.get("content").and_then(|c| c.as_str())?.to_string(),
            _ => return None,
        };
        added.get(&content).map(|&(id, _)| id).or_else(|| vocab.get(&content).copied())
    }

    // ---- accessors ---------------------------------------------------------

    /// BOS id implied by the post-processor (Llama-3 yes, Qwen3 no).
    pub fn bos(&self) -> Option<u32> {
        self.bos
    }
    /// EOS id (from the sibling `tokenizer_config.json`), if known.
    pub fn eos(&self) -> Option<u32> {
        self.eos
    }
    /// Total id space (`max id + 1`).
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }
    /// True when `id` is an added *special* token.
    pub fn is_special(&self, id: u32) -> bool {
        self.specials.get(id as usize).copied().unwrap_or(false)
    }
    /// Id of an exact token content: added tokens first, then the BPE vocab
    /// (e.g. `id_of("<|eot_id|>")` on Llama-3, `id_of("<|im_end|>")` on
    /// Qwen3).
    pub fn id_of(&self, content: &str) -> Option<u32> {
        self.added_lookup
            .get(content)
            .map(|&(id, _)| id)
            .or_else(|| self.vocab.get(content).copied())
    }

    // ---- encoding -----------------------------------------------------------

    /// Encode text → ids (no BOS/EOS insertion — see
    /// [`Self::encode_with_bos`]). Added tokens are extracted first; every
    /// remaining segment is pre-tokenized and BPE-merged.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let text = if self.add_prefix_space {
            format!(" {text}")
        } else {
            text.to_string()
        };
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let s = text.as_str();
        let mut i = 0usize; // byte index (char boundary: matches always start there)
        while i < bytes.len() {
            // Longest added-token match at this position?
            if !self.added_contents.is_empty() {
                let rest = &s[i..]; // i is a char boundary (we advance by chars)
                if let Some(content) = self
                    .added_contents
                    .iter()
                    .find(|c| rest.starts_with(c.as_str()))
                {
                    let (id, _) = self.added_lookup[content];
                    out.push(id);
                    i += content.len();
                    continue;
                }
            }
            // Advance one char and flush the plain segment when the next
            // position starts an added token (or at the end).
            let ch_len = utf8_len(bytes[i]);
            let mut j = i + ch_len;
            while j < bytes.len() {
                let rest = &s[j..];
                if self
                    .added_contents
                    .iter()
                    .any(|c| rest.starts_with(c.as_str()))
                {
                    break;
                }
                // No added token starts at j: keep scanning whole chars.
                j += utf8_len(bytes[j]);
            }
            let segment = &s[i..j];
            self.encode_segment(segment, &mut out)?;
            i = j;
        }
        Ok(out)
    }

    /// Encode text and prepend the BOS when the post-processor template
    /// defines one (Llama-3 behavior; Qwen3 adds nothing).
    pub fn encode_with_bos(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut ids = self.encode(text)?;
        if let Some(bos) = self.bos {
            ids.insert(0, bos);
        }
        Ok(ids)
    }

    /// BPE-encode one plain segment (between added tokens).
    fn encode_segment(&self, segment: &str, out: &mut Vec<u32>) -> Result<(), TokenizerError> {
        let pre: Vec<&str> = if self.use_regex {
            pretokenize(segment)
        } else {
            vec![segment]
        };
        for w in pre {
            self.bpe_word(w, out)?;
        }
        Ok(())
    }

    /// Byte-level encode + BPE-merge one pre-token.
    fn bpe_word(&self, w: &str, out: &mut Vec<u32>) -> Result<(), TokenizerError> {
        // Byte → unicode char stream.
        let mut syms: Vec<u32> = Vec::with_capacity(w.len());
        for &b in w.as_bytes() {
            let cp = self.byte_to_cp[b as usize];
            let id = self
                .char_vocab
                .get(&char::from_u32(cp).expect("byte-level char"))
                .copied();
            match id {
                Some(id) => syms.push(id),
                // A byte whose char is not in the vocab: the model simply
                // cannot represent it — hard error (HF would produce <unk>).
                None => {
                    return err(format!(
                        "byte 0x{b:02x} ({}) has no vocab entry — tokenizer vocab is not byte-level",
                        w
                    ))
                }
            }
        }
        if syms.is_empty() {
            return Ok(());
        }
        // ignore_merges: whole word already a token → emit directly.
        if self.ignore_merges {
            let word: String = w
                .as_bytes()
                .iter()
                .map(|&b| char::from_u32(self.byte_to_cp[b as usize]).expect("byte-level char"))
                .collect();
            if let Some(&id) = self.vocab.get(&word) {
                out.push(id);
                return Ok(());
            }
        }
        // Greedy lowest-rank pair merging (GPT-2 loop).
        while syms.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_pair = (u32::MAX, u32::MAX);
            for k in 0..syms.len() - 1 {
                let pair = (syms[k], syms[k + 1]);
                if let Some(&(_, rank)) = self.merges.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = pair;
                    }
                }
            }
            if best_rank == usize::MAX {
                break; // no mergeable pair left
            }
            let (l, r) = best_pair;
            let (merged, _) = self.merges[&best_pair];
            let mut next: Vec<u32> = Vec::with_capacity(syms.len() - 1);
            let mut k = 0;
            while k < syms.len() {
                if k + 1 < syms.len() && syms[k] == l && syms[k + 1] == r {
                    next.push(merged);
                    k += 2;
                } else {
                    next.push(syms[k]);
                    k += 1;
                }
            }
            if next.len() == syms.len() {
                break; // defensive: no progress
            }
            syms = next;
        }
        out.extend_from_slice(&syms);
        Ok(())
    }

    // ---- decoding -----------------------------------------------------------

    /// The **bytes** a single id decodes to (byte-level inverse map).
    /// Returns `None` for special added tokens (control tokens — not text)
    /// and for unknown ids.
    pub fn decode_piece_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let i = id as usize;
        let piece = self.pieces.get(i)?;
        if self.specials[i] {
            return None;
        }
        let mut out = Vec::with_capacity(piece.len());
        for c in piece.chars() {
            match self.cp_to_byte.get(&(c as u32)) {
                Some(&b) => out.push(b),
                // Non byte-level characters (shouldn't happen in BPE vocab
                // pieces of a byte-level model).
                None => return None,
            }
        }
        Some(out)
    }

    /// Decode ids → text, skipping special added tokens
    /// (`skip_special = true`, the llama.cpp display behavior) or including
    /// their literal contents.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut out = Vec::new();
        for &id in ids {
            let i = id as usize;
            if let Some(&sp) = self.specials.get(i) {
                if sp {
                    if skip_special {
                        continue;
                    }
                    if let Some(p) = self.pieces.get(i) {
                        out.extend_from_slice(p.as_bytes());
                    }
                    continue;
                }
            }
            if let Some(b) = self.decode_piece_bytes(id) {
                out.extend_from_slice(&b);
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }
}

/// UTF-8 sequence length from the leading byte.
fn utf8_len(b: u8) -> usize {
    match b {
        0x00..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        _ => 4,
    }
}

/// GPT-2 `bytes_to_unicode` table: printable ASCII and Latin-1 stay
/// themselves; the remaining 68 bytes map to `U+0100..` (Ā, ā, …) so every
/// byte becomes a distinct visible character. Returns
/// (byte → code point, code point → byte).
fn bytes_to_unicode() -> ([u32; 256], HashMap<u32, u8>) {
    let mut table = [0u32; 256];
    let mut inv = HashMap::with_capacity(256);
    let mut n = 0u32;
    for b in 0..=255u8 {
        let printable =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let cp = if printable { b as u32 } else { 256 + n };
        if !printable {
            n += 1;
        }
        table[b as usize] = cp;
        inv.insert(cp, b);
    }
    (table, inv)
}

/// GPT-2 pre-tokenizer split (see the module docs for the pattern).
///
/// `\p{L}` / `\p{N}` use std's `is_alphabetic` / `is_numeric` (strictly
/// Alphabetic / Numeric Unicode properties; a tiny superset of the `\p{L}` /
/// `\p{N}` categories the regex crate would match — for byte-level BPE the
/// only effect is which pre-token bucket a rare mark lands in, not whether
/// the text is representable).
fn pretokenize(text: &str) -> Vec<&str> {
    const CONTRACTIONS: [&str; 7] = ["'re", "'ve", "'ll", "'t", "'s", "'m", "'d"];
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let is_l = |c: char| c.is_alphabetic();
    let is_n = |c: char| c.is_numeric();
    let is_ws = |c: char| c.is_whitespace();
    let is_other = |c: char| !is_ws(c) && !is_l(c) && !is_n(c);

    let mut out = Vec::new();
    let mut i = 0usize; // char index
    while i < n {
        let (_, c) = chars[i];
        let start_byte = chars[i].0;
        let mut end = i + 1; // exclusive char index
        // 1) contractions: 's 't 're 've 'm 'll 'd
        if c == '\'' {
            for con in CONTRACTIONS {
                let con_chars: Vec<char> = con.chars().collect();
                if i + con_chars.len() <= n
                    && con_chars
                        .iter()
                        .zip(&chars[i..i + con_chars.len()])
                        .all(|(a, (_, b))| a == b)
                {
                    end = i + con_chars.len();
                    break;
                }
            }
            if end > i + 1 {
                out.push(&text[start_byte..chars[end - 1].0 + chars[end - 1].1.len_utf8()]);
                i = end;
                continue;
            }
        }
        // 2) ` ?\p{L}+` | 3) ` ?\p{N}+` | 4) ` ?[^\s\p{L}\p{N}]+`
        let next = chars.get(i + 1).map(|&(_, c)| c);
        let matched = if c == ' ' && next.is_some_and(is_l) {
            end = run_end(&chars, i + 1, is_l);
            true
        } else if is_l(c) {
            end = run_end(&chars, i, is_l);
            true
        } else if c == ' ' && next.is_some_and(is_n) {
            end = run_end(&chars, i + 1, is_n);
            true
        } else if is_n(c) {
            end = run_end(&chars, i, is_n);
            true
        } else if c == ' ' && next.is_some_and(is_other) {
            end = run_end(&chars, i + 1, is_other);
            true
        } else if is_other(c) {
            end = run_end(&chars, i, is_other);
            true
        } else {
            // 5) `\s+(?!\S)` | 6) `\s+` — c is whitespace here.
            // Greedy whitespace run, shrunk by one if a non-space follows
            // (the `(?!\S)` lookahead), with at least one char kept.
            let mut j = i;
            while j < n && is_ws(chars[j].1) {
                j += 1;
            }
            if j < n && j - i > 0 {
                j -= 1; // the char at j is non-space → drop the last ws char
            }
            end = j.max(i + 1);
            true
        };
        let _ = matched;
        let end_byte = chars[end - 1].0 + chars[end - 1].1.len_utf8();
        out.push(&text[start_byte..end_byte]);
        i = end;
    }
    out
}

/// End index (exclusive) of the maximal run of chars satisfying `pred`
/// starting at char index `k`.
fn run_end(chars: &[(usize, char)], k: usize, pred: impl Fn(char) -> bool) -> usize {
    let mut j = k;
    while j < chars.len() && pred(chars[j].1) {
        j += 1;
    }
    j.max(k + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a tokenizer from raw JSON text (test helper).
    fn from_json_str(s: &str) -> Tokenizer {
        let root = Json::parse(s).expect("fixture json");
        Tokenizer::from_json(&root, None).expect("tokenizer loads")
    }

    /// Build a full tokenizer.json text with explicit merges / extra raw
    /// JSON for added_tokens + post_processor.
    fn bpe_json(
        merges: &[(&str, &str)],
        added_json: &str,
        post_processor_json: &str,
        add_prefix_space: bool,
        use_regex: bool,
        ignore_merges: bool,
    ) -> String {
        let (b2u, _) = bytes_to_unicode();
        let esc = |c: char| -> String {
            match c {
                '"' => "\\\"".to_string(),
                '\\' => "\\\\".to_string(),
                other => other.to_string(),
            }
        };
        let mut vocab = String::from("{");
        for b in 0..=255u8 {
            if b > 0 {
                vocab.push(',');
            }
            let c = char::from_u32(b2u[b as usize]).unwrap();
            vocab.push_str(&format!("\"{}\":{}", esc(c), b));
        }
        let mut merge_list = String::new();
        for (i, (a, b)) in merges.iter().enumerate() {
            let a_c: String = a
                .as_bytes()
                .iter()
                .map(|&x| char::from_u32(b2u[x as usize]).expect("byte-level char"))
                .collect();
            let b_c: String = b
                .bytes()
                .map(|x| char::from_u32(b2u[x as usize]).expect("byte-level char"))
                .collect();
            let merged: String = format!("{}{}", a_c, b_c);
            vocab.push_str(&format!(",\"{merged}\":{}", 256 + i));
            if i > 0 {
                merge_list.push(',');
            }
            merge_list.push_str(&format!("\"{a_c} {b_c}\""));
        }
        vocab.push('}');
        format!(
            r#"{{"version":"1.0","added_tokens":[{added}],"normalizer":null,
               "pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":{aps},"trim_offsets":true,"use_regex":{ur}}},
               "post_processor":{pp},
               "decoder":{{"type":"ByteLevel","add_prefix_space":true,"use_regex":false}},
               "model":{{"type":"BPE","ignore_merges":{im},"vocab":{vocab},"merges":[{merges}]}}}}"#,
            added = added_json,
            aps = add_prefix_space,
            ur = use_regex,
            pp = post_processor_json,
            im = ignore_merges,
            vocab = vocab,
            merges = merge_list,
        )
    }

    #[test]
    fn byte_level_roundtrip_without_merges() {
        let tok = from_json_str(&bpe_json(&[], "", "null", false, true, false));
        for text in ["Hello, world!", "tokens 42x\n\tok", "café 你好 🦀"] {
            let ids = tok.encode(text).unwrap();
            let back = tok.decode(&ids, true);
            assert_eq!(back, text, "roundtrip for {text:?}");
        }
        // Plain ASCII text is one byte per id (plus pre-token effects).
        let ids = tok.encode("AB").unwrap();
        assert_eq!(ids, vec!['A' as u32, 'B' as u32]);
    }

    #[test]
    fn merges_are_applied_lowest_rank_first() {
        // merges: (h,e) rank 0, (l,l) rank 1.
        let tok = from_json_str(&bpe_json(&[("h", "e"), ("l", "l")], "", "null", false, true, false));
        let ids = tok.encode("hello").unwrap();
        // "hello" → "he" "l" "l" "o" → [256, l, l, o] with the second
        // (l,l) NOT merged because tokens consume greedily per pre-token?
        // The GPT-2 loop merges ALL occurrences of the best pair each
        // round: round 0 best pair (h,e) merges; round 1 best pair (l,l)
        // merges both l's into one "ll".
        assert_eq!(ids, vec![256, 257, 'o' as u32]);
        let text = tok.decode(&ids, true);
        assert_eq!(text, "hello");
    }

    #[test]
    fn ignore_merges_emits_whole_word() {
        let tok = from_json_str(&bpe_json(&[("h", "e")], "", "null", false, true, true));
        // "he" is in the vocab (the merge target) → single token.
        let ids = tok.encode("he").unwrap();
        assert_eq!(ids, vec![256]);
    }

    #[test]
    fn added_tokens_split_and_bos_from_template() {
        // vocab: 256 byte chars + "he". Added: <|bos|>=300, <|eos|>=301.
        let added = concat!(
            r#"{"id":300,"content":"<|bos|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},"#,
            r#"{"id":301,"content":"<|eos|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},"#,
            r#"{"id":302,"content":"<|mid|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}"#
        );
        let pp = r#"{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|bos|>","type_id":0}},{"Sequence":{"id":"$A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|bos|>","type_id":0}},{"Sequence":{"id":"$A","type_id":0}},{"Sequence":{"id":"$B","type_id":1}}]}"#;
        let tok = from_json_str(&bpe_json(&[("h", "e")], added, pp, false, true, false));
        assert_eq!(tok.bos(), Some(300));
        assert!(tok.eos().is_none()); // no tokenizer_config.json here
        // Splitting on the added token mid-word.
        let ids = tok.encode("he<|mid|>he").unwrap();
        assert_eq!(ids, vec![256, 302, 256]);
        // BOS insertion.
        let ids = tok.encode_with_bos("he").unwrap();
        assert_eq!(ids, vec![300, 256]);
        // Specials are skipped on decode, kept literally with skip=false.
        assert_eq!(tok.decode(&[256, 302, 256], true), "hehe");
        assert_eq!(tok.decode(&[256, 302, 256], false), "he<|mid|>he");
        assert!(tok.is_special(302));
        assert_eq!(tok.decode_piece_bytes(302), None);
        // Round-trip through utf-8-safe pieces.
        assert_eq!(tok.decode(&tok.encode("你好").unwrap(), true), "你好");
    }

    #[test]
    fn tokenizer_config_eos_is_resolved() {
        let added = r#"{"id":9,"content":"<|im_end|>","single_word":false,"special":true}"#;
        let tok_json = bpe_json(&[], added, "null", false, true, false);
        let cfg = Json::parse(r#"{"eos_token":"<|im_end|>"}"#).unwrap();
        let tok = Tokenizer::from_json(&Json::parse(&tok_json).unwrap(), Some(&cfg)).unwrap();
        assert_eq!(tok.eos(), Some(9));
        // Object form {"content": "..."} is accepted too.
        let cfg2 = Json::parse(r#"{"eos_token":{"content":"<|im_end|>"}}"#).unwrap();
        let tok2 = Tokenizer::from_json(&Json::parse(&tok_json).unwrap(), Some(&cfg2)).unwrap();
        assert_eq!(tok2.eos(), Some(9));
    }

    #[test]
    fn pretokenizer_gpt2_split() {
        // No merges → one id per byte; use ids to recover the split shapes.
        let tok = from_json_str(&bpe_json(&[], "", "null", false, true, false));
        let toks = pretokenize("Hello, world!");
        assert_eq!(toks, vec!["Hello", ",", " world", "!"]);
        let toks = pretokenize("I'm fine  42x");
        assert_eq!(toks, vec!["I", "'m", " fine", " ", " 42", "x"]);
        // Trailing whitespace keeps the whole run (the (?!\S) case).
        let toks = pretokenize("a   ");
        assert_eq!(toks, vec!["a", "   "]);
        // Contractions bind to the preceding word boundary exactly.
        let toks = pretokenize("we'll've done");
        assert_eq!(toks, vec!["we", "'ll", "'ve", " done"]);
        // Unicode letters/digits join runs; the optional leading space of
        // ` ?\p{N}+` consumes the space before "42" directly.
        let toks = pretokenize("héllo 42你好");
        assert_eq!(toks, vec!["héllo", " 42", "你好"]);
        // \s+ single fallback for lone non-space whitespace.
        let ids = tok.encode("a\nb").unwrap();
        assert_eq!(
            ids,
            vec!['a' as u32, '\n' as u32, 'b' as u32],
            "no merges → byte ids"
        );
    }

    #[test]
    fn add_prefix_space_and_no_regex_modes() {
        // add_prefix_space=true prepends " " to the input.
        let tok = from_json_str(&bpe_json(&[], "", "null", true, true, false));
        let ids = tok.encode("a").unwrap();
        assert_eq!(ids, vec![' ' as u32, 'a' as u32]);
        // use_regex=false → the whole input is one pre-token.
        let tok2 = from_json_str(&bpe_json(&[("a", "b")], "", "null", false, false, false));
        let ids2 = tok2.encode("a b").unwrap();
        // "a b" is one pre-token: bytes a, ' ', b — merge (a,b) doesn't
        // apply across the space; result is byte ids.
        assert_eq!(ids2, vec!['a' as u32, ' ' as u32, 'b' as u32]);
    }

    #[test]
    fn unsupported_model_type_rejected() {
        let s = r#"{"model":{"type":"WordPiece","vocab":{"a":0}}}"#;
        assert!(Tokenizer::from_json(&Json::parse(s).unwrap(), None).is_err());
    }

}
