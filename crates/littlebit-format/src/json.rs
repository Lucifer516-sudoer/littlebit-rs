//! Minimal, dependency-free JSON: value tree, strict parser, canonical writer.
//!
//! The `.lbit` metadata section, HF `config.json`, `littlebit_config.json`
//! and the `safetensors` header are all JSON, so the format crate carries its
//! own small implementation instead of pulling `serde_json` into the engine.
//! Supported: objects (insertion-ordered), arrays, strings with the full
//! escape repertoire incl. surrogate pairs, JSON-grammar numbers, `null` /
//! `true` / `false`. Objects preserve key order and allow duplicates (last
//! one wins on lookup, mirroring common runtime semantics).

use std::fmt::Write as _;

/// Maximum nesting depth accepted by the parser (corruption guard).
pub const MAX_DEPTH: usize = 128;

/// A JSON value. Object key order is preserved.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

/// Parse error with the byte position where parsing failed.
#[derive(Clone, Debug)]
pub struct JsonError {
    pub msg: String,
    pub pos: usize,
}

impl std::fmt::Display for JsonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} at byte {}", self.msg, self.pos)
    }
}

impl std::error::Error for JsonError {}

impl Json {
    /// Strictly parse one JSON document; trailing non-whitespace is an
    /// error.
    pub fn parse(input: &str) -> Result<Json, JsonError> {
        let mut p = Parser {
            s: input.as_bytes(),
            i: 0,
            depth: 0,
        };
        p.skip_ws();
        let v = p.parse_value()?;
        p.skip_ws();
        if p.i != p.s.len() {
            return Err(p.err("trailing characters after JSON value"));
        }
        Ok(v)
    }

    // ---- accessors ------------------------------------------------------

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Num(n) if n.is_sign_positive() && n.fract() == 0.0 && *n <= u64::MAX as f64 => {
                Some(*n as u64)
            }
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(v) => Some(v),
            _ => None,
        }
    }

    /// Object lookup; on duplicate keys the LAST binding wins.
    pub fn get(&self, key: &str) -> Option<&Json> {
        let obj = self.as_obj()?;
        let mut found = None;
        for (k, v) in obj {
            if k == key {
                found = Some(v);
            }
        }
        found
    }

    /// Array index lookup.
    pub fn idx(&self, i: usize) -> Option<&Json> {
        self.as_arr().and_then(|a| a.get(i))
    }

    // ---- constructors ---------------------------------------------------

    pub fn obj(pairs: Vec<(String, Json)>) -> Json {
        Json::Obj(pairs)
    }

    pub fn arr(v: Vec<Json>) -> Json {
        Json::Arr(v)
    }

    pub fn str(s: impl Into<String>) -> Json {
        Json::Str(s.into())
    }

    pub fn num(n: f64) -> Json {
        Json::Num(n)
    }

    /// Object builder sugar: `Json::obj(vec![("k".into(), v)])`.
    pub fn push_obj(obj: &mut Vec<(String, Json)>, key: &str, val: Json) {
        obj.push((key.to_string(), val));
    }

    // ---- serialization --------------------------------------------------

    /// Canonical compact serialization. Returns an error (instead of writing
    /// invalid JSON) for non-finite numbers.
    pub fn to_json_string(&self) -> Result<String, JsonError> {
        let mut out = String::new();
        write_value(self, &mut out)?;
        Ok(out)
    }
}

fn write_value(v: &Json, out: &mut String) -> Result<(), JsonError> {
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(true) => out.push_str("true"),
        Json::Bool(false) => out.push_str("false"),
        Json::Num(n) => write_num(*n, out)?,
        Json::Str(s) => write_str(s, out),
        Json::Arr(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(item, out)?;
            }
            out.push(']');
        }
        Json::Obj(pairs) => {
            out.push('{');
            for (i, (k, val)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_str(k, out);
                out.push(':');
                write_value(val, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_num(n: f64, out: &mut String) -> Result<(), JsonError> {
    if !n.is_finite() {
        return Err(JsonError {
            msg: format!("cannot serialize non-finite number {n}"),
            pos: 0,
        });
    }
    // Integral values serialize without a fraction (round-trips exactly up
    // to 2^53); everything else uses Rust's shortest round-trip display.
    if n == 0.0 {
        // Preserve the sign of zero.
        out.push_str(if n.is_sign_negative() { "-0" } else { "0" });
    } else if n.fract() == 0.0 && n.abs() < 9.0e15 {
        let _ = write!(out, "{}", n as i64);
    } else {
        let _ = write!(out, "{}", n);
    }
    Ok(())
}

fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn err(&self, msg: &str) -> JsonError {
        JsonError {
            msg: msg.to_string(),
            pos: self.i,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.i += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> Result<Json, JsonError> {
        if self.depth >= MAX_DEPTH {
            return Err(self.err("nesting too deep"));
        }
        let Some(b) = self.peek() else {
            return Err(self.err("unexpected end of input"));
        };
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => {
                let s = self.parse_string()?;
                Ok(Json::Str(s))
            }
            b't' => self.parse_lit("true", Json::Bool(true)),
            b'f' => self.parse_lit("false", Json::Bool(false)),
            b'n' => self.parse_lit("null", Json::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err("unexpected character")),
        }
    }

    fn parse_lit(&mut self, lit: &str, val: Json) -> Result<Json, JsonError> {
        if self.s[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            Ok(val)
        } else {
            Err(self.err(&format!("invalid literal (expected {lit})")))
        }
    }

    fn parse_object(&mut self) -> Result<Json, JsonError> {
        self.depth += 1;
        self.i += 1; // '{'
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            self.depth -= 1;
            return Ok(Json::Obj(pairs));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected object key (string)"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after object key"));
            }
            self.i += 1;
            self.skip_ws();
            let val = self.parse_value()?;
            pairs.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.i += 1;
                }
                Some(b'}') => {
                    self.i += 1;
                    break;
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
        self.depth -= 1;
        Ok(Json::Obj(pairs))
    }

    fn parse_array(&mut self) -> Result<Json, JsonError> {
        self.depth += 1;
        self.i += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            self.depth -= 1;
            return Ok(Json::Arr(items));
        }
        loop {
            self.skip_ws();
            let val = self.parse_value()?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.i += 1;
                }
                Some(b']') => {
                    self.i += 1;
                    break;
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
        self.depth -= 1;
        Ok(Json::Arr(items))
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.i += 1; // opening quote
        let mut bytes: Vec<u8> = Vec::new();
        loop {
            let Some(b) = self.peek() else {
                return Err(self.err("unterminated string"));
            };
            match b {
                b'"' => {
                    self.i += 1;
                    return String::from_utf8(bytes)
                        .map_err(|_| self.err("invalid UTF-8 in string"));
                }
                b'\\' => {
                    self.i += 1;
                    let Some(e) = self.peek() else {
                        return Err(self.err("unterminated escape"));
                    };
                    self.i += 1;
                    match e {
                        b'"' => bytes.push(b'"'),
                        b'\\' => bytes.push(b'\\'),
                        b'/' => bytes.push(b'/'),
                        b'b' => bytes.push(0x08),
                        b'f' => bytes.push(0x0c),
                        b'n' => bytes.push(b'\n'),
                        b'r' => bytes.push(b'\r'),
                        b't' => bytes.push(b'\t'),
                        b'u' => {
                            let hi = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&hi) {
                                // High surrogate: must pair with a low one.
                                if self.peek() != Some(b'\\') {
                                    return Err(self.err("lone high surrogate"));
                                }
                                self.i += 1;
                                if self.peek() != Some(b'u') {
                                    return Err(self.err("lone high surrogate"));
                                }
                                self.i += 1;
                                let lo = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(self.err("invalid low surrogate"));
                                }
                                let c = 0x10000
                                    + ((hi - 0xD800) << 10)
                                    + (lo - 0xDC00);
                                char::from_u32(c)
                                    .ok_or_else(|| self.err("invalid surrogate pair"))?
                            } else if (0xDC00..=0xDFFF).contains(&hi) {
                                return Err(self.err("lone low surrogate"));
                            } else {
                                char::from_u32(hi)
                                    .ok_or_else(|| self.err("invalid \\u escape"))?
                            };
                            let mut buf = [0u8; 4];
                            bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return Err(self.err("invalid escape character")),
                    }
                }
                c if c < 0x20 => {
                    return Err(self.err("raw control character in string"));
                }
                c => {
                    bytes.push(c);
                    self.i += 1;
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, JsonError> {
        let mut v = 0u32;
        for _ in 0..4 {
            let Some(c) = self.peek() else {
                return Err(self.err("truncated \\u escape"));
            };
            let d = match c {
                b'0'..=b'9' => (c - b'0') as u32,
                b'a'..=b'f' => (c - b'a') as u32 + 10,
                b'A'..=b'F' => (c - b'A') as u32 + 10,
                _ => return Err(self.err("invalid hex digit in \\u escape")),
            };
            v = (v << 4) | d;
            self.i += 1;
        }
        Ok(v)
    }

    fn parse_number(&mut self) -> Result<Json, JsonError> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.i += 1;
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.i += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("fraction must have digits after '.'"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("exponent must have digits"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        let tok = std::str::from_utf8(&self.s[start..self.i])
            .map_err(|_| self.err("invalid number encoding"))?;
        let n: f64 = tok
            .parse()
            .map_err(|_| self.err("number does not parse as f64"))?;
        if !n.is_finite() {
            return Err(self.err("number out of f64 range"));
        }
        Ok(Json::Num(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(doc: &str) -> (Json, String) {
        let v = Json::parse(doc).expect("parse");
        let s = v.to_json_string().expect("write");
        let v2 = Json::parse(&s).expect("reparse");
        assert_eq!(v, v2, "roundtrip changed the value for {doc}");
        (v, s)
    }

    #[test]
    fn parse_and_roundtrip_basics() {
        let docs = [
            r#"{}"#,
            r#"[]"#,
            r#"null"#,
            r#"true"#,
            r#"0"#,
            r#"-0"#,
            r#"-1.25"#,
            r#"1e308"#,
            r#"-2.5e-7"#,
            r#"[1,2,3]"#,
            r#""hello""#,
            r#"{"a":1,"b":[true,null,"x"]}"#,
            r#" { "a" : [ 1 , 2 ] } "#,
            r#"{"nested":{"deep":{"deeper":[[[]]]}}}"#,
        ];
        for d in docs {
            roundtrip(d);
        }
    }

    #[test]
    fn escapes_and_unicode() {
        let (v, s) = roundtrip(r#""a\"b\\c\/\b\f\n\r\t呀""#);
        assert_eq!(v.as_str().unwrap(), "a\"b\\c/\u{08}\u{0c}\n\r\t呀");
        assert!(s.contains("\\\""));

        // \u escapes, incl. a surrogate pair (U+1F600).
        let (v, _) = roundtrip(r#""A😀Z""#);
        assert_eq!(v.as_str().unwrap(), "A\u{1F600}Z");

        let (v, _) = roundtrip(r#""😀""#);
        assert_eq!(v.as_str().unwrap(), "\u{1F600}");

        let (v, _) = roundtrip(r#""᐀ ᛮ""#); // raw non-ASCII passes through
        assert_eq!(v.as_str().unwrap(), "᐀ ᛮ");
    }


    #[test]
    fn control_chars_are_escaped_in_output() {
        let s = Json::str("a\u{01}b").to_json_string().unwrap();
        assert_eq!(s, "\"a\\u0001b\"");
    }

    #[test]
    fn numbers_roundtrip_exactly() {
        // Rust f64 Display is shortest-round-trip; verify parse(write(v)) is
        // bit-identical across magnitudes.
        for x in [
            0.0f64,
            -0.0,
            1.0,
            0.5,
            1e-9,
            123456789.125,
            2.5e-7,
            1e308,
            -4.75e15,
            9007199254740992.0, // 2^53 exactly
        ] {
            let s = Json::Num(x).to_json_string().unwrap();
            let back = Json::parse(&s).unwrap().as_f64().unwrap();
            assert_eq!(back.to_bits(), x.to_bits(), "value {x} via {s}");
        }
        // Integral values print without a decimal point.
        assert_eq!(Json::Num(42.0).to_json_string().unwrap(), "42");
        assert_eq!(Json::Num(-7.0).to_json_string().unwrap(), "-7");
    }

    #[test]
    fn object_lookup_last_wins_and_accessors() {
        let v = Json::parse(r#"{"a":1,"b":2,"a":3,"arr":[10,20]}"#).unwrap();
        assert_eq!(v.get("a").and_then(|x| x.as_u64()), Some(3));
        assert_eq!(v.get("b").and_then(|x| x.as_u64()), Some(2));
        assert_eq!(v.get("missing"), None);
        let arr = v.get("arr").unwrap();
        assert_eq!(arr.idx(0).and_then(|x| x.as_u64()), Some(10));
        assert_eq!(arr.idx(1).and_then(|x| x.as_u64()), Some(20));
        assert_eq!(arr.idx(2), None);
        assert_eq!(v.idx(0), None); // root is an object, not an array
        assert!(v.get("arr").unwrap().as_str().is_none());
        assert_eq!(v.as_obj().unwrap().len(), 4);
    }

    #[test]
    fn writer_rejects_nonfinite() {
        assert!(Json::Num(f64::NAN).to_json_string().is_err());
        assert!(Json::Num(f64::INFINITY).to_json_string().is_err());
    }

    #[test]
    fn malformed_documents_error_with_position() {
        let bad = [
            "",
            "   ",
            "{",
            "}",
            "[1,",
            "[1,]",
            "{\"a\" 1}",
            "{\"a\":}",
            "{\"a\":1,}",
            "{\"a\":1 \"b\":2}",
            "tru",
            "nul",
            "+1",
            "01",
            "1.",
            ".5",
            "1e",
            "1e+",
            "-",
            "\"unterminated",
            "\"bad\\q\"",
            "\"\\u12\"",
            "\"\\uD800x\"",        // lone high surrogate, no pairing \u
            "1 2",
            "[1] trailing",
        ];
        for b in bad {
            let err = Json::parse(b).unwrap_err();
            // Errors must carry a position inside the document.
            assert!(err.pos <= b.len(), "pos {} > len {} for {b:?}", err.pos, b.len());
        }
    }

    #[test]
    fn deep_nesting_is_rejected() {
        let mut doc = String::new();
        for _ in 0..200 {
            doc.push('[');
        }
        assert!(Json::parse(&doc).is_err());
        // Just under the cap parses fine.
        let mut ok = String::new();
        for _ in 0..100 {
            ok.push('[');
        }
        for _ in 0..100 {
            ok.push(']');
        }
        assert!(Json::parse(&ok).is_ok());
    }

    #[test]
    fn overflow_number_rejected() {
        assert!(Json::parse("1e999").is_err());
        assert!(Json::parse("-1e999").is_err());
    }
}
