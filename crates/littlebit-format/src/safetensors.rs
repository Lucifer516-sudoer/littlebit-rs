//! HuggingFace `safetensors` parsing (reader) and emission (writer), used by
//! the converter and its tests.
//!
//! Format: `8-byte LE header length | JSON header | tensor data`. The header
//! maps `name → {"dtype", "shape", "data_offsets": [begin, end)}` (offsets
//! relative to the end of the header). `__metadata__` is a special key we
//! skip. Shards are all mappable; tensors are read zero-copy out of them.

use crate::json::Json;
use crate::LbitError;
use littlebit_core::fp::{bf16_bits_to_f32, f16_bits_to_f32};
use littlebit_core::mmap::MmapBytes;
use std::collections::BTreeMap;
use std::path::Path;

/// safetensors dtypes we understand.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SfDType {
    Bool,
    U8,
    I8,
    F16,
    BF16,
    F32,
    F64,
    I16,
    I32,
    /// Unsigned 32-bit — the packed-word storage real
    /// `SamsungLabs/LittleBit` checkpoints ship (`U_packed` / `V_packed`).
    U32,
    I64,
    U64,
}

impl std::fmt::Display for SfDType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl SfDType {
    pub fn bytes_per_elem(self) -> usize {
        match self {
            SfDType::Bool | SfDType::U8 | SfDType::I8 => 1,
            SfDType::F16 | SfDType::BF16 | SfDType::I16 => 2,
            SfDType::F32 | SfDType::I32 | SfDType::U32 => 4,
            SfDType::F64 | SfDType::I64 | SfDType::U64 => 8,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            SfDType::Bool => "BOOL",
            SfDType::U8 => "U8",
            SfDType::I8 => "I8",
            SfDType::F16 => "F16",
            SfDType::BF16 => "BF16",
            SfDType::F32 => "F32",
            SfDType::F64 => "F64",
            SfDType::I16 => "I16",
            SfDType::I32 => "I32",
            SfDType::U32 => "U32",
            SfDType::I64 => "I64",
            SfDType::U64 => "U64",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "BOOL" => SfDType::Bool,
            "U8" => SfDType::U8,
            "I8" => SfDType::I8,
            "F16" => SfDType::F16,
            "BF16" => SfDType::BF16,
            "F32" => SfDType::F32,
            "F64" => SfDType::F64,
            "I16" => SfDType::I16,
            "I32" => SfDType::I32,
            "U32" => SfDType::U32,
            "I64" => SfDType::I64,
            "U64" => SfDType::U64,
            _ => return None,
        })
    }
}

/// One tensor described by a safetensors header.
#[derive(Clone, Debug)]
pub struct SfTensor {
    pub dtype: SfDType,
    pub shape: Vec<u64>,
    pub begin: u64,
    pub end: u64,
    /// Index of the backing shard in [`Safetensors::shards`].
    pub shard: usize,
}

/// Real `SamsungLabs/LittleBit` packed-bit → sign mapping: **`bit == 1 → −1`,
/// `bit == 0 → +1`** — deliberately the OPPOSITE of the engine-internal
/// `.lbit` convention (`littlebit_core::bitpacking::bit_to_sign_i8`, where
/// bit 1 is +1).
///
/// Their reference `quantization/utils/binary_packer.py` is unambiguous:
/// packing does `bits = ((1 - x) // 2)` (−1 → bit 1, +1 → bit 0, padding is
/// +1 → bit 0) and unpacking returns `(1 − 2·bit)`. Every sign read out of
/// an `I32`/`U32`-packed HF tensor must use THIS mapping; the converter then
/// re-packs the signs into the engine convention for `.lbit` storage
/// ("bridge, don't blend" the two conventions).
#[inline]
const fn packed_bit_to_sign_i8(bit: u8) -> i8 {
    if bit & 1 == 1 {
        -1
    } else {
        1
    }
}

impl SfTensor {
    pub fn n_elems(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// All shards of a HuggingFace checkpoint, headers parsed, payloads mappable.
pub struct Safetensors {
    shards: Vec<MmapBytes>,
    tensors: BTreeMap<String, SfTensor>,
}

impl Safetensors {
    /// Open every `*.safetensors` file in `dir` (single-file or sharded).
    pub fn open_dir(dir: &Path) -> Result<Self, LbitError> {
        let mut paths: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
            .map_err(LbitError::Io)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.ends_with(".safetensors"))
                    .unwrap_or(false)
            })
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(LbitError::Malformed(format!(
                "no .safetensors files found in {}",
                dir.display()
            )));
        }
        let mut shards = Vec::new();
        let mut tensors = BTreeMap::new();
        for (si, p) in paths.iter().enumerate() {
            let bytes = MmapBytes::from_path(p)?;
            let hdr = Self::parse_header_bytes(bytes.as_bytes())?;
            for (name, t) in hdr {
                let mut t = t;
                t.shard = si;
                if tensors.insert(name.clone(), t).is_some() {
                    return Err(LbitError::Malformed(format!(
                        "duplicate tensor name '{name}' across shards"
                    )));
                }
            }
            shards.push(bytes);
        }
        Ok(Self { shards, tensors })
    }

    /// Open a single safetensors file.
    pub fn open_file(path: &Path) -> Result<Self, LbitError> {
        let bytes = MmapBytes::from_path(path)?;
        let hdr = Self::parse_header_bytes(bytes.as_bytes())?;
        let tensors = hdr
            .into_iter()
            .map(|(name, mut t)| {
                t.shard = 0;
                (name, t)
            })
            .collect();
        Ok(Self {
            shards: vec![bytes],
            tensors,
        })
    }

    fn parse_header_bytes(raw: &[u8]) -> Result<Vec<(String, SfTensor)>, LbitError> {
        if raw.len() < 8 {
            return Err(LbitError::Malformed("safetensors file < 8 bytes".into()));
        }
        let hdr_len = u64::from_le_bytes([raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]]);
        let hdr_len = hdr_len as usize;
        if hdr_len == 0 || hdr_len > (64 << 20) {
            return Err(LbitError::Malformed(format!(
                "implausible safetensors header length {hdr_len}"
            )));
        }
        let hdr_end = 8 + hdr_len;
        if raw.len() < hdr_end {
            return Err(LbitError::Malformed(
                "safetensors header extends past EOF".into(),
            ));
        }
        let hdr_str = std::str::from_utf8(&raw[8..hdr_end])
            .map_err(|_| LbitError::Malformed("safetensors header is not UTF-8".into()))?;
        let json = crate::json::Json::parse(hdr_str)?;
        let obj = json
            .as_obj()
            .ok_or_else(|| LbitError::Malformed("safetensors header must be an object".into()))?;
        let data_region = raw.len() as u64 - hdr_end as u64;
        let mut out = Vec::new();
        for (name, tv) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dt = tv
                .get("dtype")
                .and_then(|x| x.as_str())
                .and_then(SfDType::from_name)
                .ok_or_else(|| {
                    LbitError::Malformed(format!("tensor '{name}': unsupported dtype"))
                })?;
            let shape: Vec<u64> = tv
                .get("shape")
                .and_then(|x| x.as_arr())
                .map(|a| a.iter().filter_map(|d| d.as_u64()).collect())
                .unwrap_or_default();
            let offs = tv
                .get("data_offsets")
                .and_then(|x| x.as_arr())
                .ok_or_else(|| {
                    LbitError::Malformed(format!("tensor '{name}': missing data_offsets"))
                })?;
            let (Some(b), Some(e)) = (
                offs.first().and_then(|d| d.as_u64()),
                offs.get(1).and_then(|d| d.as_u64()),
            ) else {
                return Err(LbitError::Malformed(format!(
                    "tensor '{name}': malformed data_offsets"
                )));
            };
            if e < b || e > data_region {
                return Err(LbitError::Malformed(format!(
                    "tensor '{name}': offsets [{b},{e}) outside data region {data_region}"
                )));
            }
            out.push((
                name.clone(),
                SfTensor {
                    dtype: dt,
                    shape,
                    begin: b,
                    end: e,
                    shard: usize::MAX,
                },
            ));
        }
        Ok(out)
    }

    /// All tensor names (sorted).
    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    pub fn info(&self, name: &str) -> Option<&SfTensor> {
        self.tensors.get(name)
    }

    /// Raw payload bytes of a tensor.
    pub fn read_bytes<'a>(&'a self, name: &str) -> Result<&'a [u8], LbitError> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| LbitError::Malformed(format!("no safetensor '{name}'")))?;
        let raw = self.shards[t.shard].as_bytes();
        let base = 8u64 + Self::header_len_of(raw)? as u64;
        let s = (base + t.begin) as usize;
        let e = (base + t.end) as usize;
        Ok(&raw[s..e])
    }

    fn header_len_of(raw: &[u8]) -> Result<usize, LbitError> {
        if raw.len() < 8 {
            return Err(LbitError::Malformed("safetensors shard < 8 bytes".into()));
        }
        Ok(u64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]) as usize)
    }

    /// Read a tensor as `f32` values (F32/F16/BF16/F64 supported).
    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>, LbitError> {
        let t = self.info(name).ok_or_else(|| {
            LbitError::Malformed(format!("no safetensor '{name}'"))
        })?;
        let bytes = self.read_bytes(name)?;
        let n = t.n_elems() as usize;
        match t.dtype {
            SfDType::F32 => {
                let mut v = Vec::with_capacity(n);
                for i in 0..n {
                    v.push(f32::from_le_bytes([
                        bytes[i * 4],
                        bytes[i * 4 + 1],
                        bytes[i * 4 + 2],
                        bytes[i * 4 + 3],
                    ]));
                }
                Ok(v)
            }
            SfDType::F16 => {
                let mut v = Vec::with_capacity(n);
                for i in 0..n {
                    let b = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                    v.push(f16_bits_to_f32(b));
                }
                Ok(v)
            }
            SfDType::BF16 => {
                let mut v = Vec::with_capacity(n);
                for i in 0..n {
                    let b = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                    v.push(bf16_bits_to_f32(b));
                }
                Ok(v)
            }
            SfDType::F64 => {
                let mut v = Vec::with_capacity(n);
                for i in 0..n {
                    let mut a = [0u8; 8];
                    a.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
                    v.push(f64::from_le_bytes(a) as f32);
                }
                Ok(v)
            }
            other => Err(LbitError::Malformed(format!(
                "tensor '{name}': cannot read {other} as f32"
            ))),
        }
    }

    /// Read a tensor of integer dtype as `i64` values. `I64` / `U64` are
    /// native; narrower integer dtypes are widened. Float dtypes are
    /// rejected. The `*_shape` companions shipped by real
    /// `SamsungLabs/LittleBit` checkpoints are `I64` `[rows, cols]` pairs —
    /// the exact *unpadded* logical dimensions of the sibling `*_packed`
    /// tensor.
    pub fn read_i64_vec(&self, name: &str) -> Result<Vec<i64>, LbitError> {
        let t = self.info(name).ok_or_else(|| {
            LbitError::Malformed(format!("no safetensor '{name}'"))
        })?;
        let bytes = self.read_bytes(name)?;
        let n = t.n_elems() as usize;
        let mut v = Vec::with_capacity(n);
        match t.dtype {
            SfDType::I64 => {
                for i in 0..n {
                    let mut a = [0u8; 8];
                    a.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
                    v.push(i64::from_le_bytes(a));
                }
            }
            SfDType::U64 => {
                for i in 0..n {
                    let mut a = [0u8; 8];
                    a.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
                    v.push(u64::from_le_bytes(a) as i64);
                }
            }
            SfDType::I32 => {
                for i in 0..n {
                    let b = &bytes[i * 4..i * 4 + 4];
                    v.push(i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64);
                }
            }
            SfDType::U32 => {
                for i in 0..n {
                    let b = &bytes[i * 4..i * 4 + 4];
                    v.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64);
                }
            }
            SfDType::I16 => {
                for i in 0..n {
                    let b = &bytes[i * 2..i * 2 + 2];
                    v.push(i16::from_le_bytes([b[0], b[1]]) as i64);
                }
            }
            SfDType::U8 => {
                for &b in &bytes[..n] {
                    v.push(b as i64);
                }
            }
            SfDType::I8 => {
                for &b in &bytes[..n] {
                    v.push(b as i8 as i64);
                }
            }
            SfDType::Bool => {
                for &b in &bytes[..n] {
                    v.push((b != 0) as i64);
                }
            }
            other => {
                return Err(LbitError::Malformed(format!(
                    "tensor '{name}': cannot read {other} as i64"
                )))
            }
        }
        Ok(v)
    }

    /// Unpack an `I32`/`U32`-packed 2-D binary matrix — the storage real
    /// `SamsungLabs/LittleBit` checkpoints ship for `U_packed` / `V_packed` /
    /// `U_R_packed` / `V_R_packed` — given the exact *unpadded* logical
    /// dimensions `(rows, logical_cols)` from the companion `*_shape`
    /// tensor (read via [`Self::read_i64_vec`]).
    ///
    /// Each row occupies `ceil(logical_cols / 32)` little-endian `i32` words
    /// packed LSB-first: logical bit `k` of word `w` is
    /// `(word >> (k & 31)) & 1`, mapped `1 → −1`, `0 → +1` — the *real*
    /// packer's polarity ([`packed_bit_to_sign_i8`]). Bits of the final word
    /// beyond `logical_cols` are padding and are **trimmed**, so the result
    /// has exactly `rows × logical_cols` signs in row-major order.
    pub fn read_packed_signs_2d(
        &self,
        name: &str,
        rows: u64,
        logical_cols: u64,
    ) -> Result<Vec<i8>, LbitError> {
        let t = self.info(name).ok_or_else(|| {
            LbitError::Malformed(format!("no safetensor '{name}'"))
        })?;
        if !matches!(t.dtype, SfDType::I32 | SfDType::U32) {
            return Err(LbitError::Malformed(format!(
                "tensor '{name}': {} is not an I32/U32 packed sign tensor",
                t.dtype
            )));
        }
        if rows == 0 || logical_cols == 0 {
            return Err(LbitError::Malformed(format!(
                "tensor '{name}': degenerate unpacked shape ({rows}, {logical_cols})"
            )));
        }
        let words_per_row = logical_cols.div_ceil(32);
        let want_words = rows
            .checked_mul(words_per_row)
            .ok_or_else(|| LbitError::Malformed(format!(
                "tensor '{name}': rows × words overflow ({rows} × {words_per_row})"
            )))?;
        // Stored layout must be the 2-D [rows, words_per_row] matrix (the
        // shape the packer emits) or its flat 1-D equivalent.
        match t.shape.as_slice() {
            [r, w] if *r == rows && *w == words_per_row => {}
            [n] if *n == want_words => {}
            other => {
                return Err(LbitError::Malformed(format!(
                    "tensor '{name}': stored shape {other:?} does not match \
                     [{rows}, {words_per_row}] words for logical ({rows}, {logical_cols})"
                )))
            }
        }
        let bytes = self.read_bytes(name)?;
        let want_bytes = want_words as usize * 4;
        if bytes.len() < want_bytes {
            return Err(LbitError::Malformed(format!(
                "tensor '{name}': {want_words} packed words need {want_bytes} bytes, got {}",
                bytes.len()
            )));
        }
        let mut signs = Vec::with_capacity((rows * logical_cols) as usize);
        for row in 0..rows as usize {
            for w in 0..words_per_row as usize {
                let i = (row * words_per_row as usize + w) * 4;
                let word = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
                for k in 0..32u32 {
                    let col = w as u64 * 32 + k as u64;
                    if col >= logical_cols {
                        break; // trim tail padding bits
                    }
                    signs.push(packed_bit_to_sign_i8(((word >> k) & 1) as u8));
                }
            }
        }
        Ok(signs)
    }

    /// Read a `{±1}` sign tensor (BOOL 0/1, integer, or float ±1 storage).
    /// Returns `(shape, signs)` with signs in stored (row-major) order.
    ///
    /// `I32` (or `U32`) tensors are interpreted as **bit-packed** storage of
    /// real `SamsungLabs/LittleBit` checkpoints: each `i32` word packs 32
    /// sign bits LSB-first (logical bit `k` of word `w` is
    /// `(word >> k) & 1`, words in order along the last dimension) with the
    /// real packer's polarity `bit == 1 → −1`, `bit == 0 → +1`
    /// ([`packed_bit_to_sign_i8`]). The returned shape is the *unpacked*
    /// logical shape: the last dimension (the only one, for 1-D) is scaled ×32
    /// — **without** companion `*_shape` information the trailing padding
    /// bits cannot be trimmed, so callers with a companion tensor should
    /// prefer [`Self::read_packed_signs_2d`].
    pub fn read_signs(&self, name: &str) -> Result<(Vec<u64>, Vec<i8>), LbitError> {
        let t = self.info(name).ok_or_else(|| {
            LbitError::Malformed(format!("no safetensor '{name}'"))
        })?;
        let bytes = self.read_bytes(name)?;
        let n = t.n_elems() as usize;
        let mut signs = Vec::with_capacity(n);
        match t.dtype {
            SfDType::I32 | SfDType::U32 => {
                const BITS_PER_WORD: usize = 32;
                let want_bytes = n * 4;
                if bytes.len() < want_bytes {
                    return Err(LbitError::Malformed(format!(
                        "tensor '{name}': {n} packed words need {want_bytes} bytes, got {}",
                        bytes.len()
                    )));
                }
                signs.reserve(n * BITS_PER_WORD);
                for w in 0..n {
                    let b = &bytes[w * 4..(w + 1) * 4];
                    let word = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    // LSB-first extraction — right shift only, the same
                    // sanctioned direction as every other unpacker in the
                    // engine (guards issue #21) — under the real packer's
                    // polarity (bit 1 → −1).
                    for k in 0..BITS_PER_WORD {
                        signs.push(packed_bit_to_sign_i8(((word >> k) & 1) as u8));
                    }
                }
                // Unpacked logical shape: last (or only) dim × 32.
                let mut shape = t.shape.clone();
                if shape.is_empty() {
                    return Err(LbitError::Malformed(format!(
                        "tensor '{name}': packed sign tensor must have a shape"
                    )));
                }
                let last = shape.len() - 1;
                shape[last] = t.shape[last] * BITS_PER_WORD as u64;
                return Ok((shape, signs));
            }
            SfDType::Bool | SfDType::U8 => {
                for &b in &bytes[..n] {
                    signs.push(if b != 0 { 1 } else { -1 });
                }
            }
            SfDType::I8 => {
                for &b in &bytes[..n] {
                    signs.push(if b as i8 > 0 { 1 } else { -1 });
                }
            }
            SfDType::I16 => {
                for i in 0..n {
                    let v = i16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                    signs.push(if v > 0 { 1 } else { -1 });
                }
            }
            SfDType::F16 => {
                for i in 0..n {
                    let b = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                    signs.push(if f16_bits_to_f32(b) > 0.0 { 1 } else { -1 });
                }
            }
            SfDType::BF16 => {
                for i in 0..n {
                    let b = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                    signs.push(if bf16_bits_to_f32(b) > 0.0 { 1 } else { -1 });
                }
            }
            SfDType::F32 => {
                for i in 0..n {
                    let f = f32::from_le_bytes([
                        bytes[i * 4],
                        bytes[i * 4 + 1],
                        bytes[i * 4 + 2],
                        bytes[i * 4 + 3],
                    ]);
                    signs.push(if f > 0.0 { 1 } else { -1 });
                }
            }
            other => {
                return Err(LbitError::Malformed(format!(
                    "tensor '{name}': cannot read {other} as signs"
                )))
            }
        }
        Ok((t.shape.clone(), signs))
    }
}

/// Write a safetensors file (used by tests and tooling). Data offsets are
/// 8-byte aligned, matching the reference format.
pub fn write_safetensors(
    path: &Path,
    tensors: &[(String, SfDType, Vec<u64>, Vec<u8>)],
) -> std::io::Result<()> {
    // Layout: sequential, each tensor start 8-aligned.
    let mut offset = 0u64;
    let mut entries = Vec::new();
    for (name, dtype, shape, data) in tensors {
        let align = offset.div_ceil(8) * 8;
        offset = align;
        let end = offset + data.len() as u64;
        entries.push((name.clone(), *dtype, shape.clone(), data, offset, end));
        offset = end;
    }
    // JSON header.
    let mut pairs = Vec::new();
    for (name, dtype, shape, _data, b, e) in &entries {
        let mut o = Vec::new();
        Json::push_obj(&mut o, "dtype", Json::str(dtype.as_str()));
        let dims: Vec<Json> = shape.iter().map(|&d| Json::num(d as f64)).collect();
        Json::push_obj(&mut o, "shape", Json::Arr(dims));
        Json::push_obj(
            &mut o,
            "data_offsets",
            Json::Arr(vec![Json::num(*b as f64), Json::num(*e as f64)]),
        );
        pairs.push((name.to_owned(), Json::obj(o)));
    }
    let header = Json::obj(pairs).to_json_string().map_err(|e| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())
    })?;
    let hdr_len = header.len() as u64;

    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(&hdr_len.to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    let mut cur = 0u64;
    for (_, _, _, data, b, _) in &entries {
        // Padding to the 8-aligned start.
        while cur < *b {
            f.write_all(&[0u8])?;
            cur += 1;
        }
        f.write_all(data)?;
        cur += data.len() as u64;
    }
    f.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpfile(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join("lbit-safetensors-test");
        std::fs::create_dir_all(&d).unwrap();
        d.join(name)
    }

    #[test]
    fn write_read_roundtrip() {
        let path = tmpfile("round.safetensors");
        let signs = [1i8, -1, 1, 1, -1, -1]; // 2×3
        let sign_bytes: Vec<u8> = signs.iter().map(|&s| if s > 0 { 1u8 } else { 0 }).collect();
        let f32s: Vec<f32> = vec![0.25, -0.5, 1.0];
        let f32_bytes: Vec<u8> = f32s.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f16s: Vec<u8> = [0x3C00u16, 0xBE00, 0x3D00] // 1.0, -1.5, 1.25
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect();

        write_safetensors(
            &path,
            &[
                (
                    "m.bin".into(),
                    SfDType::Bool,
                    vec![2, 3],
                    sign_bytes.clone(),
                ),
                (
                    "m.f32".into(),
                    SfDType::F32,
                    vec![3],
                    f32_bytes.clone(),
                ),
                ("m.f16".into(), SfDType::F16, vec![3], f16s.clone()),
            ],
        )
        .unwrap();

        let st = Safetensors::open_file(&path).unwrap();
        assert_eq!(st.names().count(), 3);

        let (shape, signs) = st.read_signs("m.bin").unwrap();
        assert_eq!(shape, vec![2, 3]);
        assert_eq!(signs, vec![1, -1, 1, 1, -1, -1]);

        let v = st.read_f32_vec("m.f32").unwrap();
        assert_eq!(v, vec![0.25, -0.5, 1.0]);

        let v = st.read_f32_vec("m.f16").unwrap();
        assert_eq!(v, vec![1.0, -1.5, 1.25]);

        assert!(st.read_signs("m.f32").is_ok()); // float signs also work
        assert!(st.read_f32_vec("missing").is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn multi_shard_open_dir() {
        let d = std::env::temp_dir().join("lbit-safetensors-test/shards");
        std::fs::create_dir_all(&d).unwrap();
        let a = vec![1u8, 2, 3, 4];
        let b = vec![5u8, 6, 7, 8];
        write_safetensors(
            &d.join("model-00001-of-00002.safetensors"),
            &[("a".into(), SfDType::U8, vec![4], a.clone())],
        )
        .unwrap();
        write_safetensors(
            &d.join("model-00002-of-00002.safetensors"),
            &[("b".into(), SfDType::U8, vec![4], b.clone())],
        )
        .unwrap();
        let st = Safetensors::open_dir(&d).unwrap();
        assert_eq!(st.read_bytes("a").unwrap(), &a[..]);
        assert_eq!(st.read_bytes("b").unwrap(), &b[..]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Real `SamsungLabs/LittleBit` packed-tensor reading: `read_i64_vec`
    /// for the I64 `*_shape` companions and `read_packed_signs_2d` for the
    /// I32/U32 word matrices — including tail-bit trimming and the real
    /// packer's polarity (`1 → −1`, `0 → +1`).
    #[test]
    fn packed_signs_and_i64_companions() {
        let path = tmpfile("packed.safetensors");
        // 3 rows × 70 logical cols → ceil(70/32) = 3 words per row, and the
        // final word holds only 70 − 64 = 6 logical bits (26 padding).
        let rows = 3usize;
        let cols = 70usize;
        // Deterministic signs; the packed words deliberately carry garbage
        // 1-bits in every tail position (the real packer pads +1 → bit 0, so
        // real files have zeros there — this proves trimming does not rely
        // on it).
        let signs: Vec<i8> = (0..rows * cols)
            .map(|i| if i % 3 == 0 { -1 } else { 1 })
            .collect();
        let mut words: Vec<u8> = Vec::new();
        for row in 0..rows {
            for w in 0..3usize {
                let mut word = 0u32;
                for k in 0..32u32 {
                    let col = w * 32 + k as usize;
                    if col < cols {
                        // Real packer: −1 → bit 1, +1 → bit 0.
                        if signs[row * cols + col] < 0 {
                            word |= 1 << k;
                        }
                    } else {
                        word |= 1 << k; // adversarial garbage tail bit
                    }
                }
                words.extend_from_slice(&word.to_le_bytes());
            }
        }
        // The exact same word matrix, stored a second time as U32.
        let shape_i64: Vec<u8> = [rows as i64, cols as i64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let shape_i32: Vec<u8> = [rows as i32, cols as i32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        write_safetensors(
            &path,
            &[
                (
                    "factor.U_packed".into(),
                    SfDType::I32,
                    vec![rows as u64, 3],
                    words.clone(),
                ),
                (
                    "factor.U_packed_u32".into(),
                    SfDType::U32,
                    vec![rows as u64, 3],
                    words.clone(),
                ),
                (
                    "factor.U_shape".into(),
                    SfDType::I64,
                    vec![2],
                    shape_i64.clone(),
                ),
                (
                    "factor.U_shape_i32".into(),
                    SfDType::I32,
                    vec![2],
                    shape_i32.clone(),
                ),
            ],
        )
        .unwrap();

        let st = Safetensors::open_file(&path).unwrap();

        // I64 companions.
        assert_eq!(
            st.read_i64_vec("factor.U_shape").unwrap(),
            vec![rows as i64, cols as i64]
        );
        // Narrower integer companions widen identically.
        assert_eq!(
            st.read_i64_vec("factor.U_shape_i32").unwrap(),
            vec![rows as i64, cols as i64]
        );
        // I32 packed words ARE integers: read_i64_vec must accept them.
        assert!(st.read_i64_vec("factor.U_packed").is_ok());

        // Exact-dims unpacking, both word dtypes, garbage tails trimmed.
        for name in ["factor.U_packed", "factor.U_packed_u32"] {
            let got = st.read_packed_signs_2d(name, rows as u64, cols as u64).unwrap();
            assert_eq!(got, signs, "{name}: signs must match the real-polarity unpack");
        }

        // Stored-layout mismatches are rejected rather than mis-unpacked:
        // 64 logical cols need 2 words/row, but the stored matrix has 3.
        assert!(st.read_packed_signs_2d("factor.U_packed", 3, 64).is_err());
        // 96 logical cols (3 full words/row) matches the stored layout.
        assert!(st.read_packed_signs_2d("factor.U_packed", 3, 96).is_ok());
        // A row-count mismatch is likewise rejected.
        assert!(st.read_packed_signs_2d("factor.U_packed", 4, 70).is_err());
        let _ = std::fs::remove_file(&path);
    }
}
