//! The `.lbit` v1 on-disk specification.
//!
//! ```text
//! offset  size                field
//! ─────── ─────────────────── ─────────────────────────────────────────────
//!      0   4                  magic "LBIT"
//!      4   4                  format_version  u32 LE (== 1)
//!      8   8                  meta_len        u64 LE (JSON metadata bytes)
//!     16   4                  tensor_count    u32 LE
//!     20   4                  flags           u32 LE (reserved, 0)
//!     24   8                  data_begin      u64 LE (absolute, 64-aligned)
//!     32   meta_len            JSON metadata (UTF-8)
//!    ...                      tensor directory: tensor_count × 64-byte entries
//!    ...                      zero padding up to data_begin
//! data_begin …                tensor payloads, every offset 64-byte aligned
//! ```
//!
//! The JSON metadata carries the architecture config (Llama-2/3, Qwen3
//! fields), the LittleBit `num_paths` / per-projection ranks, the stored
//! `embed`/`head` dtypes, and the tensor **names in directory order** — names
//! are authoritative; the per-entry FNV-1a hash is a corruption probe.
//!
//! Directory entry (64 bytes, little-endian throughout):
//!
//! ```text
//!   0  u64  name_hash   FNV-1a 64 of the tensor name
//!   8  u32  dtype code  (see [`dtype_code`])
//!  12  u32  ndims       1 or 2
//!  16  u64  offset      absolute, 64-byte aligned
//!  24  u64  nbytes      stored bytes (validated against dims)
//!  32  u64  n_elems     scalar count (stored bits for Bit1) — cross-check
//!  40  u64  dim0        rows (Bit1/F16/Q8 matrices) or length (1-D)
//!  48  u64  dim1        columns; 0 encodes a one-dimensional tensor
//!  56  u64  reserved    0
//! ```
//!
//! All integers are little-endian. Bit1 tensors use the engine-wide LSB-first
//! packing convention with column counts padded to multiples of 64, so the
//! row stride is exactly `dim1 / 8` bytes and `nbytes == dim0 * dim1 / 8`.

use littlebit_core::DType;

/// File magic bytes.
pub const MAGIC: [u8; 4] = *b"LBIT";
/// On-disk format version.
pub const FORMAT_VERSION: u32 = 1;
/// Every tensor payload offset is aligned to this many bytes.
pub const TENSOR_ALIGNMENT: u64 = 64;
/// Fixed header size.
pub const HEADER_BYTES: usize = 32;
/// Tensor directory entry size.
pub const ENTRY_BYTES: usize = 64;
/// Bit1 column counts must be multiples of 64 (kernel alignment contract).
pub const BIT1_COL_MULTIPLE: u64 = 64;

// ---- dtype codes ----------------------------------------------------------

/// Numeric dtype code stored in directory entries.
pub const DT_F32: u32 = 0;
pub const DT_F16: u32 = 1;
pub const DT_BF16: u32 = 2;
pub const DT_Q8_0: u32 = 3;
pub const DT_BIT1: u32 = 4;

/// Map a [`DType`] to its on-disk code.
pub const fn dtype_code(dt: DType) -> u32 {
    match dt {
        DType::F32 => DT_F32,
        DType::F16 => DT_F16,
        DType::BF16 => DT_BF16,
        DType::Q8_0 => DT_Q8_0,
        DType::Bit1 => DT_BIT1,
    }
}

/// Inverse of [`dtype_code`].
pub fn dtype_from_code(code: u32) -> Result<DType, String> {
    match code {
        DT_F32 => Ok(DType::F32),
        DT_F16 => Ok(DType::F16),
        DT_BF16 => Ok(DType::BF16),
        DT_Q8_0 => Ok(DType::Q8_0),
        DT_BIT1 => Ok(DType::Bit1),
        _ => Err(format!("unknown dtype code {code}")),
    }
}

/// Round `n` up to the next multiple of [`TENSOR_ALIGNMENT`].
pub const fn align64(n: u64) -> u64 {
    (n + TENSOR_ALIGNMENT - 1) & !(TENSOR_ALIGNMENT - 1)
}

/// FNV-1a 64-bit hash of a tensor name (corruption probe, not authoritative).
pub fn fnv1a64(name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in name.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Fixed header fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedHeader {
    pub meta_len: u64,
    pub tensor_count: u32,
    pub flags: u32,
    pub data_begin: u64,
}

/// Serialize the fixed 32-byte header.
pub fn serialize_header(h: &FixedHeader) -> [u8; HEADER_BYTES] {
    let mut b = [0u8; HEADER_BYTES];
    b[0..4].copy_from_slice(&MAGIC);
    b[4..8].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    b[8..16].copy_from_slice(&h.meta_len.to_le_bytes());
    b[16..20].copy_from_slice(&h.tensor_count.to_le_bytes());
    b[20..24].copy_from_slice(&h.flags.to_le_bytes());
    b[24..32].copy_from_slice(&h.data_begin.to_le_bytes());
    b
}

/// Parse the fixed 32-byte header. `data_begin == align64(32 + meta_len +
/// 64 * tensor_count)` is enforced strictly (the writer guarantees it, so a
/// mismatch means corruption).
pub fn parse_header(bytes: &[u8]) -> Result<FixedHeader, String> {
    if bytes.len() < HEADER_BYTES {
        return Err(format!(
            "file too small for fixed header: {} bytes",
            bytes.len()
        ));
    }
    if bytes[0..4] != MAGIC {
        return Err("bad magic: not an .lbit file".to_string());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != FORMAT_VERSION {
        return Err(format!("unsupported format version {version} (want {FORMAT_VERSION})"));
    }
    let meta_len = u64_from_le(&bytes[8..16]);
    let tensor_count = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let flags = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let data_begin = u64_from_le(&bytes[24..32]);
    if flags != 0 {
        return Err(format!("unsupported header flags {flags:#x}"));
    }
    let dir_end = HEADER_BYTES as u64 + meta_len + ENTRY_BYTES as u64 * tensor_count as u64;
    let expect_data_begin = align64(dir_end);
    if data_begin != expect_data_begin {
        return Err(format!(
            "data_begin {data_begin} != align64({dir_end}) = {expect_data_begin}"
        ));
    }
    Ok(FixedHeader {
        meta_len,
        tensor_count,
        flags,
        data_begin,
    })
}

/// One tensor directory entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorEntry {
    pub name_hash: u64,
    pub dtype: DType,
    pub ndims: u32,
    pub offset: u64,
    pub nbytes: u64,
    pub n_elems: u64,
    pub dim0: u64,
    pub dim1: u64,
}

impl TensorEntry {
    /// Build a checked entry. `nbytes` / `n_elems` are derived from the
    /// dtype and dims (see [`stored_nbytes`]); padding invariants (Bit1
    /// column multiple of 64) are enforced here.
    pub fn new(
        name_hash: u64,
        dtype: DType,
        dim0: u64,
        dim1: u64,
        offset: u64,
    ) -> Result<Self, String> {
        let ndims: u32 = if dim1 == 0 { 1 } else { 2 };
        if dim0 == 0 {
            return Err("tensor dim0 must be ≥ 1".to_string());
        }
        let nbytes = stored_nbytes(dtype, dim0, dim1)?;
        let n_elems = match dtype {
            DType::Bit1 => dim0 * dim1, // stored (padded) bits
            _ => scalar_elems(dim0, dim1),
        };
        Ok(Self {
            name_hash,
            dtype,
            ndims,
            offset,
            nbytes,
            n_elems,
            dim0,
            dim1,
        })
    }

    pub fn to_bytes(&self) -> [u8; ENTRY_BYTES] {
        let mut b = [0u8; ENTRY_BYTES];
        b[0..8].copy_from_slice(&self.name_hash.to_le_bytes());
        b[8..12].copy_from_slice(&dtype_code(self.dtype).to_le_bytes());
        b[12..16].copy_from_slice(&self.ndims.to_le_bytes());
        b[16..24].copy_from_slice(&self.offset.to_le_bytes());
        b[24..32].copy_from_slice(&self.nbytes.to_le_bytes());
        b[32..40].copy_from_slice(&self.n_elems.to_le_bytes());
        b[40..48].copy_from_slice(&self.dim0.to_le_bytes());
        b[48..56].copy_from_slice(&self.dim1.to_le_bytes());
        // bytes 56..64 stay zero (reserved)
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < ENTRY_BYTES {
            return Err("truncated tensor entry".to_string());
        }
        let name_hash = u64_from_le(&b[0..8]);
        let dtype = dtype_from_code(u32::from_le_bytes([b[8], b[9], b[10], b[11]]))?;
        let ndims = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
        let offset = u64_from_le(&b[16..24]);
        let nbytes = u64_from_le(&b[24..32]);
        let n_elems = u64_from_le(&b[32..40]);
        let dim0 = u64_from_le(&b[40..48]);
        let dim1 = u64_from_le(&b[48..56]);
        let reserved = u64_from_le(&b[56..64]);
        if reserved != 0 {
            return Err(format!("nonzero reserved field {reserved:#x} in entry"));
        }
        if ndims != if dim1 == 0 { 1 } else { 2 } {
            return Err(format!("ndims {ndims} inconsistent with dims ({dim0}, {dim1})"));
        }
        // nbytes / n_elems must agree with the derivation from dims.
        let want = stored_nbytes(dtype, dim0, dim1)?;
        if nbytes != want {
            return Err(format!(
                "entry nbytes {nbytes} != derived {want} for dtype {dtype} dims ({dim0},{dim1})"
            ));
        }
        let want_elems = match dtype {
            DType::Bit1 => dim0 * dim1,
            _ => scalar_elems(dim0, dim1),
        };
        if n_elems != want_elems {
            return Err(format!("entry n_elems {n_elems} != derived {want_elems}"));
        }
        Ok(Self {
            name_hash,
            dtype,
            ndims,
            offset,
            nbytes,
            n_elems,
            dim0,
            dim1,
        })
    }
}

/// Number of scalar elements implied by dims (`dim1 == 0` encodes 1-D).
fn scalar_elems(dim0: u64, dim1: u64) -> u64 {
    if dim1 == 0 {
        dim0
    } else {
        dim0 * dim1
    }
}

/// Stored byte size implied by dtype + dims, enforcing format invariants:
/// * `Bit1`: `dim1` must be a positive multiple of 64; rows are packed
///   LSB-first with stride `dim1 / 8` (no row padding — the 64-multiple makes
///   the byte stride already u64-aligned).
/// * `Q8_0`: blocks of 32 along the last (contiguous) dimension.
pub fn stored_nbytes(dtype: DType, dim0: u64, dim1: u64) -> Result<u64, String> {
    if dim0 == 0 {
        return Err("tensor dim0 must be ≥ 1".to_string());
    }
    match dtype {
        DType::F32 => Ok(scalar_elems(dim0, dim1) * 4),
        DType::F16 | DType::BF16 => Ok(scalar_elems(dim0, dim1) * 2),
        DType::Bit1 => {
            if dim1 == 0 {
                return Err("Bit1 tensors must be 2-D (rows × cols_bits)".to_string());
            }
            if dim1 % BIT1_COL_MULTIPLE != 0 {
                return Err(format!(
                    "Bit1 columns ({dim1}) must be a multiple of {BIT1_COL_MULTIPLE}"
                ));
            }
            Ok(dim0 * dim1 / 8)
        }
        DType::Q8_0 => {
            let blocks = if dim1 == 0 {
                dim0.div_ceil(littlebit_core::Q8_0_BLOCK as u64)
            } else {
                dim0 * dim1.div_ceil(littlebit_core::Q8_0_BLOCK as u64)
            };
            Ok(blocks * littlebit_core::Q8_0_BLOCK_BYTES as u64)
        }
    }
}

#[inline]
fn u64_from_le(b: &[u8]) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[..8]);
    u64::from_le_bytes(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip_and_strictness() {
        let h = FixedHeader {
            meta_len: 100,
            tensor_count: 3,
            flags: 0,
            // align64(32 + 100 + 192) = align64(324) = 384
            data_begin: 384,
        };
        let b = serialize_header(&h);
        let back = parse_header(&b).unwrap();
        assert_eq!(back, h);

        // Bad magic / version / flags / data_begin all rejected.
        let mut bad = b;
        bad[0] = b'X';
        assert!(parse_header(&bad).is_err());
        let mut bad = b;
        bad[4] = 9;
        assert!(parse_header(&bad).is_err());
        let mut bad = b;
        bad[20] = 1; // flags
        assert!(parse_header(&bad).is_err());
        let mut bad = b;
        bad[24] += 1; // data_begin off by one
        assert!(parse_header(&bad).is_err());
        assert!(parse_header(&b[..20]).is_err());
    }

    #[test]
    fn entry_roundtrip_and_derivation() {
        let e = TensorEntry::new(
            fnv1a64("model.layers.0.self_attn.q_proj.U_b.0"),
            DType::Bit1,
            4096,
            128,
            0x1_0000,
        )
        .unwrap();
        assert_eq!(e.ndims, 2);
        assert_eq!(e.nbytes, 4096 * 128 / 8);
        assert_eq!(e.n_elems, 4096 * 128);
        let back = TensorEntry::from_bytes(&e.to_bytes()).unwrap();
        assert_eq!(back, e);

        // Q8_0 with a non-multiple-of-32 tail still rounds up to full blocks.
        let q = TensorEntry::new(1, DType::Q8_0, 7, 65, 0).unwrap();
        assert_eq!(q.nbytes, 7 * 3 * littlebit_core::Q8_0_BLOCK_BYTES as u64);

        // Bit1 with cols not a multiple of 64 is rejected.
        assert!(TensorEntry::new(1, DType::Bit1, 8, 63, 0).is_err());
        // 1-D Bit1 rejected.
        assert!(TensorEntry::new(1, DType::Bit1, 8, 0, 0).is_err());
        // Zero rows rejected.
        assert!(TensorEntry::new(1, DType::F16, 0, 0, 0).is_err());
        // 1-D F16 fine: nbytes == dim0 * 2.
        let f = TensorEntry::new(1, DType::F16, 4096, 0, 0).unwrap();
        assert_eq!(f.nbytes, 8192);
        assert_eq!(f.n_elems, 4096);

        // Corrupted entry bytes are caught by the derived-field checks.
        let mut bytes = e.to_bytes();
        bytes[24] ^= 0xFF; // break nbytes
        assert!(TensorEntry::from_bytes(&bytes).is_err());
    }

    #[test]
    fn fnv1a_known_values() {
        // 16-bit FNV-1a of "foobar" is 0x31f0; 64-bit basis/prime math:
        assert_eq!(fnv1a64(""), 0xcbf2_9ce4_8422_2325);
        assert_ne!(fnv1a64("a"), fnv1a64("b"));
        assert_ne!(fnv1a64("U_b.0"), fnv1a64("U_b.1"));
    }

    #[test]
    fn dtype_code_roundtrip() {
        for dt in [DType::F32, DType::F16, DType::BF16, DType::Q8_0, DType::Bit1] {
            assert_eq!(dtype_from_code(dtype_code(dt)).unwrap(), dt);
        }
        assert!(dtype_from_code(99).is_err());
    }
}
