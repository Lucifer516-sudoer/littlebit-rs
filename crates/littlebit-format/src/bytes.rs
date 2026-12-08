//! Safe reinterpretation of (aligned) byte slices as `u16` / `u32` / `f32`
//! arrays — the zero-copy bridge between mmap'd `.lbit` payload regions and
//! the engine's scale views.

/// Reinterpret `bytes` as `&[u16]`. Requires even length and 2-byte pointer
/// alignment (guaranteed for `.lbit` tensors, whose offsets are 64-aligned
/// over an 8-aligned backing buffer).
pub fn bytes_as_u16(bytes: &[u8]) -> Result<&[u16], String> {
    if bytes.len() % 2 != 0 {
        return Err(format!("u16 view needs an even byte count, got {}", bytes.len()));
    }
    let p = bytes.as_ptr();
    if (p as usize) % 2 != 0 {
        return Err("u16 view needs 2-byte aligned storage".to_string());
    }
    // SAFETY: alignment and length checked above; every bit pattern is a
    // valid u16.
    Ok(unsafe { std::slice::from_raw_parts(p.cast::<u16>(), bytes.len() / 2) })
}

/// Reinterpret `bytes` as `&[u32]`.
pub fn bytes_as_u32(bytes: &[u8]) -> Result<&[u32], String> {
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "u32 view needs a multiple-of-4 byte count, got {}",
            bytes.len()
        ));
    }
    let p = bytes.as_ptr();
    if (p as usize) % 4 != 0 {
        return Err("u32 view needs 4-byte aligned storage".to_string());
    }
    // SAFETY: alignment and length checked above; every bit pattern is a
    // valid u32.
    Ok(unsafe { std::slice::from_raw_parts(p.cast::<u32>(), bytes.len() / 4) })
}

/// Reinterpret `bytes` as `&[f32]`.
pub fn bytes_as_f32(bytes: &[u8]) -> Result<&[f32], String> {
    let u = bytes_as_u32(bytes)?;
    // SAFETY: f32 and u32 have identical layout; every u32 bit pattern is a
    // valid f32 value (NaN payloads included).
    Ok(unsafe { std::slice::from_raw_parts(u.as_ptr().cast::<f32>(), u.len()) })
}

/// Reinterpret `bytes` as `&[i8]` (same layout as u8).
pub fn bytes_as_i8(bytes: &[u8]) -> &[i8] {
    // SAFETY: identical layout, every bit pattern is a valid i8.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<i8>(), bytes.len()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_casts_roundtrip() {
        // A Vec allocated via Box<[u64]> style alignment — use an aligned
        // buffer by construction.
        let words: Vec<u64> = vec![0x0123_4567_89ab_cdef, 0x7f7f_7f7f_7f7f_7f7f];
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8)
        };

        let u16s = bytes_as_u16(bytes).unwrap();
        assert_eq!(u16s.len(), 8);
        assert_eq!(u16s[0].to_le_bytes(), [0xef, 0xcd]);

        let u32s = bytes_as_u32(bytes).unwrap();
        assert_eq!(u32s.len(), 4);
        assert_eq!(u32s[0], 0x89ab_cdef);

        let f32s = bytes_as_f32(bytes).unwrap();
        assert_eq!(f32s.len(), 4);

        let i8s = bytes_as_i8(bytes);
        assert_eq!(i8s[0], 0xef_u8 as i8);
    }

    #[test]
    fn bad_lengths_are_errors_not_panics() {
        // Odd length must fail cleanly.
        assert!(bytes_as_u16(&[1, 2, 3]).is_err());
        assert!(bytes_as_u32(&[1, 2, 3]).is_err());
        assert!(bytes_as_f32(&[1, 2, 3, 4, 5]).is_err());
        // Misaligned pointer must fail cleanly: shift a valid slice by one
        // byte to break 4-alignment.
        let words: Vec<u64> = vec![u64::MAX];
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), 8)
        };
        let shifted = &bytes[1..5];
        assert!(bytes_as_u32(shifted).is_err());
        assert!(bytes_as_f32(shifted).is_err());
        // 2-alignment may still hold for the odd shift.
        assert_eq!(bytes_as_u16(&bytes[2..4]).map(|s| s.len()), Ok(1usize));
    }
}
