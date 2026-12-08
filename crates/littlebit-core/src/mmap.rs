//! Zero-copy byte buffers: memory-mapped files or owned vectors.
//!
//! The `.lbit` reader (Phase 2, `littlebit-format`) mmaps a model file once
//! and hands every tensor out as a view over
//! [`MmapBytes::as_bytes`], so no weight data is ever copied.

use std::io;
use std::path::Path;

/// A byte buffer that may live in memory-mapped file pages.
pub struct MmapBytes {
    inner: Buffer,
}

enum Buffer {
    Owned(Vec<u8>),
    /// 8-byte-aligned storage (logical byte length kept separately) so
    /// `&[u16]` / `&[u32]` reinterpretation of aligned sub-slices is sound
    /// even for owned (non-mmap) buffers.
    Words(Vec<u64>, usize),
    #[cfg(feature = "mmap")]
    Mapped(memmap2::Mmap),
}

impl MmapBytes {
    /// Wrap owned bytes.
    pub fn from_vec(v: Vec<u8>) -> Self {
        MmapBytes {
            inner: Buffer::Owned(v),
        }
    }

    /// Zero-copy map of an existing file.
    ///
    /// With the `mmap` feature off (or unavailable), degrades to a full read
    /// into an owned buffer so callers never need to branch.
    pub fn from_path(path: &Path) -> io::Result<Self> {
        #[cfg(feature = "mmap")]
        {
            let file = std::fs::File::open(path)?;
            // SAFETY: we only read through the mapping and never mutate the
            // file while it is mapped.
            let map = unsafe { memmap2::Mmap::map(&file)? };
            return Ok(MmapBytes {
                inner: Buffer::Mapped(map),
            });
        }
        // Fallback (and the whole body without the `mmap` feature).
        #[allow(unreachable_code)]
        Ok(MmapBytes {
            inner: Buffer::Owned(std::fs::read(path)?),
        })
    }

    /// The backing bytes (mmap pages when mapped).
    pub fn as_bytes(&self) -> &[u8] {
        match &self.inner {
            Buffer::Owned(v) => v,
            // SAFETY: the `Vec<u64>` allocation outlives the returned slice
            // (it is owned by `self`); reading its bytes as `u8` is sound
            // because `u8` has weaker alignment than `u64` and every byte
            // pattern is a valid `u8`. `n <= words * 8` by construction.
            Buffer::Words(w, n) => unsafe {
                std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), *n)
            },
            #[cfg(feature = "mmap")]
            Buffer::Mapped(m) => &m[..],
        }
    }

    /// True when the bytes live in memory-mapped file pages (the true
    /// zero-copy path) rather than an owned heap buffer.
    pub fn is_mapped(&self) -> bool {
        #[cfg(feature = "mmap")]
        {
            matches!(self.inner, Buffer::Mapped(_))
        }
        #[cfg(not(feature = "mmap"))]
        {
            false
        }
    }

    /// Guarantee 8-byte alignment of the backing storage (mmap buffers are
    /// page-aligned already; owned buffers may not be). Consumers that
    /// reinterpret aligned sub-slices as `u16` / `u32` / `f32` call this
    /// once at load time. Non-aligned owned buffers are copied once into an
    /// 8-aligned `u64`-backed allocation.
    pub fn into_aligned8(self) -> Self {
        let unaligned = self.as_bytes().as_ptr() as usize % 8 != 0;
        if !unaligned {
            return self;
        }
        let n = self.as_bytes().len();
        let words = n.div_ceil(8);
        let mut buf: Vec<u64> = vec![0u64; words];
        // SAFETY: `n <= words * 8` bytes copied into a live `words * 8`-byte
        // allocation; plain byte copy cannot create invalid values.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.as_bytes().as_ptr(),
                buf.as_mut_ptr().cast::<u8>(),
                n,
            );
        }
        drop(self); // release the old (unaligned) buffer
        MmapBytes {
            inner: Buffer::Words(buf, n),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_roundtrip() {
        let b = MmapBytes::from_vec(vec![1, 2, 3]);
        assert_eq!(b.as_bytes(), &[1, 2, 3]);
    }

    #[test]
    fn file_backed() {
        let dir = std::env::temp_dir().join("lbit-core-mmap-test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("smoke.bin");
        std::fs::write(&p, [42u8; 128]).unwrap();
        let m = MmapBytes::from_path(&p).unwrap();
        assert_eq!(m.as_bytes().len(), 128);
        assert!(m.as_bytes().iter().all(|&b| b == 42));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn aligned_reinterpretation_survives_unaligned_vec() {
        // 17 deliberately-odd-sized owned bytes: `Vec<u8>` alignment is not
        // guaranteed, so force the worst case by construction.
        let mut v = vec![7u8; 17];
        // Make the buffer misaligned in a controlled way: prepend/remove is
        // not controllable; instead test both alignment outcomes generally.
        let m = MmapBytes::from_vec(std::mem::take(&mut v)).into_aligned8();
        assert_eq!(m.as_bytes(), &[7u8; 17]);
        // Either the Vec was already 8-aligned (returned as owned) or it was
        // re-homed into aligned storage; in both cases the aligned8 contract
        // must now hold.
        assert_eq!(m.as_bytes().as_ptr() as usize % 8, 0);
        let mapped = MmapBytes::from_vec(vec![1, 2, 3]);
        assert!(!mapped.is_mapped());
    }
}
