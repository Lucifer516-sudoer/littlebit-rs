//! `.lbit` writer: streaming, 64-byte aligned payload layout.
//!
//! The layout is computed up-front from `(name, dtype, dims)` alone — no
//! payload materialization needed — then header + metadata + directory are
//! written, and each payload is emitted exactly once through its
//! [`TensorPayload`] (bytes already in hand, or a lazy producer that streams,
//! e.g. the converter quantizing embeddings row-by-row straight off mmap).

use crate::meta::ModelMeta;
use crate::spec::{
    align64, fnv1a64, serialize_header, FixedHeader, TensorEntry, ENTRY_BYTES, HEADER_BYTES,
};
use crate::LbitError;
use littlebit_core::DType;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// How a tensor's bytes reach the file.
pub enum TensorPayload<'a> {
    /// Materialized bytes (written verbatim).
    Bytes(Vec<u8>),
    /// Lazy producer; must write exactly the derived `nbytes` bytes.
    Stream(Box<dyn FnOnce(&mut dyn Write) -> std::io::Result<()> + 'a>),
}

/// One tensor to write.
pub struct TensorWrite<'a> {
    /// Full tensor name (must be unique).
    pub name: String,
    pub dtype: DType,
    /// dim0: rows for 2-D tensors, length for 1-D.
    pub dim0: u64,
    /// dim1: columns; 0 encodes a one-dimensional tensor.
    pub dim1: u64,
    pub payload: TensorPayload<'a>,
}

impl<'a> TensorWrite<'a> {
    pub fn bytes(name: &str, dtype: DType, dim0: u64, dim1: u64, data: Vec<u8>) -> Self {
        Self {
            name: name.to_string(),
            dtype,
            dim0,
            dim1,
            payload: TensorPayload::Bytes(data),
        }
    }
}

/// Summary of a successful write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteInfo {
    pub meta_len: u64,
    pub tensor_count: u32,
    pub data_begin: u64,
    pub file_len: u64,
}

/// Write an `.lbit` file.
///
/// `meta.tensors` is overwritten with the actual tensor order if empty; if
/// non-empty it must already match `tensors` exactly (guarded).
pub fn write_lbit(
    path: &Path,
    meta: &mut ModelMeta,
    tensors: Vec<TensorWrite<'_>>,
) -> Result<WriteInfo, LbitError> {
    if tensors.is_empty() {
        return Err(LbitError::Malformed("refusing to write a zero-tensor .lbit file".into()));
    }
    // Unique names, in order.
    let names: Vec<String> = tensors.iter().map(|t| t.name.clone()).collect();
    {
        let mut sorted = names.clone();
        sorted.sort();
        sorted.dedup();
        if sorted.len() != names.len() {
            return Err(LbitError::Malformed("duplicate tensor names".into()));
        }
    }
    if !meta.tensors.is_empty() && meta.tensors != names {
        return Err(LbitError::Malformed(
            "meta.tensors disagrees with the tensor list".into(),
        ));
    }
    meta.tensors = names;
    meta.validate().map_err(LbitError::Malformed)?;
    let meta_json = meta
        .to_json()
        .to_json_string()
        .map_err(LbitError::Json)?;
    let meta_len = meta_json.len() as u64;

    // Layout pass: entries with offsets (all 64-aligned, sequential).
    let tensor_count = tensors.len() as u32;
    let data_begin = align64(HEADER_BYTES as u64 + meta_len + ENTRY_BYTES as u64 * tensor_count as u64);
    let mut offset = data_begin;
    let mut entries = Vec::with_capacity(tensors.len());
    for t in &tensors {
        let e = TensorEntry::new(fnv1a64(&t.name), t.dtype, t.dim0, t.dim1, offset)
            .map_err(LbitError::Malformed)?;
        offset = align64(offset + e.nbytes);
        entries.push(e);
    }
    let file_len = offset; // last tensor's end (already aligned by construction)

    let file = File::create(path).map_err(LbitError::Io)?;
    let mut w = BufWriter::with_capacity(1 << 20, file);

    // Fixed header.
    let header = FixedHeader {
        meta_len,
        tensor_count,
        flags: 0,
        data_begin,
    };
    w.write_all(&serialize_header(&header))
        .map_err(LbitError::Io)?;
    // Metadata.
    w.write_all(meta_json.as_bytes()).map_err(LbitError::Io)?;
    // Tensor directory.
    for e in &entries {
        w.write_all(&e.to_bytes()).map_err(LbitError::Io)?;
    }
    // Zero padding up to data_begin.
    let dir_end = HEADER_BYTES as u64 + meta_len + ENTRY_BYTES as u64 * tensor_count as u64;
    for _ in dir_end..data_begin {
        w.write_all(&[0]).map_err(LbitError::Io)?;
    }

    // Payloads.
    for (t, e) in tensors.into_iter().zip(entries.iter()) {
        let payload_len = {
            let mut counter = Counter::new(&mut w);
            match t.payload {
                TensorPayload::Bytes(b) => counter.write_all(&b).map_err(LbitError::Io)?,
                // The counter itself is the `Write` the payload sees, so
                // every byte it emits is counted.
                TensorPayload::Stream(f) => {
                    f(&mut counter as &mut dyn Write).map_err(LbitError::Io)?
                }
            }
            counter.flush().map_err(LbitError::Io)?;
            counter.written
        };
        if payload_len != e.nbytes {
            return Err(LbitError::Malformed(format!(
                "tensor '{}': payload wrote {payload_len} bytes, entry says {}",
                t.name, e.nbytes
            )));
        }
        // Inter-tensor alignment padding.
        let pad = (e.offset + e.nbytes..align64(e.offset + e.nbytes)).count();
        for _ in 0..pad {
            w.write_all(&[0]).map_err(LbitError::Io)?;
        }
    }

    w.flush().map_err(LbitError::Io)?;
    Ok(WriteInfo {
        meta_len,
        tensor_count,
        data_begin,
        file_len,
    })
}

/// Write adaptor that counts the bytes flowing through, so a payload
/// writing the wrong amount is caught immediately.
struct Counter<'w> {
    inner: &'w mut dyn Write,
    written: u64,
}

impl<'w> Counter<'w> {
    fn new(inner: &'w mut dyn Write) -> Self {
        Self { inner, written: 0 }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl Write for Counter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}


#[cfg(test)]
mod tests {
    #![allow(clippy::field_reassign_with_default)] // builder-style meta setup

    use super::*;
    use crate::reader::LbitFile;
    use std::io::Write;

    #[test]
    fn write_then_read_minimal_file() {
        let dir = std::env::temp_dir().join("lbit-writer-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.lbit");

        let mut meta = ModelMeta::default();
        meta.hidden_size = 64;
        meta.num_hidden_layers = 1;
        meta.intermediate_size = 96;
        meta.num_attention_heads = 4;
        meta.vocab_size = 128;
        meta.littlebit.num_paths = 1;
        meta.littlebit.layers.insert(
            "l0.q".into(),
            crate::meta::LayerDims {
                d_in: 64,
                d_out: 64,
                ranks: [64, 0, 0, 0, 0, 0, 0, 0],
                n_paths: 1,
            },
        );

        let h: Vec<f32> = vec![0.5f32; 64];
        let mut hb = Vec::new();
        for v in &h {
            hb.extend_from_slice(&littlebit_core::fp::f32_to_f16_bits(*v).to_le_bytes());
        }
        let tensors = vec![TensorWrite::bytes("l0.q.h.0", DType::F16, 64, 0, hb.clone())];

        let info = write_lbit(&path, &mut meta, tensors).unwrap();
        assert!(info.file_len >= info.data_begin);
        assert_eq!(info.tensor_count, 1);

        // Read back.
        let f = LbitFile::open(&path).unwrap();
        assert_eq!(f.meta().hidden_size, 64);
        assert_eq!(f.tensor_names(), &["l0.q.h.0".to_string()]);
        let sv = f.scale_vec("l0.q.h.0").unwrap();
        assert_eq!(sv.len(), 64);
        assert_eq!(sv.dtype(), DType::F16);
        // F16(0.5) is exact.
        assert_eq!(sv.get(0), 0.5);

        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn payload_length_mismatch_is_caught() {
        let dir = std::env::temp_dir().join("lbit-writer-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.lbit");
        let mut meta = ModelMeta::default();
        meta.hidden_size = 64;
        meta.num_hidden_layers = 1;
        meta.intermediate_size = 96;
        meta.num_attention_heads = 4;
        meta.vocab_size = 128;
        // Payload deliberately one byte short of 2*4=8 bytes.
        let t = TensorWrite::bytes("x", DType::F16, 4, 0, vec![0u8; 7]);
        let err = write_lbit(&path, &mut meta, vec![t]);
        assert!(err.is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn stream_payload_works() {
        let dir = std::env::temp_dir().join("lbit-writer-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stream.lbit");
        let mut meta = ModelMeta::default();
        meta.hidden_size = 64;
        meta.num_hidden_layers = 1;
        meta.intermediate_size = 96;
        meta.num_attention_heads = 4;
        meta.vocab_size = 128;
        // 2 tensors; second one is produced lazily.
        let a = vec![1u8, 2, 3, 4];
        let b: Vec<u8> = vec![9u8; 8];
        let tensors = vec![
            TensorWrite::bytes("a", DType::F32, 1, 0, a.clone()),
            TensorWrite {
                name: "b".into(),
                dtype: DType::F32,
                dim0: 2,
                dim1: 0,
                payload: TensorPayload::Stream(Box::new(move |w: &mut dyn Write| {
                    w.write_all(&b)
                })),
            },
        ];
        write_lbit(&path, &mut meta, tensors).unwrap();
        let f = LbitFile::open(&path).unwrap();
        let info = f.tensor_info(0).unwrap();
        assert_eq!(info.4, 4); // nbytes of "a"
        std::fs::remove_file(&path).unwrap();
    }
}
