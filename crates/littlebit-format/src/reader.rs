//! `.lbit` reader: one mmap of the file, then every tensor is handed out as
//! a borrowed view into the mapped pages — no weight bytes are ever copied
//! or duplicated on load.
//!
//! ```no_run
//! # fn main() -> Result<(), littlebit_format::LbitError> {
//! use littlebit_format::LbitFile;
//!
//! let f = LbitFile::open("model.lbit".as_ref())?;
//! // Assemble the zero-copy execution view for one projection; run it with
//! // `littlebit_kernels::layer::{eval_gemv, EvalScratch, EvalOpts}`.
//! let layer = f.layer("model.layers.0.self_attn.q_proj")?;
//! let d_out = layer.d_out;
//! # let _ = d_out;
//! # Ok(())
//! # }
//! ```

use crate::bytes::{bytes_as_f32, bytes_as_u16};
use crate::json::{Json, JsonError};
use crate::meta::{LayerDims, ModelMeta};
use crate::q8::Q8TensorView;
use crate::spec::{
    parse_header, TensorEntry, ENTRY_BYTES, HEADER_BYTES, TENSOR_ALIGNMENT,
};
use littlebit_core::bitmatrix::BitMatrixView;
use littlebit_core::bitpacking::pad_to_64;
use littlebit_core::layer::{LittleBitLayerView, LittleBitPathView};
use littlebit_core::mmap::MmapBytes;
use littlebit_core::pool::Pool;
use littlebit_core::scalevec::ScaleVecView;
use littlebit_core::DType;
use std::path::Path;

/// Everything that can go wrong while opening / reading an `.lbit` file.
#[derive(Debug)]
pub enum LbitError {
    Io(std::io::Error),
    Json(JsonError),
    /// Structural corruption or contract violation (message included).
    Malformed(String),
}

impl std::fmt::Display for LbitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LbitError::Io(e) => write!(f, "io error: {e}"),
            LbitError::Json(e) => write!(f, "json error: {e}"),
            LbitError::Malformed(m) => write!(f, "malformed .lbit: {m}"),
        }
    }
}

impl std::error::Error for LbitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LbitError::Io(e) => Some(e),
            LbitError::Json(e) => Some(e),
            LbitError::Malformed(_) => None,
        }
    }
}

impl From<std::io::Error> for LbitError {
    fn from(e: std::io::Error) -> Self {
        LbitError::Io(e)
    }
}

impl From<JsonError> for LbitError {
    fn from(e: JsonError) -> Self {
        LbitError::Json(e)
    }
}

/// An open `.lbit` file. All tensor views borrow the backing `MmapBytes`, so
/// keep this object alive while executing layers.
pub struct LbitFile {
    bytes: MmapBytes,
    meta: ModelMeta,
    entries: Vec<TensorEntry>,
}

impl LbitFile {
    /// Open + mmap the file (falls back to a read when built without the
    /// `mmap` feature; in that case storage is re-homed to 8-byte alignment
    /// so typed views stay sound).
    pub fn open(path: &Path) -> Result<Self, LbitError> {
        let bytes = MmapBytes::from_path(path)?;
        Self::from_bytes(bytes)
    }

    /// Build from an owned byte buffer.
    pub fn from_vec(v: Vec<u8>) -> Result<Self, LbitError> {
        Self::from_bytes(MmapBytes::from_vec(v))
    }

    /// Build from any backing storage (mmap or owned).
    pub fn from_bytes(bytes: MmapBytes) -> Result<Self, LbitError> {
        let bytes = bytes.into_aligned8();
        let raw = bytes.as_bytes();
        let h = parse_header(raw).map_err(LbitError::Malformed)?;
        if (raw.len() as u64) < h.data_begin {
            return Err(LbitError::Malformed(format!(
                "file truncated: {} bytes < data_begin {}",
                raw.len(),
                h.data_begin
            )));
        }
        // Metadata JSON.
        let meta_end = (HEADER_BYTES as u64 + h.meta_len) as usize;
        let meta_end = meta_end.min(raw.len());
        let meta_str = std::str::from_utf8(&raw[HEADER_BYTES..meta_end])
            .map_err(|_| LbitError::Malformed("metadata is not valid UTF-8".into()))?;
        let meta_json = Json::parse(meta_str)?;
        let meta = ModelMeta::from_json(&meta_json).map_err(LbitError::Malformed)?;
        if meta.tensors.len() != h.tensor_count as usize {
            return Err(LbitError::Malformed(format!(
                "metadata lists {} tensor names but directory has {} entries",
                meta.tensors.len(),
                h.tensor_count
            )));
        }

        // Tensor directory.
        let dir_start = (HEADER_BYTES as u64 + h.meta_len) as usize;
        let want = h.tensor_count as usize * ENTRY_BYTES;
        if dir_start + want > raw.len() {
            return Err(LbitError::Malformed(
                "tensor directory extends past end of file".into(),
            ));
        }
        let mut entries = Vec::with_capacity(h.tensor_count as usize);
        for i in 0..h.tensor_count as usize {
            let e = TensorEntry::from_bytes(&raw[dir_start + i * ENTRY_BYTES..])
                .map_err(LbitError::Malformed)?;
            // Bounds + alignment of every entry.
            if e.offset % TENSOR_ALIGNMENT != 0 {
                return Err(LbitError::Malformed(format!(
                    "tensor {}: offset {} not 64-aligned",
                    i, e.offset
                )));
            }
            if e.offset < h.data_begin || e.offset + e.nbytes > raw.len() as u64 {
                return Err(LbitError::Malformed(format!(
                    "tensor {}: range [{}, {}) outside file",
                    i, e.offset, e.offset + e.nbytes
                )));
            }
            // Name hash must match the metadata name for this slot.
            let name = &meta.tensors[i];
            let want_hash = crate::spec::fnv1a64(name);
            if e.name_hash != want_hash {
                return Err(LbitError::Malformed(format!(
                    "tensor {i} ('{name}'): name hash {:#x} != {want_hash:#x}",
                    e.name_hash
                )));
            }
            entries.push(e);
        }
        Ok(Self {
            bytes,
            meta,
            entries,
        })
    }

    /// True when the weights live in mmap'd file pages.
    pub fn is_mapped(&self) -> bool {
        self.bytes.is_mapped()
    }

    pub fn meta(&self) -> &ModelMeta {
        &self.meta
    }

    pub fn tensor_count(&self) -> usize {
        self.entries.len()
    }

    /// Tensor names in directory order.
    pub fn tensor_names(&self) -> &[String] {
        &self.meta.tensors
    }

    /// Directory entry `i`.
    pub fn entry(&self, i: usize) -> &TensorEntry {
        &self.entries[i]
    }

    /// `(name, dtype, dims, offset, nbytes)` of entry `i`.
    pub fn tensor_info(&self, i: usize) -> Option<(String, DType, (u64, u64), u64, u64)> {
        let e = self.entries.get(i)?;
        Some((
            self.meta.tensors.get(i)?.clone(),
            e.dtype,
            (e.dim0, e.dim1),
            e.offset,
            e.nbytes,
        ))
    }

    fn find(&self, name: &str) -> Result<usize, LbitError> {
        let i = self
            .meta
            .tensors
            .iter()
            .position(|t| t == name)
            .ok_or_else(|| LbitError::Malformed(format!("no tensor named '{name}'")))?;
        // Belt-and-braces: hash agreement (already validated on open; keep
        // the check for lookups to catch post-open corruption in debug).
        debug_assert_eq!(self.entries[i].name_hash, crate::spec::fnv1a64(name));
        Ok(i)
    }

    /// The raw stored bytes of the named tensor.
    pub fn raw_bytes(&self, name: &str) -> Result<&[u8], LbitError> {
        let i = self.find(name)?;
        let e = &self.entries[i];
        let raw = self.bytes.as_bytes();
        let s = e.offset as usize;
        Ok(&raw[s..s + e.nbytes as usize])
    }

    /// Bit1 matrix as a zero-copy view (rows = dim0, cols_bits = dim1;
    /// stride = dim1/8 — exact because dim1 is a multiple of 64).
    pub fn bit_matrix(&self, name: &str) -> Result<BitMatrixView<'_>, LbitError> {
        let bytes = self.raw_bytes(name)?;
        let (dtype, dim0, dim1) = self.shape(name)?;
        if dtype != DType::Bit1 {
            return Err(LbitError::Malformed(format!(
                "'{name}' is {dtype}, not Bit1"
            )));
        }
        let stride = (dim1 / 8) as usize;
        Ok(BitMatrixView::new(
            bytes,
            dim0 as usize,
            dim1 as usize,
            stride,
        ))
    }

    /// 1-D scale vector as a zero-copy view (F32 / F16 / BF16).
    pub fn scale_vec(&self, name: &str) -> Result<ScaleVecView<'_>, LbitError> {
        let bytes = self.raw_bytes(name)?;
        let (dtype, _dim0, dim1) = self.shape(name)?;
        if dim1 != 0 {
            return Err(LbitError::Malformed(format!("'{name}' is 2-D, not a vector")));
        }
        let view = match dtype {
            DType::F32 => ScaleVecView::F32(bytes_as_f32(bytes).map_err(LbitError::Malformed)?),
            DType::F16 => ScaleVecView::F16(bytes_as_u16(bytes).map_err(LbitError::Malformed)?),
            DType::BF16 => ScaleVecView::BF16(bytes_as_u16(bytes).map_err(LbitError::Malformed)?),
            other => {
                return Err(LbitError::Malformed(format!(
                    "'{name}' is {other}, not a scale dtype"
                )))
            }
        };
        Ok(view)
    }

    /// F16 matrix as a zero-copy `(rows × cols)` view.
    pub fn f16_matrix(&self, name: &str) -> Result<F16MatrixView<'_>, LbitError> {
        let bytes = self.raw_bytes(name)?;
        let (dtype, dim0, dim1) = self.shape(name)?;
        if dtype != DType::F16 || dim1 == 0 {
            return Err(LbitError::Malformed(format!(
                "'{name}' is not a 2-D F16 matrix"
            )));
        }
        Ok(F16MatrixView {
            data: bytes_as_u16(bytes).map_err(LbitError::Malformed)?,
            rows: dim0 as usize,
            cols: dim1 as usize,
        })
    }

    /// Q8_0 matrix as a zero-copy view.
    pub fn q8_matrix(&self, name: &str) -> Result<Q8TensorView<'_>, LbitError> {
        let bytes = self.raw_bytes(name)?;
        let (dtype, dim0, dim1) = self.shape(name)?;
        if dtype != DType::Q8_0 || dim1 == 0 {
            return Err(LbitError::Malformed(format!(
                "'{name}' is not a 2-D Q8_0 matrix"
            )));
        }
        Q8TensorView::new(bytes, dim0 as usize, dim1 as usize).map_err(LbitError::Malformed)
    }

    fn shape(&self, name: &str) -> Result<(DType, u64, u64), LbitError> {
        let i = self.find(name)?;
        let e = &self.entries[i];
        Ok((e.dtype, e.dim0, e.dim1))
    }

    /// Assemble the zero-copy execution view of the LittleBit layer at
    /// `prefix` (e.g. `"model.layers.0.self_attn.q_proj"`), pulling
    /// `{prefix}.h.{p}` / `.U_b.{p}` / `.l.{p}` (pre-merged central scale) /
    /// `.V_b.{p}` / `.g.{p}` for every path `p`.
    ///
    /// Dimensions come from `meta.littlebit.layers[prefix]`; every padding
    /// invariant is re-validated on assembly.
    pub fn layer(&self, prefix: &str) -> Result<LittleBitLayerView<'_>, LbitError> {
        let ld: LayerDims = self
            .meta
            .littlebit
            .layers
            .get(prefix)
            .cloned()
            .ok_or_else(|| {
                LbitError::Malformed(format!("metadata has no layer dims for '{prefix}'"))
            })?;
        let d_in = ld.d_in;
        let d_out = ld.d_out;
        let d_in_padded = pad_to_64(d_in);

        let mut paths = Vec::with_capacity(ld.n_paths);
        for p in 0..ld.n_paths {
            let h = self.scale_vec(&format!("{prefix}.h.{p}"))?;
            let u = self.bit_matrix(&format!("{prefix}.U_b.{p}"))?;
            let l = self.scale_vec(&format!("{prefix}.l.{p}"))?;
            let v = self.bit_matrix(&format!("{prefix}.V_b.{p}"))?;
            let g = self.scale_vec(&format!("{prefix}.g.{p}"))?;
            let r = ld.ranks[p];
            let r_padded = pad_to_64(r);
            paths.push(LittleBitPathView {
                h,
                u_b: u,
                l,
                v_b_t: v,
                g,
                r,
                r_padded,
            });
        }
        let layer = LittleBitLayerView {
            d_in,
            d_in_padded,
            d_out,
            paths,
        };
        layer
            .validate()
            .map_err(LbitError::Malformed)?;
        Ok(layer)
    }
}

/// Zero-copy view of a 2-D F16 matrix (embeddings / lm_head in F16 mode).
#[derive(Copy, Clone, Debug)]
pub struct F16MatrixView<'a> {
    data: &'a [u16],
    rows: usize,
    cols: usize,
}

impl F16MatrixView<'_> {
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    /// Element `(i, j)` as `f32`.
    pub fn get(&self, i: usize, j: usize) -> f32 {
        littlebit_core::fp::f16_bits_to_f32(self.data[i * self.cols + j])
    }
    /// Row `i` as raw f16 bit patterns.
    pub fn row_bits(&self, i: usize) -> &[u16] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
    /// `out = A · x` (row dot products; assigns `out`).
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        for i in 0..self.rows {
            let mut acc = 0.0f32;
            for (j, &b) in self.row_bits(i).iter().enumerate() {
                acc += littlebit_core::fp::f16_bits_to_f32(b) * x[j];
            }
            out[i] = acc;
        }
    }

    /// Row-parallel [`Self::matvec`]: each pool task owns a disjoint slice of
    /// `out`. This is the `lm_head` path for 128k–152k vocab projections —
    /// without it the head matvec bottlenecks single-token decode. With
    /// `pool: None` (or the `parallel` feature off) it is exactly
    /// [`Self::matvec`].
    ///
    /// `pool` is only read when the `parallel` feature is on.
    #[allow(unused_variables)] // `pool` unused without the `parallel` feature
    pub fn matvec_par(&self, x: &[f32], out: &mut [f32], pool: Option<&Pool>) {
        #[cfg(feature = "parallel")]
        if let Some(p) = pool {
            use rayon::prelude::*;
            const ROW_CHUNK: usize = 64;
            p.install(|| {
                out.par_chunks_mut(ROW_CHUNK)
                    .enumerate()
                    .for_each(|(c, chunk)| self.matvec_rows(x, c * ROW_CHUNK, chunk));
            });
            return;
        }
        self.matvec(x, out);
    }

    /// `out[row] = dot(A[row], x)` for `out.len()` rows starting at
    /// `row_start` (the parallel-task body of [`Self::matvec_par`]; only
    /// reachable with the `parallel` feature).
    #[cfg(feature = "parallel")]
    fn matvec_rows(&self, x: &[f32], row_start: usize, out: &mut [f32]) {
        assert!(row_start + out.len() <= self.rows, "row range out of bounds");
        for (i, o) in out.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (j, &b) in self.row_bits(row_start + i).iter().enumerate() {
                acc += littlebit_core::fp::f16_bits_to_f32(b) * x[j];
            }
            *o = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_parallel_matvec_matches_serial() {
        let mut rng = littlebit_core::testutil::Rng::new(78);
        let (rows, cols) = (130usize, 64usize); // 130 rows → 64-row chunks
        let vals: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32()).collect();
        let bits: Vec<u16> = vals
            .iter()
            .map(|&v| littlebit_core::fp::f32_to_f16_bits(v))
            .collect();
        let raw: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let v = F16MatrixView {
            data: bytes_as_u16(&raw).unwrap(),
            rows,
            cols,
        };
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();

        let mut serial = vec![0.0f32; rows];
        v.matvec(&x, &mut serial);

        let pool = littlebit_core::pool::Pool::new(2);
        let mut par = vec![0.0f32; rows];
        v.matvec_par(&x, &mut par, Some(&pool));
        assert_eq!(par, serial, "pool path must be bit-identical to serial");

        let mut plain = vec![0.0f32; rows];
        v.matvec_par(&x, &mut plain, None);
        assert_eq!(plain, serial, "no-pool path must be bit-identical to serial");
    }
}
