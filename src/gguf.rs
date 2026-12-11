//! GGUF container reader: header, metadata, tensor table, and tensor data views.

use std::fmt;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::quant::GgmlType;

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF"

/// One metadata value. Arrays keep their element type through the variant of
/// each element, so `Array(vec![Str(..), ..])` is an array of strings.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    /// One-line rendering for the CLI, with arrays summarized.
    pub fn short(&self) -> String {
        match self {
            Self::U8(v) => v.to_string(),
            Self::I8(v) => v.to_string(),
            Self::U16(v) => v.to_string(),
            Self::I16(v) => v.to_string(),
            Self::U32(v) => v.to_string(),
            Self::I32(v) => v.to_string(),
            Self::U64(v) => v.to_string(),
            Self::I64(v) => v.to_string(),
            Self::F32(v) => v.to_string(),
            Self::F64(v) => v.to_string(),
            Self::Bool(v) => v.to_string(),
            Self::Str(s) => {
                if s.len() > 80 {
                    format!("\"{}…\" ({} chars)", &s[..72], s.len())
                } else {
                    format!("\"{s}\"")
                }
            }
            Self::Array(items) => {
                let inner: Vec<String> = items.iter().take(6).map(|i| i.short()).collect();
                format!("[{}]", inner.join(", "))
            }
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }
    pub fn as_u64(&self) -> Option<u64> {
        // Writers store integers at any width or signedness: accept them all.
        match self {
            Self::U8(v) => Some(*v as u64),
            Self::U16(v) => Some(*v as u64),
            Self::U32(v) => Some(*v as u64),
            Self::U64(v) => Some(*v),
            Self::I8(v) => u64::try_from(*v).ok(),
            Self::I16(v) => u64::try_from(*v).ok(),
            Self::I32(v) => u64::try_from(*v).ok(),
            Self::I64(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_str_array(&self) -> Option<Vec<&str>> {
        self.as_array()?.iter().map(|v| v.as_str()).collect()
    }
}

#[derive(Debug)]
pub enum GgufError {
    BadMagic,
    UnsupportedVersion(u32),
    Truncated,
    BadUtf8,
    UnknownValueType(u32),
    UnknownTensorType(u32),
    InvalidTensorShape { name: String },
    Io(io::Error),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => write!(f, "not a GGUF file (bad magic)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v}"),
            Self::Truncated => write!(f, "file ends before the GGUF data it declares"),
            Self::BadUtf8 => write!(f, "metadata string is not UTF-8"),
            Self::UnknownValueType(t) => write!(f, "unknown GGUF metadata value type {t}"),
            Self::UnknownTensorType(t) => write!(f, "unsupported GGML tensor type {t}"),
            Self::InvalidTensorShape { name } => {
                write!(
                    f,
                    "tensor {name} has a byte size that is not a whole number of blocks"
                )
            }
            Self::Io(e) => write!(f, "io error: {e}"),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<io::Error> for GgufError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// As stored in the file: `dims[0]` is the innermost (fastest-varying) axis.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Byte offset from the start of the tensor data section.
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product()
    }

    pub fn n_bytes(&self) -> Option<usize> {
        self.ty.n_bytes_for(self.n_elements())
    }
}

/// A parsed GGUF view over a byte buffer.
#[derive(Debug)]
pub struct Gguf<'a> {
    pub version: u32,
    metadata: Vec<(String, Value)>,
    tensors: Vec<TensorInfo>,
    data: &'a [u8],
    /// Offset of the tensor data section from the start of the file.
    data_start: usize,
    alignment: usize,
}

impl<'a> Gguf<'a> {
    pub fn parse(buf: &'a [u8]) -> Result<Self, GgufError> {
        let mut r = Reader { buf, pos: 0 };
        if r.u32()? != GGUF_MAGIC {
            return Err(GgufError::BadMagic);
        }
        let version = r.u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = r.u64()? as usize;
        let metadata_count = r.u64()? as usize;

        let mut metadata = Vec::with_capacity(metadata_count.min(1024));
        for _ in 0..metadata_count {
            let key = r.string()?;
            let ty = r.u32()?;
            let value = r.value(ty)?;
            metadata.push((key, value));
        }

        let mut tensors = Vec::with_capacity(tensor_count.min(1024));
        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let ty_id = r.u32()?;
            let ty = GgmlType::from_id(ty_id).ok_or(GgufError::UnknownTensorType(ty_id))?;
            let offset = r.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                ty,
                offset,
            });
        }

        let alignment = metadata
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| match v {
                Value::U32(a) => Some(*a as usize),
                Value::U64(a) => Some(*a as usize),
                _ => None,
            })
            .unwrap_or(32);
        if alignment == 0 {
            return Err(GgufError::InvalidTensorShape {
                name: "general.alignment".into(),
            });
        }

        let data_start = r.pos.next_multiple_of(alignment);
        if data_start > buf.len() {
            return Err(GgufError::Truncated);
        }
        let data = &buf[data_start..];
        for t in &tensors {
            let n = t.n_bytes().ok_or_else(|| GgufError::InvalidTensorShape {
                name: t.name.clone(),
            })?;
            let end = (t.offset as usize)
                .checked_add(n)
                .filter(|&e| e <= data.len())
                .ok_or(GgufError::Truncated)?;
            let _ = end;
        }

        Ok(Self {
            version,
            metadata,
            tensors,
            data,
            data_start,
            alignment,
        })
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn metadata_count(&self) -> usize {
        self.metadata.len()
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn metadata(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.metadata.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Raw bytes of one tensor, or None if no tensor has that name.
    pub fn tensor_data(&self, name: &str) -> Option<&'a [u8]> {
        let t = self.tensor(name)?;
        let n = t.n_bytes()?;
        let start = t.offset as usize;
        Some(&self.data[start..start + n])
    }

    /// Absolute byte range of one tensor in the file: `(start, len)`.
    pub fn tensor_location(&self, name: &str) -> Option<(usize, usize)> {
        let t = self.tensor(name)?;
        let n = t.n_bytes()?;
        Some((self.data_start + t.offset as usize, n))
    }
}

/// A memory-mapped GGUF file.
pub struct GgufFile {
    mmap: Arc<Mmap>,
}

impl GgufFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        // Safety: the mapping is read-only and the file is not written through
        // this handle. Concurrent truncation by another process is the usual
        // mmap hazard; the engine treats a changed file as a fatal error.
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self {
            mmap: Arc::new(mmap),
        })
    }

    pub fn parse(&self) -> Result<Gguf<'_>, GgufError> {
        Gguf::parse(&self.mmap)
    }

    /// The shared mapping, for tensors that read straight from the file instead of copying.
    pub fn mapping(&self) -> Arc<Mmap> {
        self.mmap.clone()
    }
}

// ---------------------------------------------------------------------------
// Cursor
// ---------------------------------------------------------------------------

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self.pos.checked_add(n).ok_or(GgufError::Truncated)?;
        if end > self.buf.len() {
            return Err(GgufError::Truncated);
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16, GgufError> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, GgufError> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, GgufError> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| GgufError::BadUtf8)
    }

    fn value(&mut self, ty: u32) -> Result<Value, GgufError> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.i8()?),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.i16()?),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.i32()?),
            6 => Value::F32(self.f32()?),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let len = self.u64()?;
                // A corrupt length must not make us reserve gigabytes.
                if len > self.buf.len() as u64 - self.pos as u64 {
                    return Err(GgufError::Truncated);
                }
                let mut items = Vec::with_capacity((len as usize).min(1024));
                for _ in 0..len {
                    items.push(self.value(elem_ty)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => Value::F64(self.f64()?),
            other => return Err(GgufError::UnknownValueType(other)),
        })
    }
}
