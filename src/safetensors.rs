//! Dependency-free safetensors checkpoint reads over exact `apeiron::map::hashtrinity::Table` indexes.
//!
//! Headers are retained, but tensor payloads are read directly from their file ranges. Thus opening
//! a sharded checkpoint uses `O(number of tensors)` metadata memory and each read uses only the
//! returned tensor's memory; no shard is resident.

use apeiron::map::hashtrinity::Table;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use wirefold::codec::syntax::{Atom, SyntaxTerm};
use wirefold::codec::{parse_surface, Surface};

/// A supported safetensors scalar representation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DType {
    /// IEEE binary16.
    F16,
    /// Brain floating point.
    BF16,
    /// IEEE binary32.
    F32,
}

impl DType {
    fn width(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Tensor metadata indexed from a checkpoint header.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorInfo {
    /// Stored scalar type.
    pub dtype: DType,
    /// Row-major dimensions.
    pub shape: Vec<usize>,
    file: PathBuf,
    offset: u64,
    byte_len: usize,
}

/// A decoded, owned f32 tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    /// Row-major dimensions.
    pub shape: Vec<usize>,
    /// Row-major values, preserving BF16/F16/F32 values as f32.
    pub values: Vec<f32>,
}

/// A malformed or inaccessible checkpoint.
#[derive(Debug)]
pub enum CheckpointError {
    /// Filesystem I/O failed.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// A JSON header or shard index is invalid.
    Json { context: String },
    /// The safetensors framing or one tensor record is invalid.
    Format { path: PathBuf, detail: String },
    /// The requested tensor is absent.
    MissingTensor { name: String },
    /// A sharded index names a tensor absent from the declared shard.
    IndexMismatch { name: String, shard: String },
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Json { context } => write!(f, "invalid checkpoint JSON: {context}"),
            Self::Format { path, detail } => write!(f, "invalid {}: {detail}", path.display()),
            Self::MissingTensor { name } => write!(f, "missing tensor {name}"),
            Self::IndexMismatch { name, shard } => {
                write!(
                    f,
                    "index maps {name} to {shard}, but that shard does not contain it"
                )
            }
        }
    }
}

impl std::error::Error for CheckpointError {}

/// A single-file or indexed sharded safetensors source.
pub struct Checkpoint {
    tensors: Table<String, TensorInfo>,
}

impl Checkpoint {
    /// Opens either a `.safetensors` file or a directory containing `model.safetensors` or
    /// `model.safetensors.index.json`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, CheckpointError> {
        let path = path.as_ref();
        if path.is_file() {
            return Ok(Self {
                tensors: parse_file(path)?,
            });
        }
        let single = path.join("model.safetensors");
        if single.is_file() {
            return Ok(Self {
                tensors: parse_file(&single)?,
            });
        }
        let index_path = path.join("model.safetensors.index.json");
        let raw = std::fs::read_to_string(&index_path).map_err(|source| CheckpointError::Io {
            path: index_path.clone(),
            source,
        })?;
        let root = parse_surface(Surface::Json, &raw)
            .map_err(|e| CheckpointError::Json { context: e.msg })?;
        let weight_map = object_field(&root, "weight_map")
            .and_then(as_object)
            .ok_or_else(|| CheckpointError::Json {
                context: "missing object weight_map".into(),
            })?;

        let mut shard_headers: Table<String, Table<String, TensorInfo>> = Table::new();
        for (_, value) in weight_map {
            let shard = as_string(value).ok_or_else(|| CheckpointError::Json {
                context: "weight_map values must be strings".into(),
            })?;
            if shard_headers.get_exact(shard).is_none() {
                let shard_path = path.join(shard);
                let header = parse_file(&shard_path)?;
                shard_headers.insert_with(shard.clone(), header, apeiron::map::hashtrinity::set);
            }
        }
        let mut tensors = Table::with_capacity(weight_map.len());
        for (name, value) in weight_map {
            let shard = as_string(value).ok_or_else(|| CheckpointError::Json {
                context: "weight_map values must be strings".into(),
            })?;
            let info = shard_headers
                .get_exact(shard)
                .and_then(|header| header.get_exact(name))
                .cloned()
                .ok_or_else(|| CheckpointError::IndexMismatch {
                    name: name.clone(),
                    shard: shard.clone(),
                })?;
            tensors.insert_with(name.clone(), info, apeiron::map::hashtrinity::set);
        }
        Ok(Self { tensors })
    }

    /// Returns exact tensor metadata without reading its payload.
    pub fn info(&self, name: &str) -> Result<&TensorInfo, CheckpointError> {
        self.tensors
            .get_exact(&name.to_string())
            .ok_or_else(|| CheckpointError::MissingTensor { name: name.into() })
    }

    /// Reads one tensor and converts F16, BF16, or F32 payload values to f32.
    pub fn tensor(&self, name: &str) -> Result<Tensor, CheckpointError> {
        let info = self.info(name)?;
        let mut file = File::open(&info.file).map_err(|source| CheckpointError::Io {
            path: info.file.clone(),
            source,
        })?;
        file.seek(SeekFrom::Start(info.offset))
            .map_err(|source| CheckpointError::Io {
                path: info.file.clone(),
                source,
            })?;
        let mut raw = vec![0_u8; info.byte_len];
        file.read_exact(&mut raw)
            .map_err(|source| CheckpointError::Io {
                path: info.file.clone(),
                source,
            })?;
        let values = match info.dtype {
            DType::F32 => raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            DType::BF16 => raw
                .chunks_exact(2)
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                .collect(),
            DType::F16 => raw
                .chunks_exact(2)
                .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect(),
        };
        Ok(Tensor {
            shape: info.shape.clone(),
            values,
        })
    }
}

fn parse_file(path: &Path) -> Result<Table<String, TensorInfo>, CheckpointError> {
    let mut file = File::open(path).map_err(|source| CheckpointError::Io {
        path: path.into(),
        source,
    })?;
    let file_len = file
        .metadata()
        .map_err(|source| CheckpointError::Io {
            path: path.into(),
            source,
        })?
        .len();
    let mut prefix = [0_u8; 8];
    file.read_exact(&mut prefix)
        .map_err(|source| CheckpointError::Io {
            path: path.into(),
            source,
        })?;
    let header_len =
        usize::try_from(u64::from_le_bytes(prefix)).map_err(|_| CheckpointError::Format {
            path: path.into(),
            detail: "header length exceeds addressable memory".into(),
        })?;
    let data_start =
        8_u64
            .checked_add(header_len as u64)
            .ok_or_else(|| CheckpointError::Format {
                path: path.into(),
                detail: "header offset overflow".into(),
            })?;
    if data_start > file_len {
        return Err(CheckpointError::Format {
            path: path.into(),
            detail: "truncated header".into(),
        });
    }
    let mut bytes = vec![0_u8; header_len];
    file.read_exact(&mut bytes)
        .map_err(|source| CheckpointError::Io {
            path: path.into(),
            source,
        })?;
    let text = std::str::from_utf8(&bytes).map_err(|_| CheckpointError::Format {
        path: path.into(),
        detail: "header is not UTF-8".into(),
    })?;
    let root =
        parse_surface(Surface::Json, text).map_err(|e| CheckpointError::Json { context: e.msg })?;
    let fields = as_object(&root).ok_or_else(|| CheckpointError::Format {
        path: path.into(),
        detail: "header root is not an object".into(),
    })?;
    let mut tensors = Table::with_capacity(fields.len());
    for (name, term) in fields {
        if name == "__metadata__" {
            continue;
        }
        let obj =
            as_object(term).ok_or_else(|| bad_record(path, name, "record is not an object"))?;
        let dtype = match object_field_in(obj, "dtype")
            .and_then(as_string)
            .map(String::as_str)
        {
            Some("F16") => DType::F16,
            Some("BF16") => DType::BF16,
            Some("F32") => DType::F32,
            Some(other) => {
                return Err(bad_record(
                    path,
                    name,
                    &format!("unsupported dtype {other}"),
                ));
            }
            None => return Err(bad_record(path, name, "missing dtype")),
        };
        let shape = usize_array(object_field_in(obj, "shape"))
            .ok_or_else(|| bad_record(path, name, "invalid shape"))?;
        let offsets = usize_array(object_field_in(obj, "data_offsets"))
            .filter(|v| v.len() == 2 && v[0] <= v[1])
            .ok_or_else(|| bad_record(path, name, "invalid data_offsets"))?;
        let elements = shape
            .iter()
            .try_fold(1_usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| bad_record(path, name, "shape product overflow"))?;
        let expected = elements
            .checked_mul(dtype.width())
            .ok_or_else(|| bad_record(path, name, "tensor byte length overflow"))?;
        if offsets[1] - offsets[0] != expected {
            return Err(bad_record(
                path,
                name,
                "data length does not match dtype and shape",
            ));
        }
        let absolute = data_start
            .checked_add(offsets[0] as u64)
            .ok_or_else(|| bad_record(path, name, "data offset overflow"))?;
        if absolute
            .checked_add(expected as u64)
            .filter(|&end| end <= file_len)
            .is_none()
        {
            return Err(bad_record(path, name, "tensor data exceeds file"));
        }
        tensors.insert_with(
            name.clone(),
            TensorInfo {
                dtype,
                shape,
                file: path.into(),
                offset: absolute,
                byte_len: expected,
            },
            apeiron::map::hashtrinity::set,
        );
    }
    Ok(tensors)
}

fn bad_record(path: &Path, name: &str, detail: &str) -> CheckpointError {
    CheckpointError::Format {
        path: path.into(),
        detail: format!("tensor {name}: {detail}"),
    }
}

fn as_object(term: &SyntaxTerm) -> Option<&Vec<(String, SyntaxTerm)>> {
    if let SyntaxTerm::Bu(fields) = term {
        Some(fields)
    } else {
        None
    }
}

fn object_field<'a>(term: &'a SyntaxTerm, name: &str) -> Option<&'a SyntaxTerm> {
    as_object(term).and_then(|fields| object_field_in(fields, name))
}

fn object_field_in<'a>(fields: &'a [(String, SyntaxTerm)], name: &str) -> Option<&'a SyntaxTerm> {
    fields
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value)
}

fn as_string(term: &SyntaxTerm) -> Option<&String> {
    if let SyntaxTerm::B(Atom::Str(value)) = term {
        Some(value)
    } else {
        None
    }
}

fn usize_array(term: Option<&SyntaxTerm>) -> Option<Vec<usize>> {
    let SyntaxTerm::Fourth(values) = term? else {
        return None;
    };
    values
        .iter()
        .map(|value| {
            if let SyntaxTerm::B(Atom::Num(n)) = value {
                n.parse().ok()
            } else {
                None
            }
        })
        .collect()
}

fn f16_to_f32(value: u16) -> f32 {
    let sign = u32::from(value & 0x8000) << 16;
    let exponent = (value >> 10) & 0x1f;
    let fraction = u32::from(value & 0x03ff);
    match exponent {
        0 if fraction == 0 => f32::from_bits(sign),
        0 => {
            let shift = fraction.leading_zeros() - 21;
            let normalized = (fraction << shift) & 0x03ff;
            f32::from_bits(sign | ((113 - shift) << 23) | (normalized << 13))
        }
        31 => f32::from_bits(sign | 0x7f80_0000 | (fraction << 13)),
        _ => f32::from_bits(sign | ((u32::from(exponent) + 112) << 23) | (fraction << 13)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "modelfold_safetensors_{label}_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        dir
    }

    fn write_st(path: &Path, header: &str, data: &[u8]) {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn reads_byte_exact_single_file_f32_f16_and_bf16() {
        let dir = temp_dir("single");
        let header = r#"{"f32":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"f16":{"dtype":"F16","shape":[2],"data_offsets":[8,12]},"bf16":{"dtype":"BF16","shape":[2],"data_offsets":[12,16]}}"#;
        let mut data = Vec::new();
        for v in [1.5_f32, -2.0] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        for v in [0x3c00_u16, 0xc000] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        for v in [0x3fc0_u16, 0xc000] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        write_st(&dir.join("model.safetensors"), header, &data);
        let source = Checkpoint::open(&dir).unwrap();
        assert_eq!(source.tensor("f32").unwrap().values, [1.5, -2.0]);
        assert_eq!(source.tensor("f16").unwrap().values, [1.0, -2.0]);
        assert_eq!(source.tensor("bf16").unwrap().values, [1.5, -2.0]);
        assert_eq!(f16_to_f32(0x0200), 2_f32.powi(-15));
        assert_eq!(f16_to_f32(0x0001), 2_f32.powi(-24));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reads_indexed_shards_by_exact_tensor_name() {
        let dir = temp_dir("shards");
        write_st(
            &dir.join("a.safetensors"),
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            &3.0_f32.to_le_bytes(),
        );
        write_st(
            &dir.join("b.safetensors"),
            r#"{"b":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
            &0x4080_u16.to_le_bytes(),
        );
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":6},"weight_map":{"a":"a.safetensors","b":"b.safetensors"}}"#).unwrap();
        let source = Checkpoint::open(&dir).unwrap();
        assert_eq!(source.tensor("a").unwrap().values, [3.0]);
        assert_eq!(source.tensor("b").unwrap().values, [4.0]);
        assert!(matches!(
            source.tensor("A"),
            Err(CheckpointError::MissingTensor { .. })
        ));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_malformed_lengths_and_bad_shard_indexes() {
        let dir = temp_dir("bad");
        write_st(
            &dir.join("model.safetensors"),
            r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
            &[0; 4],
        );
        assert!(matches!(
            Checkpoint::open(&dir),
            Err(CheckpointError::Format { .. })
        ));
        std::fs::remove_file(dir.join("model.safetensors")).unwrap();
        write_st(
            &dir.join("a.safetensors"),
            r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            &[0; 4],
        );
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"y":"a.safetensors"}}"#,
        )
        .unwrap();
        assert!(matches!(
            Checkpoint::open(&dir),
            Err(CheckpointError::IndexMismatch { .. })
        ));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
