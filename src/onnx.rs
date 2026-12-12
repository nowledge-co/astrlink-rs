//! Decode initializers from a hash-verified AstrLink ONNX model.

use std::collections::HashMap;

use prost::Message;

use crate::error::Error;

pub(crate) struct Tensor {
    pub(crate) dims: Vec<usize>,
    pub(crate) dtype: i32,
    pub(crate) raw: Vec<u8>,
}

pub(crate) fn parse(
    model: &[u8],
    external: &[u8],
    external_name: &str,
) -> Result<HashMap<String, Tensor>, Error> {
    let model =
        ModelProto::decode(model).map_err(|e| Error::Model(format!("model protobuf: {e}")))?;
    let graph = model
        .graph
        .ok_or_else(|| Error::Model("model has no graph".into()))?;
    let mut tensors = HashMap::with_capacity(graph.initializer.len());
    for init in graph.initializer {
        let name = init.name.clone();
        if name.is_empty() {
            return Err(Error::Model("initializer has no name".into()));
        }
        if tensors.contains_key(&name) {
            return Err(Error::Model(format!("duplicate initializer {name:?}")));
        }
        let tensor = decode_tensor(init, external, external_name).map_err(|e| match e {
            Error::Model(reason) => Error::Model(format!("initializer {name:?}: {reason}")),
            other => other,
        })?;
        tensors.insert(name, tensor);
    }
    Ok(tensors)
}

fn decode_tensor(t: TensorProto, external: &[u8], external_name: &str) -> Result<Tensor, Error> {
    let dims = t
        .dims
        .iter()
        .map(|&d| usize::try_from(d).map_err(|_| Error::Model(format!("invalid dim {d}"))))
        .collect::<Result<Vec<_>, _>>()?;
    let width: usize = match t.data_type {
        1 => 4,
        2 | 3 => 1,
        7 => 8,
        d => return Err(Error::Model(format!("unsupported element type {d}"))),
    };
    let expected = dims
        .iter()
        .try_fold(width, |size, &d| size.checked_mul(d))
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or_else(|| Error::Model("tensor byte count overflows".into()))?;
    let raw = match t.data_location {
        1 => external_slice(&t.external_data, external, external_name, expected)?.to_vec(),
        0 => match t.raw_data {
            Some(raw) => raw,
            None => typed_bytes(&t)?,
        },
        loc => return Err(Error::Model(format!("unsupported data location {loc}"))),
    };
    if raw.len() != expected {
        return Err(Error::Model(format!(
            "tensor has {} bytes, expected {expected}",
            raw.len()
        )));
    }
    Ok(Tensor {
        dims,
        dtype: t.data_type,
        raw,
    })
}

fn typed_bytes(t: &TensorProto) -> Result<Vec<u8>, Error> {
    match t.data_type {
        1 => Ok(t.float_data.iter().flat_map(|v| v.to_le_bytes()).collect()),
        2 => t
            .int32_data
            .iter()
            .map(|&v| u8::try_from(v).map_err(|_| Error::Model("UINT8 out of range".into())))
            .collect(),
        3 => t
            .int32_data
            .iter()
            .map(|&v| {
                i8::try_from(v)
                    .map(|x| x as u8)
                    .map_err(|_| Error::Model("INT8 out of range".into()))
            })
            .collect(),
        7 => Ok(t.int64_data.iter().flat_map(|v| v.to_le_bytes()).collect()),
        d => Err(Error::Model(format!("unsupported element type {d}"))),
    }
}

fn external_slice<'a>(
    entries: &[StringEntry],
    external: &'a [u8],
    external_name: &str,
    expected: usize,
) -> Result<&'a [u8], Error> {
    let (mut location, mut offset, mut length) = (None, 0usize, expected);
    for entry in entries {
        match entry.key.as_str() {
            "location" => location = Some(entry.value.as_str()),
            "offset" => {
                offset = entry
                    .value
                    .parse()
                    .map_err(|_| Error::Model("invalid external offset".into()))?;
            }
            "length" => {
                length = entry
                    .value
                    .parse()
                    .map_err(|_| Error::Model("invalid external length".into()))?;
            }
            key => return Err(Error::Model(format!("unsupported external key {key:?}"))),
        }
    }
    if location != Some(external_name) || length != expected {
        return Err(Error::Model(format!(
            "external descriptor mismatch for {external_name}"
        )));
    }
    let end = offset
        .checked_add(length)
        .ok_or_else(|| Error::Model("external range overflows".into()))?;
    external
        .get(offset..end)
        .ok_or_else(|| Error::Model(format!("external tensor exceeds {external_name}")))
}

// Partial ONNX schema: prost skips graph operations and unused fields.
#[derive(Clone, PartialEq, Message)]
struct ModelProto {
    #[prost(message, optional, tag = "7")]
    graph: Option<GraphProto>,
}

#[derive(Clone, PartialEq, Message)]
struct GraphProto {
    #[prost(message, repeated, tag = "5")]
    initializer: Vec<TensorProto>,
}

#[derive(Clone, PartialEq, Message)]
struct TensorProto {
    #[prost(int64, repeated, tag = "1")]
    dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    data_type: i32,
    #[prost(float, repeated, tag = "4")]
    float_data: Vec<f32>,
    #[prost(int32, repeated, tag = "5")]
    int32_data: Vec<i32>,
    #[prost(int64, repeated, tag = "7")]
    int64_data: Vec<i64>,
    #[prost(string, tag = "8")]
    name: String,
    #[prost(bytes = "vec", optional, tag = "9")]
    raw_data: Option<Vec<u8>>,
    #[prost(message, repeated, tag = "13")]
    external_data: Vec<StringEntry>,
    #[prost(int32, tag = "14")]
    data_location: i32,
}

#[derive(Clone, PartialEq, Message)]
struct StringEntry {
    #[prost(string, tag = "1")]
    key: String,
    #[prost(string, tag = "2")]
    value: String,
}
