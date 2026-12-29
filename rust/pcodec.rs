//! PCodec files are self-describing. Unlike a Zarr pipeline, numcodecs
//! doesn't know the decoded dtype or number of elements ahead of time.
use half::f16;
use pco::{ChunkConfig, DeltaSpec, ModeSpec, PagingSpec, data_types::NumberType, standalone};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn pco_encode(
    py: Python<'_>,
    data: &[u8],
    dtype: &str,
    level: usize,
    mode: &str,
    delta: &str,
    order: Option<usize>,
    page_size: usize,
) -> PyResult<Vec<u8>> {
    if level > 12 || order.is_some_and(|n| n > 7) || page_size == 0 {
        return Err(error(
            "invalid PCodec level, delta encoding order or page size",
        ));
    }
    let mode_spec = match mode {
        "auto" => ModeSpec::Auto,
        "classic" => ModeSpec::Classic,
        _ => return Err(error(format!("mode_spec {mode} is not supported"))),
    };
    let delta_spec = match (delta, order) {
        ("auto", None) => DeltaSpec::Auto,
        ("auto" | "try_consecutive", Some(n)) => DeltaSpec::TryConsecutive(n),
        (_, Some(_)) => {
            return Err(error(
                "delta_encoding_order can only be set for delta_spec='try_consecutive'",
            ));
        }
        ("no_op", None) => DeltaSpec::NoOp,
        ("try_lookback", None) => DeltaSpec::TryLookback,
        _ => {
            return Err(error(format!(
                "unsupported delta_spec or missing order: {delta}"
            )));
        }
    };
    let config = ChunkConfig::default()
        .with_compression_level(level)
        .with_mode_spec(mode_spec)
        .with_delta_spec(delta_spec)
        .with_paging_spec(PagingSpec::EqualPagesUpTo(page_size));
    py.detach(|| {
        macro_rules! encode {
            ($t:ty) => {{
                if !data.len().is_multiple_of(size_of::<$t>()) {
                    return Err(error("invalid PCodec input length"));
                }
                // Python bytes need not be aligned for the requested scalar.
                let aligned;
                let values = bytemuck::try_cast_slice::<u8, $t>(data);
                let values = match values {
                    Ok(slice) => slice,
                    Err(_) => {
                        aligned = bytemuck::pod_collect_to_vec::<u8, $t>(data);
                        &aligned
                    }
                };
                if values.is_empty() {
                    // With no first chunk, store the dtype in the file header.
                    standalone::simple_compress_into(values, &config, Vec::new()).map_err(error)
                } else {
                    standalone::simple_compress(values, &config).map_err(error)
                }
            }};
        }
        match dtype {
            "i2" => encode!(i16),
            "i4" => encode!(i32),
            "i8" => encode!(i64),
            "u2" => encode!(u16),
            "u4" => encode!(u32),
            "u8" => encode!(u64),
            "f2" => encode!(f16),
            "f4" => encode!(f32),
            "f8" => encode!(f64),
            _ => Err(error(format!("unsupported PCodec dtype {dtype}"))),
        }
    })
}

#[pyfunction]
fn pco_decode(
    py: Python<'_>,
    data: &[u8],
    capacity: Option<usize>,
) -> PyResult<(&'static str, Vec<u8>)> {
    py.detach(|| {
        let (file, src) = standalone::FileDecompressor::new(data).map_err(error)?;
        let dtype = file.peek_number_type_or_termination(src).map_err(error)?;
        macro_rules! decode {
            ($t:ty, $dtype:literal) => {{
                let values = if let Some(size) = capacity {
                    let mut values = vec![<$t>::default(); size / size_of::<$t>()];
                    let progress =
                        standalone::simple_decompress_into(data, &mut values).map_err(error)?;
                    if !progress.finished || progress.n_processed != values.len() {
                        return Err(error("out has the wrong size for the decoded data"));
                    }
                    values
                } else {
                    file.simple_decompress::<$t>(src).map_err(error)?
                };
                Ok(($dtype, bytemuck::cast_slice(&values).to_vec()))
            }};
        }
        match dtype {
            Some(NumberType::I16) => decode!(i16, "i2"),
            Some(NumberType::I32) => decode!(i32, "i4"),
            Some(NumberType::I64) => decode!(i64, "i8"),
            Some(NumberType::U16) => decode!(u16, "u2"),
            Some(NumberType::U32) => decode!(u32, "u4"),
            Some(NumberType::U64) => decode!(u64, "u8"),
            Some(NumberType::F16) => decode!(f16, "f2"),
            Some(NumberType::F32) => decode!(f32, "f4"),
            Some(NumberType::F64) => decode!(f64, "f8"),
            _ => Err(error("unsupported or missing PCodec dtype")),
        }
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pco_encode, m)?)?;
    m.add_function(wrap_pyfunction!(pco_decode, m)?)
}
