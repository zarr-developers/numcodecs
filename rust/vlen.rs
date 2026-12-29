//! Numcodecs vlen framing: a little-endian u32 count, then length-prefixed items.
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyString};

fn length(n: usize) -> PyResult<[u8; 4]> {
    Ok(u32::try_from(n)
        .map_err(|_| PyOverflowError::new_err("vlen length exceeds uint32"))?
        .to_le_bytes())
}

#[pyfunction]
fn vlen_encode<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    utf8: bool,
    as_bytes: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyByteArray>> {
    let mut output = length(values.len()?)?.to_vec();
    for item in values.try_iter()? {
        let item = item?;
        let normalized;
        let bytes = if let Some(convert) = as_bytes {
            normalized = convert.call1((item,))?;
            normalized.cast::<PyBytes>()?.as_bytes()
        } else if item.is_none() || item.eq(0)? {
            &[]
        } else if utf8 {
            item.cast::<PyString>()?.to_str()?.as_bytes()
        } else {
            item.cast::<PyBytes>()?.as_bytes()
        };
        output.extend_from_slice(&length(bytes.len())?);
        output.extend_from_slice(bytes);
    }
    Ok(PyByteArray::new(py, &output))
}

fn truncated() -> PyErr {
    PyValueError::new_err("corrupt buffer, data seem truncated")
}

fn read_size(data: &mut &[u8]) -> PyResult<usize> {
    let (word, rest) = data.split_first_chunk().ok_or_else(truncated)?;
    *data = rest;
    Ok(u32::from_le_bytes(*word) as usize)
}

#[pyfunction]
fn vlen_decode<'py>(
    py: Python<'py>,
    mut data: &[u8],
    utf8: bool,
    dtype: Option<&Bound<'py, PyAny>>,
    out: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let count = read_size(&mut data)
        .map_err(|_| PyValueError::new_err("corrupt buffer, missing or truncated header"))?;
    if count > data.len() / 4 {
        return Err(truncated());
    }
    let dest = py
        .import("numcodecs.vlen")?
        .call_method1("_destination", (out, count))?;
    let numpy = py.import("numpy")?;
    for index in 0..count {
        let size = read_size(&mut data)?;
        let (item, rest) = data.split_at_checked(size).ok_or_else(truncated)?;
        data = rest;
        let value = if let Some(dtype) = dtype {
            numpy.call_method1("frombuffer", (PyByteArray::new(py, item), dtype))?
        } else if utf8 {
            PyString::new(
                py,
                std::str::from_utf8(item).map_err(|e| {
                    pyo3::exceptions::PyUnicodeDecodeError::new_err_from_utf8(py, item, e)
                })?,
            )
            .into_any()
        } else {
            PyBytes::new(py, item).into_any()
        };
        dest.set_item(index, value)?;
    }
    Ok(if out.is_none() { dest } else { out.clone() })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vlen_encode, m)?)?;
    m.add_function(wrap_pyfunction!(vlen_decode, m)?)
}
