//! NumPy-backed array transforms. Let NumPy implement promotion, endian
//! conversion, overflow and casting (including datetime and string dtypes).
use pyo3::basic::CompareOp;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice};

#[pyfunction]
fn delta<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dtype: &Bound<'py, PyAny>,
    reverse: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let result = np.call_method1("empty_like", (values, dtype))?;
    if reverse {
        let kwargs = PyDict::new(py);
        kwargs.set_item("out", &result)?;
        np.call_method("cumsum", (values,), Some(&kwargs))?;
    } else if !values.is_empty()? {
        result.set_item(0, values.get_item(0)?)?;
        let tail = PySlice::new(py, 1, values.len()? as isize, 1);
        result.set_item(tail, np.call_method1("diff", (values,))?)?;
    }
    Ok(result)
}

#[pyfunction]
fn fixed_scale_offset<'py>(
    values: &Bound<'py, PyAny>,
    offset: &Bound<'py, PyAny>,
    scale: &Bound<'py, PyAny>,
    reverse: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if reverse {
        values.div(scale)?.add(offset)
    } else {
        values.sub(offset)?.mul(scale)?.call_method0("round")
    }
}

#[pyfunction]
fn quantize<'py>(values: &Bound<'py, PyAny>, digits: f64) -> PyResult<Bound<'py, PyAny>> {
    // Match the decimal precision and binary step chosen by numcodecs.
    let exponent = 10f64.powf(-digits).log10();
    let exponent = if exponent < 0.0 {
        exponent.floor()
    } else {
        exponent.ceil()
    };
    let bits = 10f64.powf(-exponent).log2().ceil();
    let scale = bits.exp2();
    if !scale.is_finite() || scale == 0.0 {
        return Err(PyValueError::new_err("quantization scale is out of range"));
    }
    values.mul(scale)?.call_method0("round")?.div(scale)
}

#[pyfunction]
fn categorize<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    labels: &Bound<'py, PyAny>,
    dtype: &Bound<'py, PyAny>,
    reverse: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let output = if reverse {
        np.call_method1("full_like", (values, "", dtype))?
    } else {
        np.call_method1("zeros_like", (values, dtype))?
    };
    // Index zero is reserved for unknown values. Keep the last match
    // for duplicate labels and support arbitrary object-array comparisons.
    for (i, label) in labels.try_iter()?.enumerate() {
        let label = label?;
        if reverse {
            output.set_item(values.rich_compare(i + 1, CompareOp::Eq)?, label)?;
        } else {
            output.set_item(values.rich_compare(label, CompareOp::Eq)?, i + 1)?;
        }
    }
    Ok(output)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(delta, m)?)?;
    m.add_function(wrap_pyfunction!(fixed_scale_offset, m)?)?;
    m.add_function(wrap_pyfunction!(quantize, m)?)?;
    m.add_function(wrap_pyfunction!(categorize, m)?)
}
