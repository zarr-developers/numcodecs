//! Native kernels for the Python numcodecs API.
mod arrays;
mod blosc;
mod buffers;
mod compression;
mod filters;
mod pcodec;
mod vlen;

use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

// The caller's output size takes precedence over the process-wide limit.
// For unknown-size streams, check one byte beyond the bound to detect overflow.
fn check_size(
    py: Python<'_>,
    codec: &str,
    size: usize,
    capacity: Option<usize>,
    limit: Option<usize>,
) -> PyResult<()> {
    if size > isize::MAX as usize {
        return Err(PyMemoryError::new_err(
            "decoded size exceeds Python buffer capacity",
        ));
    }
    if let Some(cap) = capacity {
        if size > cap {
            return Err(PyValueError::new_err(format!(
                "destination buffer too small; expected at least {size}, got {cap}"
            )));
        }
    } else if let Some(max) = limit
        && size > max
    {
        py.import("numcodecs.limits")?
            .call_method1("_check_decompressed_size", (codec, size, max))?;
    }
    Ok(())
}

#[pymodule(gil_used = false)]
fn _numcodecs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    arrays::register(m)?;
    blosc::register(m)?;
    compression::register(m)?;
    filters::register(m)?;
    pcodec::register(m)?;
    vlen::register(m)
}
