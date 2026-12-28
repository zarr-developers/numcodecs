//! Buffer exports pin the allocation for the duration of a native call.
//! Only pass raw pointers into C for caller-owned mutable memory. Do not
//! create Rust references to it. Decoders always parse immutable input.
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::ffi::compat;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::mem::MaybeUninit;

pub fn size(buf: &PyBuffer<u8>) -> PyResult<usize> {
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("expected a contiguous byte buffer"));
    }
    Ok(buf.len_bytes())
}

pub fn capacity(out: Option<&PyBuffer<u8>>) -> PyResult<Option<usize>> {
    out.map(|buf| {
        if buf.readonly() {
            return Err(PyValueError::new_err("destination buffer is read-only"));
        }
        size(buf)
    })
    .transpose()
}

/// Decode directly into an exported destination or a fresh Python bytes object.
///
/// # Safety
/// The callback must initialize all len bytes on success and stay within
/// those bounds even on failure. It must not retain the pointer.
pub unsafe fn decode<'py>(
    py: Python<'py>,
    codec: &str,
    len: usize,
    out: Option<&PyBuffer<u8>>,
    limit: Option<usize>,
    write: impl FnOnce(*mut u8) -> PyResult<()> + Send,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    crate::check_size(py, codec, len, capacity(out)?, limit)?;
    if let Some(buf) = out {
        // Empty exporters may use a null pointer. Use a valid zero-length buffer.
        py.detach(|| {
            write(if len == 0 {
                [].as_mut_ptr()
            } else {
                buf.buf_ptr().cast()
            })
        })?;
        Ok(None)
    } else {
        // SAFETY: successful decoders guarantee the full requested length.
        unsafe { write_bytes(py, len, |dst| write(dst).map(|()| len)) }.map(Some)
    }
}

/// Allocate a Python result once and commit only the bytes written.
/// The PyO3 compatibility layer implements the writer on Python before 3.15.
///
/// # Safety
/// The callback must initialize exactly the prefix it reports on success and
/// must never write beyond capacity or retain the pointer.
pub unsafe fn write_bytes(
    py: Python<'_>,
    capacity: usize,
    write: impl FnOnce(*mut u8) -> PyResult<usize> + Send,
) -> PyResult<Bound<'_, PyBytes>> {
    struct Writer(*mut compat::PyBytesWriter);
    impl Drop for Writer {
        fn drop(&mut self) {
            // SAFETY: this writer has not been consumed by FinishWithSize.
            unsafe { compat::PyBytesWriter_Discard(self.0) };
        }
    }
    let bound = isize::try_from(capacity.max(1))
        .map_err(|_| PyMemoryError::new_err("output exceeds Python buffer capacity"))?;
    // SAFETY: the writer owns a private allocation of at least capacity bytes.
    // Python cannot observe it until the callback has initialized the prefix.
    unsafe {
        let writer = compat::PyBytesWriter_Create(bound);
        if writer.is_null() {
            return Err(PyErr::fetch(py));
        }
        let writer = Writer(writer);
        let bytes = std::slice::from_raw_parts_mut(
            compat::PyBytesWriter_GetData(writer.0).cast::<MaybeUninit<u8>>(),
            capacity,
        );
        let written = py.detach(|| write(bytes.as_mut_ptr().cast()))?;
        assert!(written <= capacity);
        let result = compat::PyBytesWriter_FinishWithSize(writer.0, written as isize);
        std::mem::forget(writer);
        Ok(Bound::from_owned_ptr_or_err(py, result)?.cast_into_unchecked())
    }
}
