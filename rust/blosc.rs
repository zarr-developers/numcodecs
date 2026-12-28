//! Use C-Blosc's persistent pool for threaded calls. Worker threads and
//! forked children use independent, single-threaded contexts by default.
use pyo3::buffer::PyBuffer;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, Ordering};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::buffers;
use pyo3::import_exception;
import_exception!(numcodecs.errors, DecodeError);

const MAX_SIZE: usize = i32::MAX as usize - 16;
const MAX_BLOCK: usize = (i32::MAX as usize - 255 * 4) / 3;
const MAX_THREADS: i32 = 256;
static THREADS: AtomicI32 = AtomicI32::new(1);

// Both configuration and use of the shared pool must hold this lock.
// Acquire and release it entirely within py.detach to avoid lock inversion.
static POOL: Mutex<()> = Mutex::new(());

unsafe extern "C" {
    fn blosc_set_nthreads(n: i32) -> i32;
    fn blosc_set_compressor(name: *const c_char) -> i32;
    fn blosc_set_blocksize(blocksize: usize);
    #[link_name = "blosc_compress"]
    fn compress_shared(
        level: i32,
        shuffle: i32,
        typesize: usize,
        nbytes: usize,
        src: *const c_void,
        dst: *mut c_void,
        capacity: usize,
    ) -> i32;
    #[link_name = "blosc_decompress"]
    fn decompress_shared(src: *const c_void, dst: *mut c_void, capacity: usize) -> i32;
    fn blosc_compress_ctx(
        level: i32,
        shuffle: i32,
        typesize: usize,
        nbytes: usize,
        src: *const c_void,
        dst: *mut c_void,
        capacity: usize,
        cname: *const c_char,
        blocksize: usize,
        threads: i32,
    ) -> i32;
    fn blosc_decompress_ctx(
        src: *const c_void,
        dst: *mut c_void,
        capacity: usize,
        threads: i32,
    ) -> i32;
    fn blosc_get_version_string() -> *const c_char;
    fn blosc_list_compressors() -> *const c_char;
}

#[pyfunction]
fn get_nthreads() -> i32 {
    THREADS.load(Ordering::Relaxed)
}

#[pyfunction]
fn set_nthreads(nthreads: i32) -> PyResult<i32> {
    if !(1..=MAX_THREADS).contains(&nthreads) {
        return Err(PyValueError::new_err("invalid Blosc thread count"));
    }
    Ok(THREADS.swap(nthreads, Ordering::Relaxed))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn blosc_compress<'py>(
    py: Python<'py>,
    data: PyBuffer<u8>,
    cname: &str,
    level: i32,
    shuffle: i32,
    blocksize: usize,
    typesize: usize,
    threaded: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let len = buffers::size(&data)?;
    if typesize == 0 {
        return Err(PyValueError::new_err("Cannot use typesize 0 less than 1."));
    }
    let shuffle = match shuffle {
        -1 if typesize == 1 => 2,
        -1 => 1,
        0..=2 => shuffle,
        _ => {
            return Err(PyValueError::new_err(
                "invalid shuffle argument; expected -1, 0, 1 or 2",
            ));
        }
    };
    if len > MAX_SIZE || blocksize > MAX_BLOCK {
        return Err(PyValueError::new_err(
            "Blosc buffer or block size too large",
        ));
    }
    let cname =
        CString::new(cname).map_err(|_| PyValueError::new_err("invalid compressor name"))?;
    let capacity = len + 16;
    // SAFETY: data is pinned and contiguous. C-Blosc initializes the returned
    // number of bytes, at most len + BLOSC_MAX_OVERHEAD, in a disjoint allocation.
    unsafe {
        buffers::write_bytes(py, capacity, |dst| {
            let src = data.buf_ptr();
            let n = if threaded {
                let _guard = POOL.lock().unwrap();
                blosc_set_nthreads(get_nthreads());
                if blosc_set_compressor(cname.as_ptr()) < 0 {
                    return Err(PyValueError::new_err("invalid compressor name"));
                }
                blosc_set_blocksize(blocksize);
                compress_shared(level, shuffle, typesize, len, src, dst.cast(), capacity)
            } else {
                blosc_compress_ctx(
                    level,
                    shuffle,
                    typesize,
                    len,
                    src,
                    dst.cast(),
                    capacity,
                    cname.as_ptr(),
                    blocksize,
                    1,
                )
            };
            if n <= 0 {
                return Err(PyRuntimeError::new_err(format!(
                    "error during blosc compression: {n}"
                )));
            }
            Ok(n as usize)
        })
    }
}

// C-Blosc trusts the compressed size in the header. Check it against the
// actual slice before calling C, allowing bytes after the first frame.
fn frame_size(data: &[u8]) -> PyResult<usize> {
    let Some((header, _)) = data.split_first_chunk::<16>() else {
        return Err(DecodeError::new_err(
            "buffer too small to contain a blosc header",
        ));
    };
    let version = header[0];
    let flags = header[2];
    let typesize = header[3] as usize;
    let word = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap()) as usize;
    let (size, block, compressed) = (word(4), word(8), word(12));
    if version != 2 {
        return Err(DecodeError::new_err(format!(
            "the blosc header declares format version {version}; expected 2"
        )));
    }
    if compressed < 16 {
        return Err(DecodeError::new_err(format!(
            "the blosc header declares {compressed} compressed bytes, fewer than the 16-byte header"
        )));
    }
    if compressed > data.len() {
        return Err(DecodeError::new_err(format!(
            "the blosc header declares {compressed} compressed bytes, but the buffer holds {} bytes",
            data.len()
        )));
    }
    if size > MAX_SIZE {
        return Err(DecodeError::new_err(format!(
            "the blosc header declares {size} decompressed bytes, more than the maximum of {MAX_SIZE}"
        )));
    }
    if size == 0 {
        return Ok(0);
    }
    if block == 0 || block > size || block > MAX_BLOCK {
        return Err(DecodeError::new_err(format!(
            "block size {block} is not valid for {size} decompressed bytes"
        )));
    }
    if typesize == 0 {
        return Err(DecodeError::new_err(
            "the blosc header declares a type size of 0",
        ));
    }
    if flags & 2 != 0 {
        if compressed != size + 16 {
            return Err(DecodeError::new_err("invalid size for uncompressed frame"));
        }
    } else {
        let blocks = size.div_ceil(block);
        if blocks > (compressed - 16) / 4 {
            return Err(DecodeError::new_err(format!(
                "the blosc header declares {blocks} blocks, but {compressed} compressed bytes cannot hold their offsets"
            )));
        }
        // Split blocks store one equal-sized stream per byte of an element.
        if flags & 0x10 == 0
            && typesize <= 16
            && block / typesize >= 128
            && !block.is_multiple_of(typesize)
        {
            return Err(DecodeError::new_err(
                "split block size is not a multiple of the type size",
            ));
        }
    }
    Ok(size)
}

#[pyfunction]
fn blosc_decompress<'py>(
    py: Python<'py>,
    data: &[u8],
    out: Option<PyBuffer<u8>>,
    limit: Option<usize>,
    threaded: bool,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    let size = frame_size(data)?;
    // SAFETY: frame_size checked the immutable input and the destination is
    // disjoint. Raw frames have exactly size payload bytes. Zero fresh output
    // for compressed frames as defense against incomplete C-Blosc block writes.
    unsafe {
        buffers::decode(py, "Blosc", size, out.as_ref(), limit, |dst| {
            if size == 0 {
                return Ok(());
            }
            // BLOSC_MEMCPYED without the reserved future-format flag.
            if data[2] & 0x0a == 0x02 {
                std::ptr::copy_nonoverlapping(data.as_ptr().add(16), dst, size);
                return Ok(());
            }
            if out.is_none() {
                dst.write_bytes(0, size);
            }
            let written = if threaded {
                let _guard = POOL.lock().unwrap();
                blosc_set_nthreads(get_nthreads());
                decompress_shared(data.as_ptr().cast(), dst.cast(), size)
            } else {
                blosc_decompress_ctx(data.as_ptr().cast(), dst.cast(), size, 1)
            };
            if written != size as i32 {
                return Err(DecodeError::new_err(format!(
                    "error during blosc decompression: expected {size} bytes, got {written}"
                )));
            }
            Ok(())
        })
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // SAFETY: both queries return static, NUL-terminated library strings.
    unsafe {
        m.add(
            "BLOSC_VERSION",
            CStr::from_ptr(blosc_get_version_string()).to_string_lossy(),
        )?;
        m.add(
            "BLOSC_COMPRESSORS",
            CStr::from_ptr(blosc_list_compressors()).to_string_lossy(),
        )?;
    }
    m.add("BLOSC_MAX_THREADS", MAX_THREADS)?;
    m.add_function(wrap_pyfunction!(get_nthreads, m)?)?;
    m.add_function(wrap_pyfunction!(set_nthreads, m)?)?;
    m.add_function(wrap_pyfunction!(blosc_compress, m)?)?;
    m.add_function(wrap_pyfunction!(blosc_decompress, m)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_bounds_precede_allocation() {
        let mut frame = [2, 1, 2, 1, 1, 0, 0, 0, 1, 0, 0, 0, 17, 0, 0, 0, 42];
        for end in 0..frame.len() {
            assert!(frame_size(&frame[..end]).is_err());
        }
        assert_eq!(frame_size(&frame).unwrap(), 1);
        frame[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(frame_size(&frame).is_err());
    }
}
