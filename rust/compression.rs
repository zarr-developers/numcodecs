use std::io::{ErrorKind, Read};

use base64::{Engine, engine::general_purpose::STANDARD};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyEOFError, PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::import_exception;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use zarrs::array::codec::{
    Bz2Codec, GzipCodec, ZlibCodec,
    api::{BytesToBytesCodecTraits, CodecOptions},
};
use zstd::zstd_safe;

use crate::{buffers, check_size};

import_exception!(gzip, BadGzipFile);

fn invalid_level(_: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err("invalid compression level")
}

#[pyfunction]
fn compress(py: Python<'_>, codec: &str, data: &[u8], level: i32) -> PyResult<Vec<u8>> {
    if codec == "bz2" && !(1..=9).contains(&level) {
        return Err(PyValueError::new_err(
            "compresslevel must be between 1 and 9",
        ));
    }
    let level = if level == -1 && codec != "bz2" {
        6
    } else {
        u32::try_from(level).map_err(invalid_level)?
    };
    py.detach(|| {
        let options = CodecOptions::default();
        let data = data.into();
        let result = match codec {
            "gzip" => GzipCodec::new(level)
                .map_err(invalid_level)?
                .encode(data, &options),
            "zlib" => {
                ZlibCodec::new(level.try_into().map_err(invalid_level)?).encode(data, &options)
            }
            "bz2" => Bz2Codec::new(level.try_into().map_err(invalid_level)?).encode(data, &options),
            _ => return Err(PyValueError::new_err("unknown compression codec")),
        };
        result
            .map(|b| b.into_owned())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    })
}

// Bulk inflation can finish a typical chunk in one call. If the estimate is
// too small, reuse that allocation for streaming instead of guessing again.
fn inflate_single(data: &[u8], gzip: bool, output: &mut Vec<u8>) -> bool {
    use libdeflate_sys::*;
    // libdeflate skips optional gzip header CRCs. Let the streaming reader
    // verify those headers and handle small or truncated inputs.
    if data.len() < 64 || (gzip && data[3] & 2 != 0) {
        return false;
    }
    let decode = if gzip {
        libdeflate_gzip_decompress_ex
    } else {
        libdeflate_zlib_decompress_ex
    };
    let (mut read, mut written) = (0, 0);
    // SAFETY: the empty Vec owns capacity writable bytes disjoint from data.
    // Only expose the initialized prefix when the checksum and length passed.
    unsafe {
        let decoder = libdeflate_alloc_decompressor();
        if decoder.is_null() {
            return false;
        }
        let status = decode(
            decoder,
            data.as_ptr().cast(),
            data.len(),
            output.as_mut_ptr().cast(),
            output.capacity(),
            &mut read,
            &mut written,
        );
        libdeflate_free_decompressor(decoder);
        if status != libdeflate_result_LIBDEFLATE_SUCCESS || (gzip && read != data.len()) {
            return false;
        }
        output.set_len(written);
    }
    true
}

// Inflate straight into spare capacity, avoiding the 32 KiB staging buffer.
// Never trust gzip ISIZE as an allocation hint: it is unverified and wraps at 4 GiB.
fn inflate(mut data: &[u8], gzip: bool, capacity: Option<usize>) -> PyResult<Vec<u8>> {
    use zlib_rs::{Inflate, InflateFlush, Status};

    let bound = capacity.unwrap_or(usize::MAX).saturating_add(1);
    let mut output = Vec::new();
    if gzip && data.is_empty() {
        return Ok(output);
    }
    let initial = capacity
        .unwrap_or_else(|| data.len().saturating_mul(2))
        .clamp(16384, 4 << 20);
    output
        .try_reserve_exact(initial.min(bound))
        .map_err(|_| PyMemoryError::new_err("cannot allocate inflate buffer"))?;
    if inflate_single(data, gzip, &mut output) {
        return Ok(output);
    }
    loop {
        if gzip && !data.starts_with(&[0x1f, 0x8b]) {
            return Err(BadGzipFile::new_err("Not a gzipped file"));
        }
        // 15 window bits plus the gzip wrapper flag for RFC 1952 streams.
        let mut decoder = Inflate::new(true, if gzip { 31 } else { 15 });
        loop {
            let len = output.len();
            if len == bound {
                return Ok(output); // the Python wrapper rejects oversized results
            }
            if len == output.capacity() {
                output
                    .try_reserve_exact(len.min(bound - len))
                    .map_err(|_| PyMemoryError::new_err("cannot grow inflate buffer"))?;
            }
            let available = (output.capacity() - len).min(bound - len);
            let (before_in, before_out) = (decoder.total_in(), decoder.total_out());
            let status = decoder
                .decompress_uninit(
                    data,
                    &mut output.spare_capacity_mut()[..available],
                    InflateFlush::NoFlush,
                )
                .map_err(|e| {
                    if gzip {
                        BadGzipFile::new_err(e.as_str())
                    } else {
                        PyValueError::new_err(e.as_str())
                    }
                })?;
            let read = (decoder.total_in() - before_in) as usize;
            let written = (decoder.total_out() - before_out) as usize;
            // SAFETY: total_out counts initialized bytes in the supplied spare capacity.
            unsafe { output.set_len(len + written) };
            data = &data[read..];
            if status == Status::StreamEnd {
                break;
            }
            if read == 0 && written == 0 {
                return Err(if gzip {
                    PyEOFError::new_err("incomplete or truncated gzip stream")
                } else {
                    PyValueError::new_err("incomplete or truncated zlib stream")
                });
            }
        }
        // zlib stops at the first stream. gzip accepts concatenated members
        // and zero padding, including padding between members.
        if !gzip {
            return Ok(output);
        }
        while let Some(rest) = data.strip_prefix(&[0]) {
            data = rest;
        }
        if data.is_empty() {
            return Ok(output);
        }
    }
}

fn read_stream(reader: impl Read, max: Option<usize>) -> PyResult<Vec<u8>> {
    let mut output = Vec::new();
    let count = max.map_or(u64::MAX, |n| (n as u64).saturating_add(1));
    reader.take(count).read_to_end(&mut output)?;
    Ok(output)
}

// Numcodecs accepts concatenated members. zarrs decodes just one.
// Stop after a byte beyond the supplied output, including across members.
fn bzip_members(mut data: &[u8], capacity: Option<usize>) -> PyResult<Vec<u8>> {
    let mut output = Vec::new();
    let bound = capacity.map_or(u64::MAX, |n| (n as u64).saturating_add(1));
    let mut first = true;
    while !data.is_empty() && (output.len() as u64) < bound {
        let remaining = bound - output.len() as u64;
        let start = output.len();
        if let Err(e) = bzip2::bufread::BzDecoder::new(&mut data)
            .take(remaining)
            .read_to_end(&mut output)
        {
            if e.kind() == ErrorKind::UnexpectedEof {
                return Err(PyValueError::new_err(e.to_string()));
            }
            // Python's bz2.decompress ignores trailing non-bzip2 data.
            if first {
                return Err(e.into());
            }
            output.truncate(start);
            break;
        }
        first = false;
    }
    Ok(output)
}

#[pyfunction]
fn decompress(
    py: Python<'_>,
    codec: &str,
    data: &[u8],
    capacity: Option<usize>,
) -> PyResult<Vec<u8>> {
    py.detach(|| match codec {
        "bz2" => bzip_members(data, capacity),
        "gzip" | "zlib" => inflate(data, codec == "gzip", capacity),
        _ => Err(PyValueError::new_err("unknown compression codec")),
    })
}

#[pyfunction]
fn base64_encode(py: Python<'_>, data: &[u8]) -> Vec<u8> {
    py.detach(|| STANDARD.encode(data).into_bytes())
}

#[pyfunction]
fn base64_decode(py: Python<'_>, data: &[u8]) -> PyResult<Vec<u8>> {
    py.detach(|| {
        STANDARD
            .decode(data)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    })
}

#[pyfunction]
fn lz4_compress(
    py: Python<'_>,
    data: PyBuffer<u8>,
    acceleration: i32,
) -> PyResult<Bound<'_, PyBytes>> {
    let len = buffers::size(&data)?;
    if len > 0x7e00_0000 {
        return Err(PyValueError::new_err("LZ4 input too large"));
    }
    // SAFETY: the source export is contiguous and within LZ4_MAX_INPUT_SIZE.
    // The writer holds the initialized prefix plus the full compression bound.
    unsafe {
        let bound = lz4_sys::LZ4_compressBound(len as i32);
        buffers::write_bytes(py, 4 + bound as usize, |dst| {
            dst.cast::<u32>().write_unaligned((len as u32).to_le());
            let written = lz4_sys::LZ4_compress_fast(
                data.buf_ptr().cast(),
                dst.add(4).cast(),
                len as i32,
                bound,
                acceleration,
            );
            if written <= 0 {
                return Err(PyRuntimeError::new_err("LZ4 compression error"));
            }
            Ok(4 + written as usize)
        })
    }
}

#[pyfunction]
fn lz4_decompress<'py>(
    py: Python<'py>,
    data: &[u8],
    out: Option<PyBuffer<u8>>,
    limit: Option<usize>,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    let (header, block) = data
        .split_first_chunk::<4>()
        .ok_or_else(|| PyValueError::new_err("bad input data"))?;
    let size = u32::from_le_bytes(*header) as usize;
    let invalid = || PyRuntimeError::new_err("LZ4 decompression error: invalid input data");
    if size > i32::MAX as usize || size > block.len().saturating_mul(255) {
        return Err(invalid());
    }
    let len = i32::try_from(block.len()).map_err(|_| invalid())?;
    // SAFETY: disjoint buffers, checked int lengths. Only publish the
    // result if LZ4 reports that every destination byte was initialized.
    unsafe {
        buffers::decode(py, "LZ4", size, out.as_ref(), limit, |dst| {
            let written =
                lz4_sys::LZ4_decompress_safe(block.as_ptr().cast(), dst.cast(), len, size as i32);
            if written != size as i32 {
                return Err(invalid());
            }
            Ok(())
        })
    }
}

#[pyfunction]
fn zstd_compress(
    py: Python<'_>,
    data: PyBuffer<u8>,
    level: i32,
    checksum: bool,
) -> PyResult<Bound<'_, PyBytes>> {
    use zstd_sys::*;
    let len = buffers::size(&data)?;
    let capacity = zstd_safe::compress_bound(len);
    if capacity == 0 || unsafe { ZSTD_isError(capacity) } != 0 {
        return Err(PyValueError::new_err("Zstd input too large"));
    }
    // SAFETY: the source stays exported during compression, the destination
    // has compressBound bytes, and compress2 returns the initialized length.
    unsafe {
        buffers::write_bytes(py, capacity, |dst| {
            let ctx = ZSTD_createCCtx();
            if ctx.is_null() {
                return Err(PyMemoryError::new_err("cannot allocate Zstd context"));
            }
            let mut result =
                ZSTD_CCtx_setParameter(ctx, ZSTD_cParameter::ZSTD_c_compressionLevel, level);
            if ZSTD_isError(result) == 0 && checksum {
                result = ZSTD_CCtx_setParameter(ctx, ZSTD_cParameter::ZSTD_c_checksumFlag, 1);
            }
            if ZSTD_isError(result) == 0 {
                result = ZSTD_compress2(ctx, dst.cast(), capacity, data.buf_ptr(), len);
            }
            ZSTD_freeCCtx(ctx);
            if ZSTD_isError(result) != 0 {
                return Err(PyRuntimeError::new_err("Zstd compression error"));
            }
            Ok(result)
        })
    }
}

fn invalid_zstd() -> PyErr {
    PyRuntimeError::new_err("Zstd decompression error: invalid input data")
}

fn content_size(mut data: &[u8]) -> PyResult<Option<usize>> {
    if data.is_empty() {
        return Err(invalid_zstd());
    }
    let mut total = Some(0usize);
    while !data.is_empty() {
        let len = zstd_safe::find_frame_compressed_size(data).map_err(|_| invalid_zstd())?;
        let (frame, remaining) = data.split_at(len);
        data = remaining;
        if let Some(size) = zstd_safe::get_frame_content_size(frame).map_err(|_| invalid_zstd())? {
            // Each block has at least a three-byte header and emits at most 128 KiB.
            if size > (len as u64 / 3).saturating_mul(128 * 1024) {
                return Err(invalid_zstd());
            }
            if let Some(n) = total {
                let size = usize::try_from(size).map_err(|_| invalid_zstd())?;
                total = Some(n.checked_add(size).ok_or_else(invalid_zstd)?);
            }
        } else {
            total = None;
        }
    }
    Ok(total)
}

#[pyfunction]
fn zstd_decompress<'py>(
    py: Python<'py>,
    data: &[u8],
    out: Option<PyBuffer<u8>>,
    limit: Option<usize>,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    if let Some(size) = py.detach(|| content_size(data))? {
        // SAFETY: disjoint buffers, exact decoded length checked below.
        // Zstd error codes exceed isize::MAX and cannot match a valid size.
        return unsafe {
            buffers::decode(py, "Zstd", size, out.as_ref(), limit, |dst| {
                let n =
                    zstd_sys::ZSTD_decompress(dst.cast(), size, data.as_ptr().cast(), data.len());
                if n != size {
                    return Err(invalid_zstd());
                }
                Ok(())
            })
        };
    }
    let capacity = buffers::capacity(out.as_ref())?;
    let decoded = py.detach(|| {
        let decoder = zstd::stream::Decoder::with_buffer(data).map_err(|_| invalid_zstd())?;
        read_stream(decoder, capacity.or(limit)).map_err(|_| invalid_zstd())
    })?;
    check_size(py, "Zstd", decoded.len(), capacity, limit)?;
    if let Some(buf) = out {
        // A stream without content sizes is staged until its length is verified.
        // SAFETY: capacity was checked and the Vec cannot overlap this export.
        if !decoded.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(decoded.as_ptr(), buf.buf_ptr().cast(), decoded.len())
            };
        }
        Ok(None)
    } else {
        Ok(Some(PyBytes::new(py, &decoded)))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ZSTD_VERSION", zstd_safe::version_number())?;
    m.add("ZSTD_MIN_LEVEL", zstd_safe::min_c_level())?;
    m.add("ZSTD_MAX_LEVEL", zstd_safe::max_c_level())?;
    m.add("ZSTD_DEFAULT_LEVEL", zstd::DEFAULT_COMPRESSION_LEVEL)?;
    // SAFETY: the LZ4 version query takes no arguments.
    m.add("LZ4_VERSION", unsafe { lz4_sys::LZ4_versionNumber() })?;
    m.add_function(wrap_pyfunction!(compress, m)?)?;
    m.add_function(wrap_pyfunction!(decompress, m)?)?;
    m.add_function(wrap_pyfunction!(base64_encode, m)?)?;
    m.add_function(wrap_pyfunction!(base64_decode, m)?)?;
    m.add_function(wrap_pyfunction!(lz4_compress, m)?)?;
    m.add_function(wrap_pyfunction!(lz4_decompress, m)?)?;
    m.add_function(wrap_pyfunction!(zstd_compress, m)?)?;
    m.add_function(wrap_pyfunction!(zstd_decompress, m)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguish_known_and_unknown_frame_sizes() {
        let known = zstd::bulk::compress(b"abcd", 1).unwrap();
        // Raw block with the frame-content-size flag clear.
        let unknown = b"\x28\xb5\x2f\xfd\x00\x58\x11\x00\x00ab".to_vec();
        assert_eq!(content_size(&known.repeat(3)).unwrap(), Some(12));
        assert_eq!(content_size(&[known, unknown].concat()).unwrap(), None);
    }
}
