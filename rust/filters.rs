use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyByteArray;
use zarrs::array::{
    BytesRepresentation,
    codec::{
        ShuffleCodec,
        api::{BytesToBytesCodecTraits, CodecOptions},
    },
};

unsafe extern "C" {
    fn blosc_internal_shuffle(width: usize, len: usize, src: *const u8, dst: *mut u8);
    fn blosc_internal_unshuffle(width: usize, len: usize, src: *const u8, dst: *mut u8);
}

#[pyfunction]
fn shuffle<'py>(
    py: Python<'py>,
    data: &[u8],
    width: usize,
    reverse: bool,
) -> PyResult<Bound<'py, PyByteArray>> {
    if width <= 1 || data.is_empty() {
        return Ok(PyByteArray::new(py, data));
    }
    if matches!(width, 2 | 4 | 8) && data.len().is_multiple_of(width) {
        let transform = if reverse {
            blosc_internal_unshuffle
        } else {
            blosc_internal_shuffle
        };
        return PyByteArray::new_with(py, data.len(), |out| {
            // SAFETY: disjoint slices of equal length with no partial elements.
            py.detach(|| unsafe { transform(width, data.len(), data.as_ptr(), out.as_mut_ptr()) });
            Ok(())
        });
    }
    let bytes = py.detach(|| {
        let codec = ShuffleCodec::new(width);
        let options = CodecOptions::default();
        let result = if reverse {
            codec.decode(
                data.into(),
                &BytesRepresentation::FixedSize(data.len() as u64),
                &options,
            )
        } else {
            codec.encode(data.into(), &options)
        };
        result
            .map(|b| b.into_owned())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    })?;
    Ok(PyByteArray::new(py, &bytes))
}

#[pyfunction]
fn bitround<'py>(
    py: Python<'py>,
    data: &[u8],
    width: usize,
    dropbits: u32,
) -> PyResult<Bound<'py, PyByteArray>> {
    if !matches!(width, 2 | 4 | 8)
        || !data.len().is_multiple_of(width)
        || dropbits == 0
        || dropbits >= (width * 8) as u32
    {
        return Err(PyValueError::new_err("invalid bit rounding parameters"));
    }
    // Constant-width chunks let LLVM vectorize the rounding loop even when
    // the source isn't aligned. The returned bytearray backs the NumPy array.
    PyByteArray::new_with(py, data.len(), |out| {
        py.detach(|| {
            macro_rules! round {
                ($word:ty, $width:literal) => {{
                    let mask: $word = (1 << dropbits) - 1;
                    let (src, _) = data.as_chunks::<$width>();
                    let (dst, _) = out.as_chunks_mut::<$width>();
                    for (src, dst) in src.iter().zip(dst) {
                        let bits = <$word>::from_le_bytes(*src);
                        // Ties round to the even retained mantissa.
                        let bias = (mask >> 1) + ((bits >> dropbits) & 1);
                        *dst = (bits.wrapping_add(bias) & !mask).to_le_bytes();
                    }
                }};
            }
            match width {
                2 => round!(u16, 2),
                4 => round!(u32, 4),
                8 => round!(u64, 8),
                _ => unreachable!(),
            }
        });
        Ok(())
    })
}

#[pyfunction]
fn crc32(py: Python<'_>, data: &[u8], seed: u32) -> u32 {
    py.detach(|| {
        let mut crc = crc32fast::Hasher::new_with_initial(seed);
        crc.update(data);
        crc.finalize()
    })
}

#[pyfunction]
fn adler32(py: Python<'_>, data: &[u8], seed: u32) -> u32 {
    py.detach(|| {
        let mut adler = adler2::Adler32::from_checksum(seed);
        adler.write_slice(data);
        adler.checksum()
    })
}

// HDF5/netCDF: big-endian words, zero-padded final byte, little-endian footer.
// zarrs 0.23.14 skips the last byte for odd-length inputs.
#[pyfunction]
fn fletcher32(py: Python<'_>, data: &[u8]) -> u32 {
    py.detach(|| {
        let fold = |n: u32| (n & 0xffff) + (n >> 16);
        let (mut a, mut b) = (0u32, 0u32);
        for block in data.chunks(720) {
            for pair in block.chunks(2) {
                a += u16::from_be_bytes([pair[0], pair.get(1).copied().unwrap_or(0)]) as u32;
                b += a;
            }
            a = fold(a);
            b = fold(b);
        }
        fold(a) | (fold(b) << 16)
    })
}

// Bob Jenkins' public-domain lookup3.c (hashlittle), as used by HDF5.
fn lookup3(mut data: &[u8], seed: u32) -> u32 {
    let initial = 0xdeadbeefu32
        .wrapping_add(data.len() as u32)
        .wrapping_add(seed);
    if data.is_empty() {
        return initial;
    }
    let (mut a, mut b, mut c) = (initial, initial, initial);
    loop {
        let mut tail = [0; 12];
        let n = data.len().min(12);
        tail[..n].copy_from_slice(&data[..n]);
        let word = |i: usize| u32::from_le_bytes(tail[i..i + 4].try_into().unwrap());
        a = a.wrapping_add(word(0));
        b = b.wrapping_add(word(4));
        c = c.wrapping_add(word(8));
        if data.len() <= 12 {
            break;
        }
        data = &data[12..];
        for rot in [4, 6, 8, 16, 19, 4] {
            a = a.wrapping_sub(c) ^ c.rotate_left(rot);
            c = c.wrapping_add(b);
            (a, b, c) = (b, c, a);
        }
    }
    for rot in [14, 11, 25, 16, 4, 14, 24] {
        c = (c ^ b).wrapping_sub(b.rotate_left(rot));
        (a, b, c) = (b, c, a);
    }
    b
}

#[pyfunction]
fn jenkins_lookup3(py: Python<'_>, data: &[u8], initval: u32) -> u32 {
    py.detach(|| lookup3(data, initval))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(shuffle, m)?)?;
    m.add_function(wrap_pyfunction!(bitround, m)?)?;
    m.add_function(wrap_pyfunction!(crc32, m)?)?;
    m.add_function(wrap_pyfunction!(adler32, m)?)?;
    m.add_function(wrap_pyfunction!(fletcher32, m)?)?;
    m.add_function(wrap_pyfunction!(jenkins_lookup3, m)?)
}

#[cfg(test)]
mod tests {
    use super::lookup3;

    #[test]
    fn lookup3_seed_and_tail() {
        assert_eq!(lookup3(b"", 0xdeadbeef), 0xbd5b7dde);
        assert_eq!(lookup3(b"Four score and seven years ago", 1), 0xcd628161);
    }
}
