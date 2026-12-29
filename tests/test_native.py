"""Cross-check the Rust extension against independent readers and writers."""

import bz2
import gzip
import struct
import zlib

import numpy as np
import pytest

import numcodecs as nc


@pytest.mark.parametrize(
    ('codec', 'library'), [(nc.GZip(), gzip), (nc.Zlib(), zlib), (nc.BZ2(), bz2)]
)
@pytest.mark.parametrize('data', [b'', bytes(range(256)) * 512], ids=['empty', 'multi-block'])
def test_stdlib_compatibility(codec, library, data):
    assert library.decompress(codec.encode(data)) == data
    assert codec.decode(library.compress(data)) == data


@pytest.mark.parametrize(('codec', 'library'), [(nc.GZip(), gzip), (nc.BZ2(), bz2)])
def test_concatenated_members(codec, library):
    assert codec.decode(library.compress(b'left') + library.compress(b'right')) == b'leftright'


def test_base64_permissive_decode():
    assert nc.Base64().decode(b'Y WJj\nZA====') == b'abcd'


def test_lz4_block_api():
    data = b'payload' * 100
    block = nc.lz4.compress(data, acceleration=2)
    assert struct.unpack_from('<I', block)[0] == len(data)
    assert nc.LZ4().decode(block) == data


def test_blosc_bytes_compressor_name():
    codec = nc.Blosc(cname=b'lz4')
    assert codec.decode(codec.encode(b'payload')) == b'payload'


def test_blosc_disables_inherited_thread_pool(monkeypatch):
    monkeypatch.setattr(nc.blosc, 'use_threads', True)
    monkeypatch.setattr(nc.blosc, '_importer_pid', -1)
    assert not nc.blosc._get_use_threads()


@pytest.mark.parametrize('codec', [nc.Blosc(), nc.LZ4(), nc.Zstd(), nc.BZ2(), nc.GZip(), nc.Zlib()])
def test_readonly_and_undersized_destinations(codec):
    encoded = codec.encode(b'payload')
    with pytest.raises(ValueError):
        codec.decode(encoded, out=bytes(7))
    dest = bytearray(b'----')
    with pytest.raises(ValueError):
        codec.decode(encoded, out=dest)
    assert dest == b'----'


@pytest.mark.parametrize('codec', [nc.Blosc(), nc.LZ4(), nc.Zstd()])
def test_empty_frame(codec):
    encoded = codec.encode(b'')
    assert codec.decode(encoded) == b''
    out = bytearray()
    assert codec.decode(encoded, out=out) is out


def test_fletcher32_odd_length():
    # The unpaired byte is the high byte of the final HDF5 word.
    codec = nc.Fletcher32()
    assert codec.encode(b'abc') == b'abc' + struct.pack('<I', 0x25C5C462)
    with pytest.raises(RuntimeError, match='fletcher32'):
        codec.decode(b'abd' + codec.encode(b'abc')[-4:])
    with pytest.raises(ValueError, match='too short'):
        codec.decode(b'abc')


def test_vlen_utf8_framing():
    codec = nc.VLenUTF8()
    encoded = struct.pack('<III', 2, 0, 2) + 'ß'.encode()
    assert codec.encode([None, 'ß']) == encoded
    with pytest.raises(UnicodeDecodeError):
        codec.decode(encoded[:-1] + b'\xff')
    with pytest.raises(ValueError, match='contiguous'):
        codec.decode(encoded, out=np.empty(4, dtype=object)[::2])


@pytest.mark.parametrize('dtype', ['u2', 'u4', 'u8', 'i2', 'i4', 'i8', 'f2', 'f4', 'f8'])
def test_pcodec_self_describing(dtype):
    codec = nc.PCodec(equal_pages_up_to=11)
    for count in (0, 300):
        data = np.arange(count, dtype=dtype)
        decoded = codec.decode(codec.encode(data))
        np.testing.assert_array_equal(decoded, data, strict=True)


def test_pcodec_rejects_zero_page_size():
    with pytest.raises(ValueError):
        nc.PCodec(equal_pages_up_to=0).encode(np.arange(16))


def test_pcodec_dtype_validation():
    codec = nc.PCodec()
    data = np.arange(16, dtype='i4')
    with pytest.raises(ValueError, match='unsupported PCodec dtype'):
        codec.encode(data.astype(data.dtype.newbyteorder()))
    with pytest.raises(ValueError, match='expected output dtype'):
        codec.decode(codec.encode(data), out=np.empty_like(data, dtype='f4'))


@pytest.mark.parametrize('dtype', ['>f2', '<f4', '>f8'])
def test_bitround_ties_to_even(dtype):
    values = np.array([1.125, 1.375, -1.125, -1.375], dtype=dtype)
    codec = nc.BitRound(keepbits=2)
    result = codec.decode(codec.encode(values))
    np.testing.assert_array_equal(result, np.array([1, 1.5, -1, -1.5], dtype=dtype), strict=True)


def test_gzip_padding():
    encoded = gzip.compress(b'left') + bytes(8) + gzip.compress(b'right') + bytes(8)
    assert nc.GZip().decode(encoded) == b'leftright'


def test_bz2_trailing_bytes():
    assert nc.BZ2().decode(bz2.compress(b'payload') + bytes(8)) == b'payload'
    assert nc.BZ2().decode(b'') == b''


@pytest.mark.parametrize(
    ('codec', 'error'), [(nc.GZip(), EOFError), (nc.BZ2(), ValueError), (nc.Zlib(), zlib.error)]
)
def test_truncated_stream(codec, error):
    with pytest.raises(error):
        codec.decode(codec.encode(b'payload')[:-1])


@pytest.mark.parametrize('codec', [nc.Blosc(), nc.LZ4(), nc.Zstd(checksum=True)])
def test_decode_overlapping_buffers(codec):
    # The compressed input must remain stable while out overwrites its storage.
    values = np.arange(65536, dtype='<u2').reshape((256, 256), order='F')
    frame = codec.encode(values)
    size = values.nbytes
    arena = bytearray(b'!' + bytes(max(len(frame), size)) + b'?')
    source = memoryview(arena)[1 : len(frame) + 1]
    source[:] = frame
    dest = memoryview(arena)[1 : size + 1]
    assert codec.decode(source, out=dest) is dest
    assert bytes(dest) == values.tobytes(order='F')
    assert arena[0] == ord('!')
    assert arena[-1] == ord('?')


@pytest.mark.parametrize('codec', [nc.Blosc(), nc.LZ4(), nc.Zstd()])
def test_decode_into_larger_output(codec):
    data = bytes(range(251)) * 1000
    dest = bytearray(len(data)) + b'untouched'
    assert codec.decode(codec.encode(data), out=dest) is dest
    assert dest == data + b'untouched'


@pytest.mark.parametrize(('codec', 'library'), [(nc.GZip(), gzip), (nc.Zlib(), zlib)])
def test_bulk_and_streaming_inflate(codec, library):
    for payload in [np.random.default_rng(42).bytes(65536), bytes(1 << 20)]:
        frame = library.compress(payload)
        assert codec.decode(frame) == payload
        dest = bytearray(len(payload))
        assert codec.decode(frame, out=dest) is dest
        assert dest == payload
        small = bytearray(b'x' * (len(payload) - 1))
        with pytest.raises(ValueError):
            codec.decode(frame, out=small)
        assert small == b'x' * len(small)
        with pytest.raises((gzip.BadGzipFile, zlib.error)):
            codec.decode(frame[:-1] + bytes([frame[-1] ^ 1]))


def test_bulk_gzip_multiple_members_and_padding():
    data = np.random.default_rng(42).bytes(65536)
    frame = gzip.compress(data) + bytes(3) + gzip.compress(data) + bytes(5)
    assert nc.GZip().decode(frame) == data * 2
    with pytest.raises(gzip.BadGzipFile):
        nc.GZip().decode(frame + b'garbage')


@pytest.mark.parametrize('width', [2, 3, 4, 8])
def test_shuffle_byte_planes(width):
    data = np.arange(257 * width, dtype='u1')
    planes = data.reshape(-1, width).T.tobytes()
    codec = nc.Shuffle(width)
    assert codec.encode(data).tobytes() == planes
    assert codec.decode(planes).tobytes() == data.tobytes()


@pytest.mark.parametrize('invalid', [b'', b'\x08\x00', b'\x01'])
def test_invalid_packbits_padding(invalid):
    with pytest.raises(ValueError, match='padding'):
        nc.PackBits().decode(invalid)
