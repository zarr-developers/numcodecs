import struct
import threading
import time
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool

import numpy as np
import pytest

from numcodecs.errors import DecodeError

try:
    from numcodecs.blosc import Blosc

    from numcodecs import blosc
except ImportError:  # pragma: no cover
    pytest.skip("numcodecs.blosc not available", allow_module_level=True)


from tests.common import (
    check_backwards_compatibility,
    check_config,
    check_encode_decode,
    check_err_decode_object_buffer,
    check_err_encode_object_buffer,
    check_max_buffer_size,
)

codecs = [
    Blosc(shuffle=Blosc.SHUFFLE),
    Blosc(clevel=0, shuffle=Blosc.SHUFFLE),
    Blosc(cname='lz4', shuffle=Blosc.SHUFFLE),
    Blosc(cname='lz4', clevel=1, shuffle=Blosc.NOSHUFFLE),
    Blosc(cname='lz4', clevel=5, shuffle=Blosc.SHUFFLE),
    Blosc(cname='lz4', clevel=9, shuffle=Blosc.BITSHUFFLE),
    Blosc(cname='zlib', clevel=1, shuffle=0),
    Blosc(cname='zstd', clevel=1, shuffle=1),
    Blosc(cname='blosclz', clevel=1, shuffle=2),
    None,  # was snappy
    Blosc(shuffle=Blosc.SHUFFLE, blocksize=0),
    Blosc(shuffle=Blosc.SHUFFLE, blocksize=2**8),
    Blosc(cname='lz4', clevel=1, shuffle=Blosc.NOSHUFFLE, blocksize=2**8),
]


# mix of dtypes: integer, float, bool, string
# mix of shapes: 1D, 2D, 3D
# mix of orders: C, F
arrays = [
    np.arange(1000, dtype='i4'),
    np.linspace(1000, 1001, 1000, dtype='f8'),
    np.random.normal(loc=1000, scale=1, size=(100, 10)),
    np.random.randint(0, 2, size=1000, dtype=bool).reshape(100, 10, order='F'),
    np.random.choice([b'a', b'bb', b'ccc'], size=1000).reshape(10, 10, 10),
    np.random.randint(0, 2**60, size=1000, dtype='u8').view('M8[ns]'),
    np.random.randint(0, 2**60, size=1000, dtype='u8').view('m8[ns]'),
    np.random.randint(0, 2**25, size=1000, dtype='u8').view('M8[m]'),
    np.random.randint(0, 2**25, size=1000, dtype='u8').view('m8[m]'),
    np.random.randint(-(2**63), -(2**63) + 20, size=1000, dtype='i8').view('M8[ns]'),
    np.random.randint(-(2**63), -(2**63) + 20, size=1000, dtype='i8').view('m8[ns]'),
    np.random.randint(-(2**63), -(2**63) + 20, size=1000, dtype='i8').view('M8[m]'),
    np.random.randint(-(2**63), -(2**63) + 20, size=1000, dtype='i8').view('m8[m]'),
]


def _skip_null(codec):
    if codec is None:
        pytest.skip("codec has been removed")


@pytest.fixture(scope='module', params=[True, False, None])
def use_threads(request):
    return request.param


@pytest.mark.parametrize('array', arrays)
@pytest.mark.parametrize('codec', codecs)
def test_encode_decode(array, codec):
    _skip_null(codec)
    check_encode_decode(array, codec)


def test_config():
    codec = Blosc(cname='zstd', clevel=3, shuffle=1)
    check_config(codec)
    codec = Blosc(cname='lz4', clevel=1, shuffle=2, blocksize=2**8)
    check_config(codec)


def test_repr():
    expect = "Blosc(cname='zstd', clevel=3, shuffle=SHUFFLE, blocksize=0)"
    actual = repr(Blosc(cname='zstd', clevel=3, shuffle=Blosc.SHUFFLE, blocksize=0))
    assert expect == actual
    expect = "Blosc(cname='lz4', clevel=1, shuffle=NOSHUFFLE, blocksize=256)"
    actual = repr(Blosc(cname='lz4', clevel=1, shuffle=Blosc.NOSHUFFLE, blocksize=256))
    assert expect == actual
    expect = "Blosc(cname='zlib', clevel=9, shuffle=BITSHUFFLE, blocksize=512)"
    actual = repr(Blosc(cname='zlib', clevel=9, shuffle=Blosc.BITSHUFFLE, blocksize=512))
    assert expect == actual
    expect = "Blosc(cname='blosclz', clevel=5, shuffle=AUTOSHUFFLE, blocksize=1024)"
    actual = repr(Blosc(cname='blosclz', clevel=5, shuffle=Blosc.AUTOSHUFFLE, blocksize=1024))
    assert expect == actual


def test_eq():
    assert Blosc() == Blosc()
    assert Blosc(cname='lz4') != Blosc(cname='zstd')
    assert Blosc(clevel=1) != Blosc(clevel=9)
    assert Blosc(cname='lz4') != 'foo'


def test_compress_blocksize_default(use_threads):
    arr = np.arange(1000, dtype='i4')

    blosc.use_threads = use_threads

    # default blocksize
    enc = blosc.compress(arr, b'lz4', 1, Blosc.NOSHUFFLE)
    _, _, blocksize = blosc._cbuffer_sizes(enc)
    assert blocksize > 0

    # explicit default blocksize
    enc = blosc.compress(arr, b'lz4', 1, Blosc.NOSHUFFLE, 0)
    _, _, blocksize = blosc._cbuffer_sizes(enc)
    assert blocksize > 0


@pytest.mark.parametrize('bs', [2**7, 2**8])
def test_compress_blocksize(use_threads, bs):
    arr = np.arange(1000, dtype='i4')

    blosc.use_threads = use_threads

    enc = blosc.compress(arr, b'lz4', 1, Blosc.NOSHUFFLE, bs)
    _, _, blocksize = blosc._cbuffer_sizes(enc)
    assert blocksize == bs


def test_compress_complib(use_threads):
    arr = np.arange(1000, dtype='i4')
    expected_complibs = {
        'lz4': 'LZ4',
        'lz4hc': 'LZ4',
        'blosclz': 'BloscLZ',
        'zlib': 'Zlib',
        'zstd': 'Zstd',
    }
    blosc.use_threads = use_threads
    for cname in blosc.list_compressors():
        enc = blosc.compress(arr, cname.encode(), 1, Blosc.NOSHUFFLE)
        complib = blosc.cbuffer_complib(enc)
        expected_complib = expected_complibs[cname]
        assert complib == expected_complib
    with pytest.raises(ValueError):
        # capitalized cname
        blosc.compress(arr, b'LZ4', 1)
    with pytest.raises(ValueError):
        # bad cname
        blosc.compress(arr, b'foo', 1)


@pytest.mark.parametrize('dtype', ['i1', 'i2', 'i4', 'i8'])
def test_compress_metainfo(dtype, use_threads):
    arr = np.arange(1000, dtype=dtype)
    for shuffle in Blosc.NOSHUFFLE, Blosc.SHUFFLE, Blosc.BITSHUFFLE:
        blosc.use_threads = use_threads
        for cname in blosc.list_compressors():
            enc = blosc.compress(arr, cname.encode(), 1, shuffle)
            typesize, did_shuffle, _ = blosc._cbuffer_metainfo(enc)
            assert typesize == arr.dtype.itemsize
            assert did_shuffle == shuffle


def test_compress_autoshuffle(use_threads):
    arr = np.arange(8000)
    for dtype in 'i1', 'i2', 'i4', 'i8', 'f2', 'f4', 'f8', 'bool', 'S10':
        varr = arr.view(dtype)
        blosc.use_threads = use_threads
        for cname in blosc.list_compressors():
            enc = blosc.compress(varr, cname.encode(), 1, Blosc.AUTOSHUFFLE)
            typesize, did_shuffle, _ = blosc._cbuffer_metainfo(enc)
            assert typesize == varr.dtype.itemsize
            if typesize == 1:
                assert did_shuffle == Blosc.BITSHUFFLE
            else:
                assert did_shuffle == Blosc.SHUFFLE


def test_config_blocksize():
    # N.B., we want to be backwards compatible with any config where blocksize is not
    # explicitly stated

    # blocksize not stated
    config = {"cname": 'lz4', "clevel": 1, "shuffle": Blosc.SHUFFLE}
    codec = Blosc.from_config(config)
    assert codec.blocksize == 0

    # blocksize stated
    config = {"cname": 'lz4', "clevel": 1, "shuffle": Blosc.SHUFFLE, "blocksize": 2**8}
    codec = Blosc.from_config(config)
    assert codec.blocksize == 2**8


def test_backwards_compatibility():
    check_backwards_compatibility(Blosc.codec_id, arrays, codecs)


def _encode_worker(data):
    compressor = Blosc(cname='zlib', clevel=9, shuffle=Blosc.SHUFFLE)
    return compressor.encode(data)


def _decode_worker(enc):
    compressor = Blosc()
    return compressor.decode(enc)


@pytest.mark.parametrize('pool', [Pool, ThreadPool])
def test_multiprocessing(use_threads, pool):
    data = np.arange(1000000)
    enc = _encode_worker(data)

    pool = pool(5)

    try:
        blosc.use_threads = use_threads

        # test with process pool and thread pool

        # test encoding
        enc_results = pool.map(_encode_worker, [data] * 5)
        assert all(len(enc) == len(e) for e in enc_results)

        # test decoding
        dec_results = pool.map(_decode_worker, [enc] * 5)
        assert all(data.nbytes == len(d) for d in dec_results)

        # tidy up
        pool.close()
        pool.join()

    finally:
        blosc.use_threads = None  # restore default


def test_set_nthreads_races_global_context():
    # Regression test: blosc_set_nthreads re-creates Blosc's global context, so it must
    # be serialized against compress/decompress calls that use that context.
    data = np.arange(200_000, dtype='i4')
    stop = threading.Event()
    errors = []

    def worker():
        try:
            while not stop.is_set():
                enc = blosc.compress(data, b'lz4', 5)
                assert blosc.decompress(enc) == data.tobytes()
        except Exception as e:
            errors.append(e)

    def toggler():
        n = 1
        while not stop.is_set():
            n = 1 + (n % 4)
            blosc.set_nthreads(n)

    # force every thread onto the global-context path
    blosc.use_threads = True
    original_nthreads = blosc.get_nthreads()
    try:
        threads = [threading.Thread(target=worker) for _ in range(8)]
        threads.append(threading.Thread(target=toggler))
        for t in threads:
            t.start()
        time.sleep(1)
        stop.set()
        for t in threads:
            t.join()
    finally:
        blosc.use_threads = None  # restore default
        blosc.set_nthreads(original_nthreads)
    assert not errors


def test_err_decode_object_buffer():
    check_err_decode_object_buffer(Blosc())


def test_err_encode_object_buffer():
    check_err_encode_object_buffer(Blosc())


@pytest.mark.parametrize('codec', codecs)
def test_decompression_error_handling(codec):
    _skip_null(codec)
    with pytest.raises(RuntimeError):
        codec.decode(bytearray())
    with pytest.raises(RuntimeError):
        codec.decode(bytearray(0))


def test_blosclz_match_length_overflow():
    # GHSA-mh9h-v2h2-xr8x: a long run of 0xff length bytes used to wrap the match length in
    # blosclz_decompress to a negative number, which moved the output pointer backwards. The
    # literal run that follows was then written before the output buffer. Decode into the
    # middle of a larger array so that such a write would land in memory this test owns.
    back, block = 100_000, 4096
    marker = b'MARKER-0123456789-MARKER-012345'
    n, last = divmod(2**32 - back - 9, 255)
    body = bytes([31]) + bytes(range(32)) + b'\xe0' + b'\xff' * n + bytes([last, 15])
    body += bytes([len(marker) - 1]) + marker
    data = struct.pack('<i', len(body)) + body
    header = struct.pack('<BBBBiii', 2, 1, 0x10, 1, block, block, 20 + len(data))
    chunk = header + struct.pack('<i', 20) + data

    arena = np.zeros(4_000_000, dtype='u1')
    mid = arena.size // 2
    with pytest.raises(RuntimeError):
        Blosc().decode(chunk, out=arena[mid : mid + block])
    arena[mid : mid + block] = 0
    assert not arena.any(), 'blosc wrote outside the output buffer'


@pytest.mark.parametrize('codec', codecs)
def test_max_buffer_size(codec):
    _skip_null(codec)
    assert codec.max_buffer_size == 2**31 - 1
    check_max_buffer_size(codec)


def test_typesize_explicit():
    arr = np.arange(100).astype("int64")
    itemsize = arr.itemsize
    codec_no_type_size = Blosc(shuffle=Blosc.SHUFFLE)
    codec_itemsize = Blosc(shuffle=Blosc.SHUFFLE, typesize=itemsize)
    encoded_without_itemsize = codec_no_type_size.encode(arr.tobytes())
    encoded_with_itemsize = codec_itemsize.encode(arr.tobytes())
    # third byte encodes the `typesize`
    assert encoded_without_itemsize[3] == 1  # inferred from bytes i.e., 1
    assert encoded_with_itemsize[3] == itemsize  # given as a constructor argument


def test_typesize_less_than_1():
    with pytest.raises(ValueError, match=r"Cannot use typesize"):
        Blosc(shuffle=Blosc.SHUFFLE, typesize=0)
    compressor = Blosc(shuffle=Blosc.SHUFFLE)
    # not really something that should be done in practice, but good for testing.
    compressor._typesize = 0
    arr = np.arange(100)
    with pytest.raises(ValueError, match=r"Cannot use typesize"):
        compressor.encode(arr.tobytes())


def test_config_no_typesize():
    codec = Blosc(shuffle=Blosc.SHUFFLE, typesize=5)
    config = codec.get_config()
    assert "typesize" not in config


# A multi-block frame large enough that decoding half of it used to read past the
# end of the input and crash the interpreter.
_large_array = np.random.default_rng(0).random((1080, 1440)).astype('f4')


@pytest.mark.parametrize('codec', [c for c in codecs if c is not None])
def test_decode_ignores_trailing_bytes(codec):
    enc = codec.encode(_large_array)
    dec = codec.decode(enc + b'\x00' * 64)
    np.testing.assert_array_equal(
        np.frombuffer(dec, dtype=_large_array.dtype), _large_array.ravel()
    )


@pytest.mark.parametrize('length', [0, 1, 4, 15])
def test_decode_err_shorter_than_header(length):
    enc = Blosc(cname='lz4').encode(_large_array)
    with pytest.raises(DecodeError, match='too small to contain a blosc header'):
        Blosc().decode(enc[:length])


@pytest.mark.parametrize('codec', [c for c in codecs if c is not None])
@pytest.mark.parametrize('fraction', [0.001, 0.25, 0.5, 0.9, 0.999])
def test_decode_err_truncated(codec, fraction):
    enc = codec.encode(_large_array)
    cut = max(int(len(enc) * fraction), 16)
    with pytest.raises(DecodeError, match='compressed bytes, but the buffer holds'):
        codec.decode(enc[:cut])


def test_decode_err_header_nbytes_too_large():
    enc = bytearray(Blosc(cname='lz4').encode(_large_array))
    enc[4:8] = b'\xff\xff\xff\xff'
    with pytest.raises(DecodeError, match='decompressed bytes, more than the maximum'):
        Blosc().decode(enc)


@pytest.mark.parametrize(
    'reader', [blosc._cbuffer_sizes, blosc.cbuffer_complib, blosc._cbuffer_metainfo]
)
def test_header_reader_err_shorter_than_header(reader):
    with pytest.raises(DecodeError, match='too small to contain a blosc header'):
        reader(b'\x02\x01\x21\x04')


def test_decode_error_is_value_error_and_runtime_error():
    # Before DecodeError was added, decoding malformed input usually raised RuntimeError.
    for exc in (ValueError, RuntimeError):
        with pytest.raises(exc):
            Blosc().decode(b'\x02\x01\x21\x04')


@pytest.mark.parametrize('codec', [c for c in codecs if c is not None])
def test_decode_empty(codec):
    enc = codec.encode(np.zeros(0, dtype='f4'))
    assert codec.decode(enc) == b''
    out = np.zeros(0, dtype='f4')
    assert codec.decode(enc, out=out) is out


@pytest.mark.parametrize('cname', ['lz4', 'zstd', 'blosclz', 'zlib'])
@pytest.mark.parametrize('shuffle', [Blosc.NOSHUFFLE, Blosc.SHUFFLE, Blosc.BITSHUFFLE])
@pytest.mark.parametrize('typesize', [1, 8])
@pytest.mark.parametrize('blocksize', [0, 256])
@pytest.mark.parametrize('nbytes', [1, 127, 300, 4096, 300_001])
def test_decode_small_frames(cname, shuffle, typesize, blocksize, nbytes):
    # c-blosc stores inputs under 128 bytes uncompressed (memcpyed), and some larger
    # ones too when compression does not pay off. The other sizes give single-block
    # frames and multi-block frames with and without a partial last block, the
    # layouts the block-size and block-offset checks in _check_frame see.
    codec = Blosc(cname=cname, clevel=5, shuffle=shuffle, typesize=typesize, blocksize=blocksize)
    data = np.random.default_rng(nbytes).integers(0, 4, nbytes, dtype='u1').tobytes()
    assert codec.decode(codec.encode(data)) == data


def _patched_header(enc, **fields):
    """Return `enc` with header fields overwritten (offsets per the blosc format)."""
    enc = bytearray(enc)
    offsets = {
        'version': (0, 1),
        'flags': (2, 1),
        'typesize': (3, 1),
        'nbytes': (4, 4),
        'blocksize': (8, 4),
        'cbytes': (12, 4),
    }
    for name, value in fields.items():
        start, size = offsets[name]
        enc[start : start + size] = value.to_bytes(size, 'little')
    return bytes(enc)


# c-blosc's BLOSC_MAX_BLOCKSIZE: (INT_MAX - BLOSC_MAX_TYPESIZE * 4) // 3
_MAX_BLOCKSIZE = (2**31 - 1 - 255 * 4) // 3


@pytest.mark.parametrize(
    ('nbytes', 'blocksize'),
    [(1000, 0), (1000, 1001), (2**31 - 17, _MAX_BLOCKSIZE + 1)],
)
def test_decode_err_header_blocksize_invalid(nbytes, blocksize):
    enc = _patched_header(
        b'\x02\x01\x01\x04' + b'\x00' * 12, nbytes=nbytes, blocksize=blocksize, cbytes=16
    )
    with pytest.raises(DecodeError, match='not valid for'):
        blosc.decompress(enc)


def test_decode_err_header_bstarts_do_not_fit():
    # a 16-byte input declaring ~2 GiB must be rejected before the output is allocated
    nbytes = 2**31 - 17
    enc = _patched_header(
        b'\x02\x01\x01\x04' + b'\x00' * 12, nbytes=nbytes, blocksize=2**28, cbytes=16
    )
    with pytest.raises(DecodeError, match='cannot hold their offsets'):
        blosc.decompress(enc)


def test_decode_err_header_bstarts_partial_last_block():
    # One full block and a 1-byte last block need two offsets, but there is room for one.
    # c-blosc rejects this too, but only after the output is allocated, so match the
    # message of the header check.
    enc = _patched_header(b'\x02\x01\x01\x04' + b'\x00' * 16, nbytes=257, blocksize=256, cbytes=20)
    with pytest.raises(DecodeError, match=r'declares 2 blocks, .* cannot hold their offsets'):
        blosc.decompress(enc)


def test_decode_err_header_memcpyed_size_mismatch():
    enc = Blosc(cname='lz4', clevel=0).encode(_large_array)
    assert blosc._cbuffer_metainfo(enc)[2]
    nbytes = _large_array.nbytes // 2
    with pytest.raises(DecodeError, match='uncompressed frame'):
        Blosc().decode(_patched_header(enc, nbytes=nbytes, blocksize=nbytes))


def test_decode_err_header_cbytes_less_than_header():
    enc = Blosc(cname='lz4').encode(_large_array)
    with pytest.raises(DecodeError, match='fewer than the 16-byte header'):
        Blosc().decode(_patched_header(enc, cbytes=8))


def test_decode_err_header_typesize_zero():
    enc = _patched_header(Blosc(cname='lz4').encode(_large_array), typesize=0)
    with pytest.raises(DecodeError, match='type size of 0'):
        blosc.decompress(enc)


@pytest.mark.parametrize('version', [0, 1, 3, 255])
def test_decode_err_header_format_version(version):
    enc = _patched_header(Blosc(cname='lz4').encode(_large_array), version=version)
    with pytest.raises(DecodeError, match=f'format version {version}; expected 2'):
        Blosc().decode(enc)


def _split_frame(typesize, blocksize, nblocks, flags):
    """Return a frame of `nblocks` blocks, each split into `typesize` streams that are
    stored uncompressed and hold `blocksize // typesize` bytes."""
    stream = blocksize // typesize
    block = b''.join(
        stream.to_bytes(4, 'little') + bytes([0x40 + i]) * stream for i in range(typesize)
    )
    first = 16 + 4 * nblocks
    bstarts = b''.join((first + i * len(block)).to_bytes(4, 'little') for i in range(nblocks))
    header = _patched_header(
        b'\x02\x01' + b'\x00' * 14,
        flags=flags,
        typesize=typesize,
        nbytes=blocksize * nblocks,
        blocksize=blocksize,
        cbytes=first + nblocks * len(block),
    )
    return header + bstarts + block * nblocks


@pytest.mark.parametrize('flags', [0, 1, 4], ids=['noshuffle', 'shuffle', 'bitshuffle'])
@pytest.mark.parametrize('nblocks', [1, 3])
def test_decode_split_blocks(flags, nblocks):
    # the frame layout the test below breaks, to show that the frame is otherwise valid
    dec = Blosc().decode(
        _split_frame(typesize=16, blocksize=16 * 128, nblocks=nblocks, flags=flags)
    )
    # the streams hold 0x40, 0x41, ..., which byte shuffling turns into items of
    # 0x40 to 0x4f
    if flags == 0:
        assert dec == b''.join(bytes([0x40 + i]) * 128 for i in range(16)) * nblocks
    elif flags == 1:
        assert dec == bytes(range(0x40, 0x50)) * 128 * nblocks
    else:
        # Stream i holds the eight bit planes of byte i of every item, and each plane is
        # filled with 0x40 + i. Bit n of that value therefore sets all eight bits, or none,
        # of byte i in items n, n + 8, n + 16, ...
        items = b''.join(
            bytes(0xFF if (0x40 + i) >> n & 1 else 0 for i in range(16)) for n in range(8)
        )
        assert dec == items * 16 * nblocks


@pytest.mark.parametrize('flags', [0, 1, 4], ids=['noshuffle', 'shuffle', 'bitshuffle'])
@pytest.mark.parametrize('nblocks', [1, 3])
@pytest.mark.parametrize('extra', [1, 15])
def test_decode_err_split_blocks_not_multiple_of_typesize(flags, nblocks, extra):
    # c-blosc before 1.21.7 decodes this frame without writing the last `extra` bytes
    # of each block, so the caller would get uninitialized memory back as data
    enc = _split_frame(typesize=16, blocksize=16 * 128 + extra, nblocks=nblocks, flags=flags)
    out = np.zeros(len(enc), dtype='u1')
    with pytest.raises(DecodeError, match='not a multiple of the type size'):
        Blosc().decode(enc)
    with pytest.raises(DecodeError, match='not a multiple of the type size'):
        Blosc().decode(enc, out=out)


@pytest.mark.parametrize(
    ('typesize', 'blocksize', 'flags'),
    [
        (16, 16 * 127 + 15, 0),  # streams under 128 bytes are not split
        (17, 17 * 128 + 16, 0),  # type sizes over 16 are not split
        (16, 16 * 128 + 15, 0x10),  # the frame says its blocks are not split
    ],
)
def test_decode_unsplit_blocks_not_multiple_of_typesize(typesize, blocksize, flags):
    # one stream per block, stored uncompressed, so the block size need not be a
    # multiple of the type size
    data = bytes(range(256)) * 9
    block = blocksize.to_bytes(4, 'little') + data[:blocksize]
    header = _patched_header(
        b'\x02\x01' + b'\x00' * 14,
        flags=flags,
        typesize=typesize,
        nbytes=blocksize,
        blocksize=blocksize,
        cbytes=20 + len(block),
    )
    enc = header + (20).to_bytes(4, 'little') + block
    assert Blosc().decode(enc) == data[:blocksize]


@pytest.mark.parametrize('clibcode', [5, 6, 7])
def test_cbuffer_complib_err_unknown_code(clibcode):
    with pytest.raises(DecodeError, match='unknown compression library code'):
        blosc.cbuffer_complib(_patched_header(b'\x02\x01' + b'\x00' * 14, flags=clibcode << 5))


@pytest.mark.parametrize('shuffle', [Blosc.SHUFFLE, Blosc.BITSHUFFLE])
@pytest.mark.parametrize('blocksize', [0, 2**8, 4097])
@pytest.mark.parametrize('nbytes', [1, 31, 33, 127, 1000, 65537])
@pytest.mark.parametrize('typesize', [1, 2, 3, 4, 7, 8, 12, 16, 17, 32])
def test_shuffle_roundtrip_typesizes(typesize, nbytes, blocksize, shuffle):
    # Exercises the SIMD (un)shuffle kernels, including the scalar tail used when a
    # block is not a multiple of the vector width or the typesize.
    src = np.random.default_rng(0).integers(0, 64, nbytes, dtype='u1').tobytes()
    codec = Blosc(cname='lz4', clevel=5, shuffle=shuffle, blocksize=blocksize, typesize=typesize)
    assert bytes(codec.decode(codec.encode(src))) == src
