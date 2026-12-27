import itertools
import struct
import tracemalloc

import numpy as np
import pytest

try:
    from numcodecs.lz4 import LZ4
except ImportError:  # pragma: no cover
    pytest.skip("numcodecs.lz4 not available", allow_module_level=True)


from tests.common import (
    check_backwards_compatibility,
    check_config,
    check_encode_decode,
    check_err_decode_object_buffer,
    check_err_encode_object_buffer,
    check_max_buffer_size,
    check_repr,
)

codecs = [
    LZ4(),
    LZ4(acceleration=-1),
    LZ4(acceleration=0),
    LZ4(acceleration=1),
    LZ4(acceleration=10),
    LZ4(acceleration=100),
    LZ4(acceleration=1000000),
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


def test_encode_decode():
    for arr, codec in itertools.product(arrays, codecs):
        check_encode_decode(arr, codec)


def test_config():
    for codec in codecs:
        check_config(codec)


def test_repr():
    check_repr("LZ4(acceleration=1)")
    check_repr("LZ4(acceleration=100)")


def test_backwards_compatibility():
    check_backwards_compatibility(LZ4.codec_id, arrays, codecs)


def test_err_decode_object_buffer():
    check_err_decode_object_buffer(LZ4())


def test_err_encode_object_buffer():
    check_err_encode_object_buffer(LZ4())


def test_max_buffer_size():
    for codec in codecs:
        assert codec.max_buffer_size == 0x7E000000
        check_max_buffer_size(codec)


def test_decode_most_compressible_block():
    # One literal, a match extended by `n_ext` bytes of 255 each, and the five literals that
    # must end a block: no valid block expands by more than this.
    for n_ext in (0, 1, 2, 10, 1000, 100_000):
        match_length = 4 + 15 + 255 * n_ext + 254
        block = b"\x1fA\x01\x00" + b"\xff" * n_ext + b"\xfe" + b"\x50AAAAA"
        size = 1 + match_length + 5
        assert LZ4().decode(struct.pack("<I", size) + block) == b"A" * size


@pytest.mark.parametrize("payload_size", [0, 1, 100])
def test_err_decode_impossible_size(payload_size):
    # A block of n bytes cannot decode to more than 255 * n bytes, so a header that says
    # otherwise is refused before the output is allocated.
    for size in (255 * payload_size + 1, 64 * 1024 * 1024):
        tracemalloc.start()
        try:
            with pytest.raises(RuntimeError, match="LZ4 decompression error: invalid input data"):
                LZ4().decode(struct.pack("<I", size) + bytes(payload_size))
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 1024 * 1024
