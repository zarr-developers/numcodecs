import numpy as np
import pytest
from numpy.testing import assert_array_equal

import numcodecs
from numcodecs.delta import Delta
from numcodecs.zigzag import ZigZag
from tests.common import check_config, check_repr


@pytest.mark.parametrize("bits", [8, 16, 32, 64])
@pytest.mark.parametrize("byteorder", ["<", ">"])
def test_round_trip_extremes(bits, byteorder):
    dtype = np.dtype(f"{byteorder}i{bits // 8}")
    unsigned = np.dtype(f"{byteorder}u{bits // 8}")
    info = np.iinfo(dtype)
    arr = np.array([0, -1, 1, -2, 2, info.min, info.max], dtype=dtype)
    codec = ZigZag(dtype=dtype)
    encoded = codec.encode(arr)
    expected = np.array(
        [0, 1, 2, 3, 4, int(np.iinfo(unsigned).max), int(np.iinfo(unsigned).max) - 1],
        dtype=unsigned,
    )
    assert_array_equal(encoded, expected)
    assert encoded.dtype == unsigned
    decoded = codec.decode(encoded.tobytes())
    assert_array_equal(decoded, arr)
    assert decoded.dtype == dtype


@pytest.mark.parametrize("order", ["C", "F"])
def test_multidimensional(order):
    arr = np.array([[1, -2, 3], [-4, 5, -6]], dtype="i2", order=order)
    codec = ZigZag(dtype=arr.dtype)
    flat = arr.reshape(-1, order=order)
    encoded = codec.encode(arr)
    assert_array_equal(codec.decode(encoded), flat)
    out = np.empty_like(arr, order=order)
    assert codec.decode(encoded, out=out) is out
    assert_array_equal(out.reshape(-1, order=order), flat)
    raw = bytearray(arr.nbytes)
    assert codec.decode(encoded, out=raw) is raw
    assert bytes(raw) == flat.tobytes()


def test_empty():
    codec = ZigZag(dtype="i8")
    arr = np.empty(0, dtype="i8")
    assert codec.encode(arr).size == 0
    assert codec.decode(codec.encode(arr)).size == 0


def test_after_delta():
    arr = np.array([10, 9, 11, -100, -99], dtype="i4")
    delta = Delta(dtype="i4")
    zigzag = ZigZag(dtype="i4")
    encoded = zigzag.encode(delta.encode(arr))
    assert_array_equal(encoded, [20, 1, 4, 221, 2])
    assert_array_equal(delta.decode(zigzag.decode(encoded)), arr)


def test_config_and_repr():
    codec = ZigZag(dtype="<i4")
    check_config(codec)
    assert numcodecs.get_codec(codec.get_config()) == ZigZag(dtype="<i4")
    check_repr("ZigZag(dtype='<i4')")


@pytest.mark.parametrize("dtype", ["u1", "f4", "?", "U2", "M8[s]", object])
def test_unsupported_dtype(dtype):
    with pytest.raises(ValueError, match="ZigZag only supports"):
        ZigZag(dtype=dtype)


def test_output_size_mismatch():
    codec = ZigZag(dtype="i4")
    with pytest.raises(ValueError, match="output buffer size"):
        codec.decode(codec.encode(np.arange(3, dtype="i4")), out=bytearray(4))
