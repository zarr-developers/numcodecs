import itertools

import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal, assert_array_equal

from numcodecs.quantize import Quantize
from tests.common import (
    check_backwards_compatibility,
    check_config,
    check_encode_decode,
    check_repr,
)

arrays = [
    np.linspace(100, 200, 1000, dtype='<f8'),
    np.random.normal(loc=0, scale=1, size=1000).astype('<f8'),
    np.linspace(100, 200, 1000, dtype='<f8').reshape(100, 10),
    np.linspace(100, 200, 1000, dtype='<f8').reshape(100, 10, order='F'),
    np.linspace(100, 200, 1000, dtype='<f8').reshape(10, 10, 10),
]


codecs = [
    Quantize(digits=-1, dtype='<f8', astype='<f2'),
    Quantize(digits=0, dtype='<f8', astype='<f2'),
    Quantize(digits=1, dtype='<f8', astype='<f2'),
    Quantize(digits=5, dtype='<f8', astype='<f4'),
    Quantize(digits=12, dtype='<f8', astype='<f8'),
]


def test_encode_decode():
    for arr, codec in itertools.product(arrays, codecs):
        check_encode_decode(arr, codec, precision=codec.digits)


def test_encode():
    for arr, codec in itertools.product(arrays, codecs):
        if arr.flags.f_contiguous:
            order = 'F'
        else:
            order = 'C'
        enc = codec.encode(arr).reshape(arr.shape, order=order)
        assert_array_almost_equal(arr, enc, decimal=codec.digits)


@pytest.mark.parametrize(
    ('digits', 'smallest'), [(1, 0), (5, 0), (6, 0), (7, 2**-24), (400, 2**-24)]
)
def test_encode_float16(digits, smallest):
    arr = np.array([0, 1, 4096, 5000, -65504, 2**-24], dtype='f2')
    enc = Quantize(digits, dtype='f2').encode(arr)
    expected = np.array([0, 1, 4096, 5000, -65504, smallest], dtype='f2')
    assert_array_equal(enc, expected, strict=True)


def test_encode_float16_rounding():
    # Halfway between multiples of 1/16, round to the even multiple.
    arr = np.array([-5 / 32, -3 / 32, 3 / 32, 5 / 32, 4096], dtype='>f2')
    original = arr.copy()
    enc = Quantize(1, dtype='>f2', astype='<f4').encode(arr)
    expected = np.array([-0.125, -0.125, 0.125, 0.125, 4096], dtype='<f4')
    assert_array_equal(enc, expected, strict=True)
    assert_array_equal(arr, original)


@pytest.mark.parametrize('astype', [None, np.dtype('f4').newbyteorder()])
def test_encode_0d_non_native_byteorder(astype):
    arr = np.array(1, dtype=np.dtype('f2').newbyteorder())
    codec = Quantize(1, dtype=arr.dtype, astype=astype)
    enc = codec.encode(arr)
    expected = np.array(1, dtype=arr.dtype if astype is None else astype)
    assert enc.shape == ()
    assert enc.dtype == expected.dtype
    assert enc.tobytes() == expected.tobytes()
    assert_array_equal(codec.decode(enc), arr, strict=True)


def test_decode():
    # decode is a no-op
    for arr, codec in itertools.product(arrays, codecs):
        enc = codec.encode(arr)
        dec = codec.decode(enc)
        assert_array_equal(enc, dec)


def test_config():
    for codec in codecs:
        check_config(codec)


def test_repr():
    check_repr("Quantize(digits=2, dtype='<f8', astype='<f2')")


def test_errors():
    with pytest.raises(ValueError):
        Quantize(digits=2, dtype='i4')
    with pytest.raises(ValueError):
        Quantize(digits=2, dtype=object)
    with pytest.raises(ValueError):
        Quantize(digits=2, dtype='f8', astype=object)


def test_backwards_compatibility():
    precision = [codec.digits for codec in codecs]
    check_backwards_compatibility(Quantize.codec_id, arrays, codecs, precision=precision)
