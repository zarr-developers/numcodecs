import unittest

import numpy as np
import pytest

try:
    from numcodecs.vlen import VLenArray
except ImportError as e:  # pragma: no cover
    raise unittest.SkipTest("vlen-array not available") from e
from tests.common import (
    assert_array_items_equal,
    check_backwards_compatibility,
    check_config,
    check_encode_decode_array,
    check_repr,
)

arrays = [
    np.array([np.array([1, 2, 3]), np.array([4]), np.array([5, 6])] * 300, dtype=object),
    np.array([np.array([1, 2, 3]), np.array([4]), np.array([5, 6])] * 300, dtype=object).reshape(
        90, 10
    ),
]


codecs = [
    VLenArray('<i1'),
    VLenArray('<i2'),
    VLenArray('<i4'),
    VLenArray('<i8'),
    VLenArray('<u1'),
    VLenArray('<u2'),
    VLenArray('<u4'),
    VLenArray('<u8'),
]


def test_encode_decode():
    for arr in arrays:
        for codec in codecs:
            check_encode_decode_array(arr, codec)


def test_config():
    codec = VLenArray('<i8')
    check_config(codec)


def test_repr():
    check_repr("VLenArray(dtype='<i8')")


def test_backwards_compatibility():
    check_backwards_compatibility(VLenArray.codec_id, arrays, codecs)


def test_encode_errors():
    codec = VLenArray('<i8')
    with pytest.raises(ValueError):
        codec.encode('foo')
    with pytest.raises(ValueError):
        codec.encode(['foo', 'bar'])


def test_decode_errors():
    codec = VLenArray('<i8')
    with pytest.raises(TypeError):
        codec.decode(1234)
    # these should look like corrupt data
    with pytest.raises(ValueError):
        codec.decode(b'foo')
    with pytest.raises(ValueError):
        codec.decode(np.arange(2, 3, dtype='i4'))
    with pytest.raises(ValueError):
        codec.decode(np.arange(10, 20, dtype='i4'))
    with pytest.raises(TypeError):
        codec.decode('foo')

    # test out parameter
    enc = codec.encode(arrays[0])
    with pytest.raises(TypeError):
        codec.decode(enc, out=b'foo')
    with pytest.raises(TypeError):
        codec.decode(enc, out='foo')
    with pytest.raises(TypeError):
        codec.decode(enc, out=123)
    with pytest.raises(ValueError):
        codec.decode(enc, out=np.zeros(10, dtype='i4'))


def test_encode_none():
    a = np.array([[1, 3], None, [4, 7]], dtype=object)
    codec = VLenArray(int)
    enc = codec.encode(a)
    dec = codec.decode(enc)
    expect = np.array([np.array([1, 3]), np.array([]), np.array([4, 7])], dtype=object)
    assert_array_items_equal(expect, dec)


@pytest.mark.parametrize('dtype', ['S1', 'U2', 'S30'])
@pytest.mark.parametrize(
    'item',
    [np.arange(3, dtype='m8[s]'), np.timedelta64(1, 's'), [np.arange(3, dtype='>m8[ns]')]],
    ids=['array', 'scalar', 'nested'],
)
def test_encode_timedelta_text(item, dtype):
    # GHSA-gxfm-xm57-rggc
    values = np.empty(2, dtype=object)
    values[1] = item
    with pytest.raises(ValueError, match='conversion between'):
        VLenArray(dtype).encode(values)


def test_encode_decode_text():
    arr = np.array(
        [np.array(['a', 'bc']), None, ['d'], np.array(['e'], dtype=object)], dtype=object
    )
    for dtype in 'S2', 'U2':
        codec = VLenArray(dtype)
        dec = codec.decode(codec.encode(arr))
        assert [x.astype('U2').tolist() for x in dec] == [['a', 'bc'], [], ['d'], ['e']]


def test_encode_multidimensional_item():
    values = np.empty(1, dtype=object)
    values[0] = np.zeros((2, 2), dtype='i4')
    with pytest.raises(ValueError, match='1-dimensional'):
        VLenArray('i4').encode(values)


def test_encode_mixed_list_text():
    # each item of a list is converted to text on its own
    codec = VLenArray('U4')
    arr = np.empty(2, dtype=object)
    arr[:] = [[1.5, 2], [True, 1]]
    dec = codec.decode(codec.encode(arr))
    assert [x.tolist() for x in dec] == [['1.5', '2'], ['True', '1']]


@pytest.mark.parametrize("bad", [b"bad", b"\xff" * 10])
def test_encode_err_bytes_not_dates(bad):
    # numpy < 2.5.5 crashes the interpreter if it converts these directly, see `astype_checked`
    dates = np.array([b"2026-12-22"] * 100_000 + [bad], dtype="S10")
    codec = VLenArray("M8[D]")
    items = np.empty(1, dtype=object)
    items[0] = dates
    with pytest.raises(ValueError):
        codec.encode(items)
