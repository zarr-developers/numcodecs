import unittest

import numpy as np
import pytest

try:
    import msgpack

    from numcodecs.msgpacks import MsgPack
except ImportError as e:  # pragma: no cover
    raise unittest.SkipTest("msgpack not available") from e


from tests.common import (
    check_backwards_compatibility,
    check_config,
    check_encode_decode_array,
    check_err_decode_corrupt_items,
    check_repr,
    corrupt_items,
    greetings,
)

# object array with strings
# object array with mix strings / nans
# object array with mix of string, int, float
# ...
arrays = [
    np.array(['foo', 'bar', 'baz'] * 300, dtype=object),
    np.array([['foo', 'bar', np.nan]] * 300, dtype=object),
    np.array(['foo', 1.0, 2] * 300, dtype=object),
    np.arange(1000, dtype='i4'),
    np.array(['foo', 'bar', 'baz'] * 300),
    np.array(['foo', ['bar', 1.0, 2], {'a': 'b', 'c': 42}] * 300, dtype=object),
    np.array(greetings * 100),
    np.array(greetings * 100, dtype=object),
    np.array([b'foo', b'bar', b'baz'] * 300, dtype=object),
    np.array([g.encode('utf-8') for g in greetings] * 100, dtype=object),
    np.array([[0, 1], [2, 3]], dtype=object),
]


def test_encode_decode():
    for arr in arrays:
        check_encode_decode_array(arr, MsgPack())


def test_config():
    check_config(MsgPack())


def test_repr():
    check_repr("MsgPack(raw=False, use_bin_type=True, use_single_float=False)")
    check_repr("MsgPack(raw=True, use_bin_type=False, use_single_float=True)")


def test_backwards_compatibility():
    codec = MsgPack()
    check_backwards_compatibility(codec.codec_id, arrays, [codec])


@pytest.mark.filterwarnings(
    "ignore:Creating an ndarray from ragged nested sequences .* is deprecated.*"
)
@pytest.mark.parametrize(
    ("input_data", "dtype"),
    [
        ([0, 1], None),
        ([[0, 1], [2, 3]], None),
        ([[0], [1], [2, 3]], object),
        ([[[0, 0]], [[1, 1]], [[2, 3]]], None),
        (["1"], None),
        (["11", "11"], None),
        (["11", "1", "1"], None),
        ([{}], None),
        ([{"key": "value"}, ["list", "of", "strings"]], object),
        ([b"1"], None),
        ([b"11", b"11"], None),
        ([b"11", b"1", b"1"], None),
        ([{b"key": b"value"}, [b"list", b"of", b"strings"]], object),
        (0, None),
        (3.14, None),
        (True, None),
        ("value", None),
        (b"value", None),
        ("value", object),
        (b"value", object),
        (None, object),
        ({"key": "value"}, object),
    ],
)
def test_non_numpy_inputs(input_data, dtype):
    codec = MsgPack()
    # numpy will infer a range of different shapes and dtypes for these inputs.
    # Make sure that round-tripping through encode preserves this.
    actual = codec.decode(codec.encode(input_data))
    expect = np.array(input_data, dtype=dtype)
    assert expect.shape == actual.shape
    assert np.array_equal(expect, actual)


@pytest.mark.parametrize(
    ("value", "dtype"),
    [
        ("value", object),
        (b"value", object),
        (0, object),
        (3.14, object),
        (None, object),
        ({"a": 1}, object),
        ([1, 2, 3], object),
        ([], object),
        (42, "i4"),
        (3.14, "f8"),
        (True, bool),
        ("hello", "U5"),
        (b"hello", "S5"),
    ],
)
def test_encode_decode_0d_arrays(value, dtype):
    codec = MsgPack()
    arr = np.empty((), dtype=dtype)
    arr[()] = value
    original = list(value) if isinstance(value, list) else value

    encoded = codec.encode(arr)
    if isinstance(value, list):
        assert value == original
        assert arr[()] == original

    decoded = codec.decode(encoded)
    assert decoded.shape == ()
    assert decoded.dtype == arr.dtype
    assert decoded[()] == arr[()]

    out = np.empty((), dtype=dtype)
    returned = codec.decode(encoded, out=out)
    assert returned is out
    assert out.shape == ()
    assert out[()] == arr[()]


def test_encode_decode_shape_dtype_preserved():
    codec = MsgPack()
    for arr in arrays:
        actual = codec.decode(codec.encode(arr))
        assert arr.shape == actual.shape
        assert arr.dtype == actual.dtype


def test_bytes():
    # test msgpack behaviour with bytes and str (unicode)
    bytes_arr = np.array([b'foo', b'bar', b'baz'], dtype=object)
    unicode_arr = np.array(['foo', 'bar', 'baz'], dtype=object)

    # raw=False (default)
    codec = MsgPack()
    # works for bytes array, round-trips bytes to bytes
    b = codec.decode(codec.encode(bytes_arr))
    assert np.array_equal(bytes_arr, b)
    assert isinstance(b[0], bytes)
    assert b[0] == b'foo'
    # works for unicode array, round-trips unicode to unicode
    b = codec.decode(codec.encode(unicode_arr))
    assert np.array_equal(unicode_arr, b)
    assert isinstance(b[0], str)
    assert b[0] == 'foo'

    # raw=True
    codec = MsgPack(raw=True)
    # works for bytes array, round-trips bytes to bytes
    b = codec.decode(codec.encode(bytes_arr))
    assert np.array_equal(bytes_arr, b)
    assert isinstance(b[0], bytes)
    assert b[0] == b'foo'
    # broken for unicode array, round-trips unicode to bytes
    b = codec.decode(codec.encode(unicode_arr))
    assert not np.array_equal(unicode_arr, b)
    assert isinstance(b[0], bytes)
    assert b[0] == b'foo'


nested_lists = np.empty(2, dtype=object)
nested_lists[:] = [[1, 2], [3, 4]]


@pytest.mark.parametrize(
    'arr',
    [
        np.empty(0, dtype=object),
        np.empty((3, 0), dtype='f8'),
        np.empty((0, 3, 0), dtype='f8'),
        np.empty(0, dtype=np.longdouble),
        nested_lists,
        np.arange(24, dtype='>i2').reshape(2, 3, 4),
        np.array([['a'], ['b']], dtype='U1000'),
        np.array([[b'abcd', b'ef'], [b'\x00', b'\xff' * 4]], dtype='V4'),
        np.empty((2, 0), dtype='V4'),
    ],
)
def test_encode_decode_edge_cases(arr):
    codec = MsgPack()
    dec = codec.decode(codec.encode(arr))
    assert dec.shape == arr.shape
    assert dec.dtype == arr.dtype
    assert dec.tolist() == arr.tolist()


@pytest.mark.parametrize('out', [None, np.empty(1, dtype=object)])
@pytest.mark.parametrize('items', corrupt_items)
def test_decode_corrupt_items(items, out):
    check_err_decode_corrupt_items(MsgPack(), msgpack.packb(items), out)


def test_decode_mismatched_out_shape():
    buf = MsgPack().encode(np.arange(10, dtype='i4'))
    out = np.empty(2, dtype='i4')
    with pytest.raises(ValueError, match='shape does not match out'):
        MsgPack().decode(buf, out=out)


@pytest.mark.parametrize('item', [b'', b'abc', b'abcde', 'abcd'])
@pytest.mark.parametrize('shape', [[2], [1, 2]])
def test_decode_void_item_size(item, shape):
    items = [b'abcd', item] if len(shape) == 1 else [[b'abcd', item]]
    with pytest.raises(ValueError, match='elements do not match dtype'):
        MsgPack().decode(msgpack.packb([*items, '|V4', shape]))


def test_decode_void_large_item_size():
    # a few bytes must not allocate the 1 GB that they declare
    buf = msgpack.packb([b'a', '|V1000000000', [1]])
    check_err_decode_corrupt_items(MsgPack(), buf, None)
