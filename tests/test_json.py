import itertools
import json

import numpy as np
import pytest

from numcodecs.json import JSON
from tests.common import (
    check_backwards_compatibility,
    check_config,
    check_encode_decode_array,
    check_err_decode_corrupt_items,
    check_repr,
    corrupt_items,
    greetings,
)

codecs = [
    JSON(),
    JSON(indent=True),
]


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
    np.array([[0, 1], [2, 3]], dtype=object),
]


def test_encode_decode():
    for arr, codec in itertools.product(arrays, codecs):
        check_encode_decode_array(arr, codec)


def test_config():
    for codec in codecs:
        check_config(codec)


def test_repr():
    r = (
        "JSON(encoding='utf-8', allow_nan=True, check_circular=True, ensure_ascii=True,\n"
        "     indent=None, separators=(',', ':'), skipkeys=False, sort_keys=True,\n"
        "     strict=True)"
    )
    check_repr(r)


def test_backwards_compatibility():
    check_backwards_compatibility(JSON.codec_id, arrays, codecs)


@pytest.mark.parametrize(
    ('input_data', 'dtype'),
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
        ([0], None),
        ([{'hi': 0}], "object"),
        (["hi"], "object"),
        (0, None),
    ],
)
def test_non_numpy_inputs(input_data, dtype):
    # numpy will infer a range of different shapes and dtypes for these inputs.
    # Make sure that round-tripping through encode preserves this.
    data = np.array(input_data, dtype=dtype)
    for codec in codecs:
        output_data = codec.decode(codec.encode(data))
        assert input_data == output_data.tolist()


nested_lists = np.empty(2, dtype=object)
nested_lists[:] = [[1, 2], [3, 4]]


@pytest.mark.parametrize(
    'arr',
    [
        np.array(5),
        np.array(None, dtype=object),
        np.empty(0, dtype=object),
        np.empty((3, 0), dtype='f8'),
        np.empty((0, 3, 0), dtype='f8'),
        np.empty(0, dtype=np.longdouble),
        nested_lists,
        np.arange(24, dtype='>i2').reshape(2, 3, 4),
        np.array([['a'], ['b']], dtype='U1000'),
    ],
)
def test_encode_decode_edge_cases(arr):
    codec = JSON()
    dec = codec.decode(codec.encode(arr))
    assert dec.shape == arr.shape
    assert dec.dtype == arr.dtype
    assert dec.tolist() == arr.tolist()


@pytest.mark.parametrize('out', [None, np.empty(1, dtype=object)])
@pytest.mark.parametrize('items', corrupt_items)
def test_decode_corrupt_items(items, out):
    check_err_decode_corrupt_items(JSON(), json.dumps(items).encode(), out)


def test_decode_mismatched_out_shape():
    buf = JSON().encode(np.arange(10, dtype='i4'))
    out = np.empty(2, dtype='i4')
    with pytest.raises(ValueError, match='shape does not match out'):
        JSON().decode(buf, out=out)
