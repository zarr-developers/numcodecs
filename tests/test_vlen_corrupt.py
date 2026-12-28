import struct
import tracemalloc

import numpy as np
import pytest

from numcodecs.vlen import VLenArray, VLenBytes, VLenUTF8

codecs = [VLenUTF8(), VLenBytes(), VLenArray('<i4')]

TRUNCATED = 'corrupt buffer, data seem truncated'


@pytest.mark.parametrize('codec', codecs, ids=repr)
@pytest.mark.parametrize('payload', [b'', bytes(8)], ids=len)
@pytest.mark.parametrize('with_out', [False, True])
def test_decode_oversized_item_count(codec, payload, with_out):
    # GHSA-229j-r499-mxcw: the declared item count must be checked against the
    # buffer length before the output array is allocated
    n_items = 2_000_000
    buf = struct.pack('<I', n_items) + payload
    out = np.empty(n_items, dtype=object) if with_out else None
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match=TRUNCATED):
            codec.decode(buf, out=out)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1_000_000


@pytest.mark.parametrize('codec', codecs, ids=repr)
@pytest.mark.parametrize('n_items', [3, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF])
def test_decode_oversized_item_count_small_out(codec, n_items):
    # counts of 2**31 and above are negative as Py_ssize_t on 32-bit platforms
    out = np.array(['a', 'b'], dtype=object)
    with pytest.raises(ValueError, match=TRUNCATED):
        codec.decode(struct.pack('<I', n_items) + bytes(8), out=out)
    assert out.tolist() == ['a', 'b']


@pytest.mark.parametrize('codec', codecs, ids=repr)
@pytest.mark.parametrize('length', [1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF])
def test_decode_oversized_item_length(codec, length):
    # on 32-bit platforms these lengths are negative or wrap the data pointer
    with pytest.raises(ValueError, match=TRUNCATED):
        codec.decode(struct.pack('<II', 1, length))


@pytest.mark.parametrize('codec', codecs, ids=repr)
@pytest.mark.parametrize('n_items', [0, 1, 5])
def test_decode_item_count_boundary(codec, n_items):
    # n empty items is the smallest valid encoding of n items
    payload = bytes(4 * n_items)
    buf = struct.pack('<I', n_items) + payload
    assert bytes(codec.encode(np.full(n_items, None, dtype=object))) == buf

    for out in None, np.empty(n_items, dtype=object):
        dec = codec.decode(buf, out=out)
        assert dec.shape == (n_items,)
        assert all(len(item) == 0 for item in dec)

    # valid data and an undersized output is still reported as such
    if n_items:
        with pytest.raises(ValueError, match='out is too small'):
            codec.decode(buf, out=np.empty(n_items - 1, dtype=object))

    with pytest.raises(ValueError, match=TRUNCATED):
        codec.decode(struct.pack('<I', n_items + 1) + payload)


@pytest.mark.parametrize('codec', codecs, ids=repr)
@pytest.mark.parametrize('n_left', [0, 1, 2, 3])
def test_decode_truncated_item_header(codec, n_left):
    # the first item leaves too few bytes for the header of the second
    buf = struct.pack('<II', 2, 4) + bytes(4) + bytes(n_left)
    with pytest.raises(ValueError, match=TRUNCATED):
        codec.decode(buf)
    # a complete header is enough for an empty second item
    dec = codec.decode(buf + bytes(4 - n_left))
    assert dec.shape == (2,)
    assert len(dec[1]) == 0
