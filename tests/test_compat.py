import array
import mmap

import numpy as np
import pytest

from numcodecs.compat import ensure_bytes, ensure_contiguous_ndarray, ensure_text, ndarray_copy
from numcodecs.compat_ext import ensure_contiguous_memoryview
from numcodecs.registry import get_codec


def test_ensure_text():
    bufs = [
        b'adsdasdas',
        'adsdasdas',
        np.asarray(memoryview(b'adsdasdas')),
        array.array('B', b'qwertyuiqwertyui'),
    ]
    for buf in bufs:
        b = ensure_text(buf)
        assert isinstance(b, str)


def test_ensure_bytes():
    bufs = [
        b'adsdasdas',
        bytes(20),
        np.arange(100),
        array.array('l', b'qwertyuiqwertyui'),
    ]
    for buf in bufs:
        b = ensure_bytes(buf)
        assert isinstance(b, bytes)


def test_ensure_contiguous_memoryview():
    buf = bytearray(b"abcd")
    view = ensure_contiguous_memoryview(buf)
    assert view.obj is buf
    assert ensure_contiguous_memoryview(view) is view
    with pytest.raises(BufferError, match="contiguous"):
        ensure_contiguous_memoryview(view[::2])


def test_ensure_contiguous_ndarray_shares_memory():
    typed_bufs = [
        ('u', 1, b'adsdasdas'),
        ('u', 1, bytes(20)),
        ('i', 8, np.arange(100, dtype=np.int64)),
        ('f', 8, np.linspace(0, 1, 100, dtype=np.float64)),
        ('i', 4, array.array('i', b'qwertyuiqwertyui')),
        ('u', 4, array.array('I', b'qwertyuiqwertyui')),
        ('f', 4, array.array('f', b'qwertyuiqwertyui')),
        ('f', 8, array.array('d', b'qwertyuiqwertyui')),
        ('i', 1, array.array('b', b'qwertyuiqwertyui')),
        ('u', 1, array.array('B', b'qwertyuiqwertyui')),
        ('u', 1, mmap.mmap(-1, 10)),
    ]
    for expected_kind, expected_itemsize, buf in typed_bufs:
        a = ensure_contiguous_ndarray(buf)
        assert isinstance(a, np.ndarray)
        assert expected_kind == a.dtype.kind
        if isinstance(buf, array.array):
            assert buf.itemsize == a.dtype.itemsize
        else:
            assert expected_itemsize == a.dtype.itemsize
        assert np.shares_memory(a, memoryview(buf))


def test_ensure_bytes_invalid_inputs():
    # object array not allowed
    a = np.array(['Xin chào thế giới'], dtype=object)
    for e in (a, memoryview(a)):
        with pytest.raises(TypeError):
            ensure_bytes(e)


@pytest.mark.filterwarnings(
    "ignore:The 'u' type code is deprecated and will be removed in Python 3.16"
)
def test_ensure_contiguous_ndarray_invalid_inputs():
    # object array not allowed
    a = np.array(['Xin chào thế giới'], dtype=object)
    for e in (a, memoryview(a)):
        with pytest.raises(TypeError):
            ensure_contiguous_ndarray(e)

    # non-contiguous arrays not allowed
    with pytest.raises(ValueError):
        ensure_contiguous_ndarray(np.arange(100)[::2])

    # unicode array.array not allowed
    a = array.array('u', 'qwertyuiqwertyui')
    with pytest.raises(TypeError):
        ensure_contiguous_ndarray(a)


def test_ensure_contiguous_ndarray_writeable():
    # check that the writeability of the underlying buffer is preserved
    for writeable in (False, True):
        a = np.arange(100)
        a.setflags(write=writeable)
        m = ensure_contiguous_ndarray(a)
        assert m.flags.writeable == writeable
        m = ensure_contiguous_ndarray(memoryview(a))
        assert m.flags.writeable == writeable


def test_ensure_contiguous_ndarray_max_buffer_size():
    for max_buffer_size in (4, 64, 1024):
        ensure_contiguous_ndarray(np.zeros(max_buffer_size - 1, dtype=np.int8), max_buffer_size)
        ensure_contiguous_ndarray(np.zeros(max_buffer_size, dtype=np.int8), max_buffer_size)
        buffers = [
            bytes(b"x" * (max_buffer_size + 1)),
            np.zeros(max_buffer_size + 1, dtype=np.int8),
            np.zeros(max_buffer_size + 2, dtype=np.int8),
            np.zeros(max_buffer_size, dtype=np.int16),
            np.zeros(max_buffer_size, dtype=np.int32),
        ]
        for buf in buffers:
            with pytest.raises(ValueError):
                ensure_contiguous_ndarray(buf, max_buffer_size=max_buffer_size)


def far_offset_dtype():
    """The field is ~1 MB away from the item. numpy >= 2.6 refuses this data type."""
    inner = {"names": ["b"], "formats": ["S8"], "offsets": [1_000_000], "itemsize": 2147483000}
    return {"names": ["a"], "formats": [inner], "offsets": [1000], "itemsize": 8}


# every codec parameter that is a data type
dtype_params = pytest.mark.parametrize(
    ("config", "param"),
    [
        ({"id": "astype", "decode_dtype": "u1"}, "encode_dtype"),
        ({"id": "astype", "encode_dtype": "u1"}, "decode_dtype"),
        ({"id": "categorize", "labels": ["a"], "astype": "u1"}, "dtype"),
        ({"id": "categorize", "labels": ["a"], "dtype": "U1"}, "astype"),
        ({"id": "delta", "astype": "u1"}, "dtype"),
        ({"id": "delta", "dtype": "u1"}, "astype"),
        ({"id": "fixedscaleoffset", "offset": 0, "scale": 1, "astype": "u1"}, "dtype"),
        ({"id": "fixedscaleoffset", "offset": 0, "scale": 1, "dtype": "u1"}, "astype"),
        ({"id": "quantize", "digits": 1, "astype": "f8"}, "dtype"),
        ({"id": "quantize", "digits": 1, "dtype": "f8"}, "astype"),
        ({"id": "vlen-array"}, "dtype"),
    ],
)


@dtype_params
@pytest.mark.parametrize(
    "dtype",
    [
        {"names": ["a"], "formats": ["u1"], "offsets": [0], "itemsize": 1024},
        {"names": [], "formats": [], "offsets": [], "itemsize": 1024},
        far_offset_dtype(),
        [("a", "u1"), ("b", "f8")],
        "u1,f8",
        "(4,)f8",
    ],
    ids=["padding", "no-fields", "far-offset", "fields", "fields-str", "subarray-str"],
)
def test_codec_config_unsafe_dtype(config, param, dtype):
    # GHSA-gxfm-xm57-rggc, numpy >= 2.6 itself refuses `far-offset` for its "smaller itemsize"
    with pytest.raises(ValueError, match=r"structured and subarray|smaller itemsize"):
        get_codec({**config, param: dtype})


def test_categorize_view_structured_unicode_dtype():
    # Tuple view-structured dtypes keep kind == 'U' while carrying structured fields.
    pad = {"names": ["a"], "formats": ["u1"], "offsets": [0], "itemsize": 1024}
    config = {"id": "categorize", "labels": ["a"], "astype": "u1"}
    with pytest.raises(ValueError, match="structured and subarray"):
        get_codec({**config, "dtype": ("U256", pad)})
    # NumPy 2.6 rejects the far-offset field while parsing the tuple itself.
    with pytest.raises(
        ValueError,
        match=r"structured and subarray|smaller itemsize|invalid shape in fixed-type tuple",
    ):
        get_codec({**config, "dtype": ("U2", far_offset_dtype())})


@dtype_params
@pytest.mark.parametrize("dtype", ["longdouble", "clongdouble"])
def test_codec_config_extended_precision(config, param, dtype):
    # GHSA-gxfm-xm57-rggc
    config = {**config, param: dtype}
    if np.finfo(np.longdouble).nmant == 63:
        # x86, 80-bit values are padded to 96 or 128 bits
        with pytest.raises(ValueError, match="padding"):
            get_codec(config)
    elif config["id"] == "categorize" and param == "dtype":
        with pytest.raises(TypeError, match="only unicode"):
            get_codec(config)
    elif config["id"] == "quantize" and dtype == "clongdouble":
        with pytest.raises(ValueError, match="only floating point"):
            get_codec(config)
    else:
        assert getattr(get_codec(config), param) == np.dtype(dtype)


@pytest.mark.parametrize(
    "dtype", ["f8", ">f8", np.dtype("<i4"), float, "?", "c16", "M8[ns]", "m8[s]", "S3", "U3", "V8"]
)
def test_codec_config_scalar_dtype(dtype):
    assert (
        get_codec({"id": "astype", "encode_dtype": dtype, "decode_dtype": "u1"}).encode_dtype
        == dtype
    )
    for config in ({"id": "delta"}, {"id": "vlen-array"}):
        assert get_codec({**config, "dtype": dtype}).dtype == dtype


@dtype_params
def test_codec_config_string_dtype(config, param):
    # GHSA-gxfm-xm57-rggc
    config = {**config, param: "T"}
    if param == "decode_dtype":
        assert get_codec(config).decode_dtype == np.dtypes.StringDType()
    else:
        with pytest.raises(ValueError, match="not supported"):
            get_codec(config)


@pytest.mark.parametrize("text", ["S1", "U1", "S30", ">U2"])
@pytest.mark.parametrize("time", ["m8", "m8[s]", ">m8[ns]"])
@pytest.mark.parametrize(
    ("config", "params"),
    [
        ({"id": "astype"}, ("encode_dtype", "decode_dtype")),
        ({"id": "delta"}, ("astype", "dtype")),
        ({"id": "fixedscaleoffset", "offset": 0, "scale": 1}, ("astype", "dtype")),
    ],
)
def test_codec_config_timedelta_text(config, params, time, text):
    # GHSA-gxfm-xm57-rggc, one direction is unsafe to decode and the other to encode
    for dtypes in ((time, text), (text, time)):
        with pytest.raises(ValueError, match="conversion between"):
            get_codec({**config, **dict(zip(params, dtypes, strict=True))})


@pytest.mark.parametrize("text", ["S1", "U2", "S30"])
@pytest.mark.parametrize("time", ["M8[s]", ">M8[ns]"])
def test_delta_datetime_text(time, text):
    # GHSA-gxfm-xm57-rggc, the differences that `encode` converts to text are timedeltas
    with pytest.raises(ValueError, match="conversion between"):
        get_codec({"id": "delta", "dtype": time, "astype": text})
    # datetime with a numeric or datetime `astype` is not affected
    for astype in (time, "i8"):
        assert get_codec({"id": "delta", "dtype": time, "astype": astype}).dtype == np.dtype(time)


def test_astype_datetime_text():
    # only timedelta is unsafe to convert to text
    codec = get_codec({"id": "astype", "encode_dtype": "S10", "decode_dtype": "M8[D]"})
    arr = np.array(["2026-12-22", "NaT"], dtype="M8[D]")
    enc = codec.encode(arr)
    assert enc.tolist() == [b"2026-12-22", b"NaT"]
    np.testing.assert_array_equal(codec.decode(enc), arr)


def test_astype_variable_width_strings():
    # strings too long to be stored in the array itself
    text = [f"{i}-{'a' * 60}" for i in range(50)]
    codec = get_codec({"id": "astype", "encode_dtype": "U80", "decode_dtype": "T"})
    arr = np.array(text, dtype="T")
    enc = codec.encode(arr)
    assert enc.dtype == np.dtype("U80")
    assert enc.tolist() == text
    assert codec.decode(enc).tolist() == text

    out = np.empty(len(text), dtype="T")
    assert codec.decode(enc, out=out) is out
    assert out.tolist() == text
    assert ndarray_copy(arr, np.empty_like(arr)).tolist() == text


@pytest.mark.parametrize("na_object", [None, np.nan])
def test_astype_variable_width_strings_other_instance(na_object):
    # a data type that differs from the codec's must be converted, never viewed
    text = [f"{i}-{'a' * 60}" for i in range(50)]
    other = np.dtypes.StringDType(na_object=na_object)
    codec = get_codec({"id": "astype", "encode_dtype": "U80", "decode_dtype": "T"})
    enc = codec.encode(np.array(text, dtype=other))
    assert enc.dtype == np.dtype("U80")
    assert enc.tolist() == text

    out = np.empty(len(text), dtype=other)
    assert codec.decode(enc, out=out) is out
    assert out.tolist() == text


def test_astype_variable_width_strings_config():
    codec = get_codec({"id": "astype", "encode_dtype": "U80", "decode_dtype": "T"})
    config = codec.get_config()
    assert config == {"id": "astype", "encode_dtype": "<U80", "decode_dtype": "T"}
    assert get_codec(config).decode_dtype == np.dtypes.StringDType()
    assert repr(codec) == "AsType(encode_dtype='<U80', decode_dtype='T')"


def test_astype_bytes_to_dates_fallback(monkeypatch):
    # Exercise the conversion through Unicode even on newer NumPy versions.
    monkeypatch.setattr("numcodecs.compat._BYTES_TO_DATETIME_UNSAFE", True)
    codec = get_codec({"id": "astype", "encode_dtype": "S10", "decode_dtype": "M8[D]"})
    assert codec.decode(np.array([b"2026-12-22"]))[0] == np.datetime64("2026-12-22")
    with pytest.raises(ValueError):
        codec.decode(np.array([b"not a date"], dtype="S10"))


@pytest.mark.parametrize("bad", [b"bad", b"\xff" * 10, b"2026-13-45"])
def test_astype_err_bytes_not_dates(bad):
    # numpy < 2.5.5 crashes the interpreter if it converts these directly, and only for
    # arrays too large for it to convert in one go
    dates = np.array([b"2026-12-22"] * 100_000 + [bad], dtype="S10")
    codec = get_codec({"id": "astype", "encode_dtype": "S10", "decode_dtype": "M8[D]"})
    with pytest.raises(ValueError):
        codec.decode(dates)
    # the other direction, with the data types swapped
    codec = get_codec({"id": "astype", "encode_dtype": "M8[D]", "decode_dtype": "S10"})
    with pytest.raises(ValueError):
        codec.encode(dates)
    assert codec.encode(dates[:-1])[0] == np.datetime64("2026-12-22")
