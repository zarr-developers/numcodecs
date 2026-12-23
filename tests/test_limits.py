import struct
import tracemalloc

import numpy as np
import pytest

from numcodecs import LZ4, Blosc, Zstd, limits
from numcodecs.errors import DecompressedSizeLimitError
from numcodecs.limits import _ENV_VAR, _read_limit_from_env

BLOCK_SIZE = 128 * 1024


def zstd_frame_without_content_size(n_blocks: int, *, empty_last_block: bool = False) -> bytes:
    """A Zstandard frame of `n_blocks` run-length blocks that decode to 128 KiB each."""
    block = struct.pack("<I", (BLOCK_SIZE << 3) | 2)[:3] + b"\x00"
    last_block = struct.pack("<I", (BLOCK_SIZE << 3) | 3)[:3] + b"\x00"
    if empty_last_block:
        blocks = block * n_blocks + b"\x01\x00\x00"
    else:
        blocks = block * (n_blocks - 1) + last_block
    return b"\x28\xb5\x2f\xfd\x00\x58" + blocks


SIZE = 16 * BLOCK_SIZE

encoded = [
    pytest.param(LZ4(), LZ4().encode(bytes(SIZE)), id="lz4"),
    pytest.param(Blosc(), Blosc().encode(bytes(SIZE)), id="blosc"),
    pytest.param(Zstd(), Zstd().encode(bytes(SIZE)), id="zstd"),
    pytest.param(Zstd(), Zstd().encode(bytes(SIZE // 2)) * 2, id="zstd-frames"),
    pytest.param(Zstd(), zstd_frame_without_content_size(16), id="zstd-streaming"),
    pytest.param(
        Zstd(),
        zstd_frame_without_content_size(16, empty_last_block=True),
        id="zstd-streaming-empty-last-block",
    ),
    pytest.param(Zstd(), zstd_frame_without_content_size(8) * 2, id="zstd-streaming-frames"),
]


@pytest.mark.parametrize(("codec", "enc"), encoded)
def test_max_decompress_bytes(monkeypatch, codec, enc):
    for limit in (None, SIZE, SIZE + 1, 2**100):
        monkeypatch.setattr(limits, "MAX_DECOMPRESS_BYTES", limit)
        assert codec.decode(enc) == bytes(SIZE)

    for limit in (SIZE - 1, SIZE - BLOCK_SIZE, 1):
        monkeypatch.setattr(limits, "MAX_DECOMPRESS_BYTES", limit)
        with pytest.raises(
            DecompressedSizeLimitError, match=f"{limit}-byte limit .*MAX_DECOMPRESS_BYTES"
        ):
            codec.decode(enc)
        # handlers written for the RuntimeError that Zstd and LZ4 raise still catch it
        with pytest.raises(RuntimeError):
            codec.decode(enc)


@pytest.mark.parametrize("dtype", ["int32", "uint32", "int64"])
@pytest.mark.parametrize(("codec", "enc"), encoded)
def test_max_decompress_bytes_numpy_integer(monkeypatch, codec, enc, dtype):
    # adding one to the largest value of a NumPy integer type overflows
    monkeypatch.setattr(limits, "MAX_DECOMPRESS_BYTES", np.dtype(dtype).type(np.iinfo(dtype).max))
    assert codec.decode(enc) == bytes(SIZE)


@pytest.mark.parametrize(("codec", "enc"), encoded)
def test_max_decompress_bytes_ignored_with_out(monkeypatch, codec, enc):
    # the caller allocated the memory, and decoding cannot write past the end of it
    monkeypatch.setattr(limits, "MAX_DECOMPRESS_BYTES", 1)
    out = np.ones(SIZE, dtype="u1")
    codec.decode(enc, out=out)
    assert not out.any()


# tracemalloc does not see the buffer that data without a content size is decoded into. The
# size in the error message shows that decoding stopped one byte over the limit instead.
@pytest.mark.parametrize(
    ("codec", "enc", "size"),
    [
        pytest.param(LZ4(), LZ4().encode(bytes(2**26)), 2**26, id="lz4"),
        pytest.param(Blosc(), Blosc().encode(bytes(2**26)), 2**26, id="blosc"),
        pytest.param(Zstd(), Zstd().encode(bytes(2**26)), 2**26, id="zstd"),
        pytest.param(Zstd(), zstd_frame_without_content_size(512), 2**20 + 1, id="zstd-streaming"),
    ],
)
def test_max_decompress_bytes_checked_before_allocation(monkeypatch, codec, enc, size):
    monkeypatch.setattr(limits, "MAX_DECOMPRESS_BYTES", 1024 * 1024)
    tracemalloc.start()
    try:
        with pytest.raises(RuntimeError, match=f"at least {size} bytes .*MAX_DECOMPRESS_BYTES"):
            codec.decode(enc)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1024 * 1024


@pytest.mark.parametrize(("env_value", "expected"), [(None, None), ("1", 1), (" 1048576 ", 2**20)])
def test_max_decompress_bytes_from_env(monkeypatch, env_value, expected):
    # The environment variable is read once, when numcodecs.limits is imported, so
    # test the parsing helper rather than the module-level value.
    if env_value is None:
        monkeypatch.delenv(_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(_ENV_VAR, env_value)
    assert _read_limit_from_env() == expected


@pytest.mark.parametrize("env_value", ["", "0", "-1", "1.5", "1e9", "64MB", "none"])
def test_err_max_decompress_bytes_from_env(monkeypatch, env_value):
    monkeypatch.setenv(_ENV_VAR, env_value)
    with pytest.raises(ValueError, match=_ENV_VAR):
        _read_limit_from_env()


@pytest.mark.parametrize(("codec", "enc"), encoded)
@pytest.mark.parametrize("limit", [0, -1, -100])
def test_err_max_decompress_bytes_invalid_runtime(monkeypatch, codec, enc, limit):
    monkeypatch.setattr(limits, "MAX_DECOMPRESS_BYTES", limit)
    with pytest.raises(ValueError, match="MAX_DECOMPRESS_BYTES must be a positive integer"):
        codec.decode(enc)


def test_max_decompress_bytes_blosc_header_only(monkeypatch):
    # 28 bytes that pass the header checks and declare almost 2 GiB: three blocks that
    # are not split, and room for their three offsets
    blocksize = (2**31 - 1 - 255 * 4) // 3  # c-blosc's BLOSC_MAX_BLOCKSIZE
    nbytes = 3 * blocksize
    header = struct.pack("<BBBBiii", 2, 1, 0x11, 4, nbytes, blocksize, 28)
    monkeypatch.setattr(limits, "MAX_DECOMPRESS_BYTES", 2**20)
    tracemalloc.start()
    try:
        with pytest.raises(DecompressedSizeLimitError, match=f"at least {nbytes} bytes"):
            Blosc().decode(header + bytes(12))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2**20


def test_limits_exported_from_top_level():
    import numcodecs

    assert numcodecs.limits is limits
