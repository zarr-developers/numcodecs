"""Shared buffer handling at the PyO3 boundary."""

import sys

from . import limits
from .compat import ensure_contiguous_ndarray


def as_bytes(buf, max_size=None):
    """Borrow immutable bytes or snapshot a contiguous buffer in storage order."""
    if isinstance(buf, bytes) and (max_size is None or len(buf) <= max_size):
        return buf
    return ensure_contiguous_ndarray(buf, max_size).view('u1').tobytes()


def source(buf, max_size=None):
    """Expose storage-order bytes for a native compressor without copying."""
    if isinstance(buf, bytes) and (max_size is None or len(buf) <= max_size):
        return buf
    return ensure_contiguous_ndarray(buf, max_size).view('u1')


def destination(out):
    if out is None:
        return None
    view = memoryview(ensure_contiguous_ndarray(out).view('u1'))
    if view.readonly:
        raise ValueError("destination buffer is read-only")
    return view


def copy_result(data, out, *, exact=False):
    if out is None:
        return data
    view = destination(out)
    if exact and len(view) != len(data):
        raise ValueError(f"out has {len(view)} bytes, but the decoded data has {len(data)}")
    if len(view) < len(data):
        raise ValueError(
            f"destination buffer too small; expected at least {len(data)}, got {len(view)}"
        )
    view[: len(data)] = data
    return out


def decode(decoder, data, out, *args):
    """Pass a writable destination or the process decompression limit."""
    view = destination(out)
    limit = None
    configured = limits.MAX_DECOMPRESS_BYTES
    if view is None and configured is not None:
        limit = int(configured)
        limits._check_decompressed_size('', 0, limit)
        limit = min(limit, sys.maxsize)
    result = decoder(data, view, limit, *args)
    return result if view is None else out
