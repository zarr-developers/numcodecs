import warnings
from typing import Literal

import numpy as np

from numcodecs.abc import Codec
from numcodecs.compat import ensure_contiguous_ndarray

from . import _buffers, _numcodecs

DEFAULT_MAX_PAGE_N = 262144


class PCodec(Codec):
    """
    PCodec (or pco, pronounced "pico") losslessly compresses and decompresses
    numerical sequences with high compression ratio and fast speed.

    See `PCodec Repo <https://github.com/mwlon/pcodec>`_ for more information.

    PCodec supports only the following numerical dtypes: uint16, uint32, uint64,
    int16, int32, int64, float16, float32, and float64.

    Parameters
    ----------
    level : int
        A compression level from 0-12, where 12 take the longest and compresses
        the most.
    mode_spec : {"auto", "classic"}
        Configures whether Pcodec should try to infer the best "mode" or
        structure of the data (e.g. approximate multiples of 0.1) to improve
        compression ratio, or skip this step and just use the numbers as-is
        (Classic mode). Note that the "try*" specs are not currently supported.
    delta_spec : {"auto", "no_op", "none", "try_consecutive", "try_lookback"}
        Configures the delta encoding strategy. By default, uses "auto" which
        will try to infer the best encoding order. "none" is deprecated in favor
        of "no_op".
    paging_spec : {"equal_pages_up_to"}
        Configures the paging strategy. Only "equal_pages_up_to" is currently
        supported.
    delta_encoding_order : int or None
        Explicit delta encoding level from 0-7. Only valid if delta_spec is
        "try_consecutive" or "auto" (to support backwards compatibility with
        older versions of this codec).
    equal_pages_up_to : int
        Divide the chunk into equal pages of up to this many numbers.
    """

    codec_id = "pcodec"

    def __init__(
        self,
        level: int = 8,
        *,
        mode_spec: Literal["auto", "classic"] = "auto",
        delta_spec: Literal["auto", "no_op", "none", "try_consecutive", "try_lookback"] = "auto",
        paging_spec: Literal["equal_pages_up_to"] = "equal_pages_up_to",
        delta_encoding_order: int | None = None,
        equal_pages_up_to: int = DEFAULT_MAX_PAGE_N,
    ):
        # note that we use `level` instead of `compression_level` to
        # match other codecs
        self.level = level
        self.mode_spec = mode_spec
        self.delta_spec = delta_spec
        self.paging_spec = paging_spec
        self.delta_encoding_order = delta_encoding_order
        self.equal_pages_up_to = equal_pages_up_to

    def encode(self, buf):
        arr = ensure_contiguous_ndarray(buf)
        if not arr.dtype.isnative or arr.dtype.kind not in 'iuf':
            raise ValueError(f"unsupported PCodec dtype {arr.dtype}")
        if self.paging_spec != "equal_pages_up_to":
            raise ValueError(f"paging_spec {self.paging_spec} is not supported")
        delta = self.delta_spec
        if delta == "none" and self.delta_encoding_order is None:
            warnings.warn(
                "delta_spec='none' is deprecated and will be removed in a future version. Use 'no_op' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            delta = "no_op"
        return _numcodecs.pco_encode(
            arr.tobytes(),
            arr.dtype.str[1:],
            self.level,
            self.mode_spec,
            delta,
            self.delta_encoding_order,
            self.equal_pages_up_to,
        )

    def decode(self, buf, out=None):
        target = None if out is None else ensure_contiguous_ndarray(out)
        dtype, data = _numcodecs.pco_decode(
            _buffers.as_bytes(buf), None if target is None else target.nbytes
        )
        if target is None:
            return np.frombuffer(bytearray(data), dtype=dtype)
        if isinstance(out, np.ndarray) and target.dtype != np.dtype(dtype):
            raise ValueError(f"expected output dtype {dtype}, got {target.dtype}")
        return _buffers.copy_result(data, out, exact=True)
