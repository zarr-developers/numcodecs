from .abc import Codec
from .compat import (
    astype_checked,
    check_dtype_conversion,
    ensure_ndarray,
    ensure_scalar_dtype,
    ndarray_copy,
)


def _dtype_str(dtype):
    """The string that `get_config` stores for `dtype`."""
    # N.B., numpy cannot parse the `str` of a variable-width string data type
    return "T" if dtype.kind == "T" else dtype.str


class AsType(Codec):
    """Filter to convert data between different types.

    Parameters
    ----------
    encode_dtype : dtype
        Data type to use for encoded data.
    decode_dtype : dtype, optional
        Data type to use for decoded data.

    Notes
    -----
    If `encode_dtype` is of lower precision than `decode_dtype`, please be
    aware that data loss can occur by writing data to disk using this filter.
    No checks are made to ensure the casting will work in that direction and
    data corruption will occur.

    Converting strings that are not valid dates to a datetime data type raises
    ``ValueError``.

    Examples
    --------
    >>> import numcodecs
    >>> import numpy as np
    >>> x = np.arange(100, 120, 2, dtype=np.int8)
    >>> x
    array([100, 102, 104, 106, 108, 110, 112, 114, 116, 118], dtype=int8)
    >>> f = numcodecs.AsType(encode_dtype=x.dtype, decode_dtype=np.int16)
    >>> y = f.decode(x)
    >>> y
    array([100, 102, 104, 106, 108, 110, 112, 114, 116, 118], dtype=int16)
    >>> z = f.encode(y)
    >>> z
    array([100, 102, 104, 106, 108, 110, 112, 114, 116, 118], dtype=int8)

    """

    codec_id = 'astype'

    def __init__(self, encode_dtype, decode_dtype):
        self.encode_dtype = ensure_scalar_dtype(encode_dtype)
        # fixed-width strings can be decoded to variable-width strings
        self.decode_dtype = ensure_scalar_dtype(decode_dtype, allow_string=True)
        check_dtype_conversion(self.encode_dtype, self.decode_dtype)

    def encode(self, buf):
        # normalise input
        arr = ensure_ndarray(buf)
        # N.B., a view of a variable-width string array as another instance of its data type
        # is not safe, so those are converted below as they are
        if arr.dtype.kind == 'T' and self.decode_dtype.kind == 'T':
            pass
        elif arr.dtype != self.decode_dtype:
            arr = arr.view(self.decode_dtype)

        # convert and copy
        return astype_checked(arr, self.encode_dtype)

    def decode(self, buf, out=None):
        # normalise input
        enc = ensure_ndarray(buf).view(self.encode_dtype)

        # convert and copy
        dec = astype_checked(enc, self.decode_dtype)

        # handle output
        return ndarray_copy(dec, out)

    def get_config(self):
        return {
            'id': self.codec_id,
            'encode_dtype': _dtype_str(self.encode_dtype),
            'decode_dtype': _dtype_str(self.decode_dtype),
        }

    def __repr__(self):
        return (
            f'{type(self).__name__}(encode_dtype={_dtype_str(self.encode_dtype)!r}, '
            f'decode_dtype={_dtype_str(self.decode_dtype)!r})'
        )
