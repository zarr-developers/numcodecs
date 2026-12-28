import numpy as np

from . import _buffers, _numcodecs
from .abc import Codec
from .compat import astype_checked, check_dtype_conversion, ensure_scalar_dtype


def check_out_param(out, n_items):
    if not isinstance(out, np.ndarray):
        raise TypeError('out must be 1-dimensional array')
    if out.dtype != object:
        raise ValueError('out must be object array')
    if not (out.flags.c_contiguous or out.flags.f_contiguous):
        raise ValueError('out must be contiguous')
    out = out.reshape(-1, order='A')
    if out.shape[0] < n_items:
        raise ValueError('out is too small')
    return out


def _destination(out, count):
    if out is None:
        return np.empty(count, dtype=object)
    return check_out_param(out, count)


class _VLen(Codec):
    _utf8 = False
    _as_bytes = None
    dtype = None

    def encode(self, buf):
        values = np.asarray(buf, dtype=object).reshape(-1, order='A')
        return _numcodecs.vlen_encode(values, self._utf8, self._as_bytes)

    def decode(self, buf, out=None):
        return _numcodecs.vlen_decode(_buffers.as_bytes(buf), self._utf8, self.dtype, out)


class VLenUTF8(_VLen):
    """Encode variable-length unicode string objects via UTF-8.

    Examples
    --------
    >>> import numcodecs
    >>> import numpy as np
    >>> x = np.array(['foo', 'bar', 'baz'], dtype='object')
    >>> codec = numcodecs.VLenUTF8()
    >>> codec.decode(codec.encode(x))
    array(['foo', 'bar', 'baz'], dtype=object)

    See Also
    --------
    numcodecs.pickles.Pickle, numcodecs.json.JSON, numcodecs.msgpacks.MsgPack

    Notes
    -----
    The encoded bytes values for each string are packed into a parquet-style byte array.

    """

    codec_id = 'vlen-utf8'

    _utf8 = True


class VLenBytes(_VLen):
    """Encode variable-length byte string objects.

    Examples
    --------
    >>> import numcodecs
    >>> import numpy as np
    >>> x = np.array([b'foo', b'bar', b'baz'], dtype='object')
    >>> codec = numcodecs.VLenBytes()
    >>> codec.decode(codec.encode(x))
    array([b'foo', b'bar', b'baz'], dtype=object)

    See Also
    --------
    numcodecs.pickles.Pickle

    Notes
    -----
    The bytes values for each string are packed into a parquet-style byte array.

    """

    codec_id = 'vlen-bytes'


class VLenArray(_VLen):
    """Encode variable-length 1-dimensional arrays.

    Examples
    --------
    >>> import numcodecs
    >>> import numpy as np
    >>> x1 = np.array([1, 3, 5], dtype=np.int16)
    >>> x2 = np.array([4], dtype=np.int16)
    >>> x3 = np.array([7, 9], dtype=np.int16)
    >>> x = np.array([x1, x2, x3], dtype='object')
    >>> codec = numcodecs.VLenArray('<i2')
    >>> codec.decode(codec.encode(x))
    array([array([1, 3, 5], dtype=int16), array([4], dtype=int16),
           array([7, 9], dtype=int16)], dtype=object)

    See Also
    --------
    numcodecs.pickles.Pickle, numcodecs.json.JSON, numcodecs.msgpacks.MsgPack

    Notes
    -----
    The binary data for each array are packed into a parquet-style byte array.

    """

    codec_id = 'vlen-array'

    def __init__(self, dtype):
        self.dtype = ensure_scalar_dtype(dtype)

    def get_config(self):
        return {'id': self.codec_id, 'dtype': self.dtype.str}

    def __repr__(self):
        return f"{type(self).__name__}(dtype={self.dtype.str!r})"

    def _as_bytes(self, o):
        if o is None:
            return b''
        # the data type of the item is only known here
        if self.dtype.kind in 'SU':
            a = np.asarray(o)
            check_dtype_conversion(a.dtype, self.dtype)
            # A list can hide timedelta arrays behind another data type, such as object,
            # so convert the array instead. Numbers and text can't hide them, and `o` can
            # give different text, e.g. '2' instead of '2.0' for the 2 in [1.5, 2].
            if a.dtype.kind not in 'biufcSU':
                o = a
        elif self.dtype.kind == 'M':
            a = np.asarray(o)
            # numpy may not be able to convert bytes strings to datetimes safely
            if a.dtype.kind == 'S':
                o = astype_checked(a, self.dtype)

        value = np.ascontiguousarray(o, self.dtype)
        if value.ndim != 1:
            raise ValueError("only 1-dimensional arrays are supported")
        return _buffers.as_bytes(value)
