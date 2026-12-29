import numpy as np

from . import _numcodecs
from .abc import Codec
from .compat import ensure_ndarray, ensure_scalar_dtype, ensure_text, ndarray_copy


class Categorize(Codec):
    """Filter encoding categorical string data as integers.

    Parameters
    ----------
    labels : sequence of strings
        Category labels.
    dtype : dtype
        Data type to use for decoded data.
    astype : dtype, optional
        Data type to use for encoded data.

    Examples
    --------
    >>> import numcodecs
    >>> import numpy as np
    >>> x = np.array(['male', 'female', 'female', 'male', 'unexpected'], dtype=object)
    >>> x
    array(['male', 'female', 'female', 'male', 'unexpected'],
          dtype=object)
    >>> codec = numcodecs.Categorize(labels=['female', 'male'], dtype=object)
    >>> y = codec.encode(x)
    >>> y
    array([2, 1, 1, 2, 0], dtype=uint8)
    >>> z = codec.decode(y)
    >>> z
    array(['male', 'female', 'female', 'male', ''],
          dtype=object)

    """

    codec_id = 'categorize'

    def __init__(self, labels, dtype, astype='u1'):
        self.dtype = ensure_scalar_dtype(dtype)
        if self.dtype.kind not in 'UO':
            raise TypeError("only unicode ('U') and object ('O') dtypes are supported")
        self.labels = [ensure_text(label) for label in labels]
        self.astype = ensure_scalar_dtype(astype)
        if self.astype == np.dtype(object):
            raise TypeError('encoding as object array not supported')

    def encode(self, buf):
        if self.dtype == np.dtype(object):
            arr = np.asarray(buf, dtype=object)
        else:
            arr = ensure_ndarray(buf).view(self.dtype)
        return _numcodecs.categorize(arr.reshape(-1, order='A'), self.labels, self.astype, False)

    def decode(self, buf, out=None):
        enc = ensure_ndarray(buf).view(self.astype).reshape(-1, order='A')
        return ndarray_copy(_numcodecs.categorize(enc, self.labels, self.dtype, True), out)

    def get_config(self):
        return {
            'id': self.codec_id,
            'labels': self.labels,
            'dtype': self.dtype.str,
            'astype': self.astype.str,
        }

    def __repr__(self):
        # make sure labels part is not too long
        labels = repr(self.labels[:3])
        if len(self.labels) > 3:
            labels = labels[:-1] + ', ...]'
        return f'{type(self).__name__}(dtype={self.dtype.str!r}, astype={self.astype.str!r}, labels={labels})'
