import numpy as np

from .abc import Codec
from .compat import ensure_ndarray, ndarray_copy


class PackBits(Codec):
    """Codec to pack elements of a boolean array into bits in a uint8 array.

    Examples
    --------
    >>> import numcodecs
    >>> import numpy as np
    >>> codec = numcodecs.PackBits()
    >>> x = np.array([True, False, False, True], dtype=bool)
    >>> y = codec.encode(x)
    >>> y
    array([  4, 144], dtype=uint8)
    >>> z = codec.decode(y)
    >>> z
    array([ True, False, False,  True])

    Notes
    -----
    The first element of the encoded array stores the number of bits that
    were padded to complete the final byte.

    """

    codec_id = 'packbits'

    def encode(self, buf):
        arr = ensure_ndarray(buf).view(bool).reshape(-1, order='A')
        # Use NumPy's SIMD dispatch directly on the input view.
        packed = np.packbits(arr)
        result = np.empty(packed.size + 1, dtype='u1')
        result[0] = (-arr.size) % 8
        result[1:] = packed
        return result

    def decode(self, buf, out=None):
        arr = ensure_ndarray(buf).view('u1').reshape(-1, order='A')
        pad = int(arr[0]) if arr.size else 0
        if not arr.size or pad > 7 or (arr.size == 1 and pad):
            raise ValueError("invalid PackBits padding")
        result = np.unpackbits(arr[1:], count=(arr.size - 1) * 8 - pad).view(bool)
        return ndarray_copy(result, out)
