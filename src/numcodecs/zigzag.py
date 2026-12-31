import numpy as np

from .abc import Codec
from .compat import ensure_ndarray, ensure_scalar_dtype, ndarray_copy


class ZigZag(Codec):
    """Codec to map signed integers to unsigned integers by alternating signs.

    Maps 0, -1, 1, -2, 2, ... to 0, 1, 2, 3, 4, ... so that values with a small
    magnitude remain small regardless of their sign. The encoded values have the
    same size and byte order as the input. This codec can be applied after
    `Delta` to make small positive and negative differences easier to compress.

    Parameters
    ----------
    dtype : dtype
        Signed integer data type of the input data.

    Examples
    --------
    >>> import numcodecs
    >>> import numpy as np
    >>> x = np.array([0, -1, 1, -2, 2], dtype='i4')
    >>> codec = numcodecs.ZigZag(dtype='i4')
    >>> y = codec.encode(x)
    >>> y
    array([0, 1, 2, 3, 4], dtype=uint32)
    >>> codec.decode(y)
    array([ 0, -1,  1, -2,  2], dtype=int32)

    """

    codec_id = 'zigzag'

    def __init__(self, dtype):
        """Initialize the codec for a signed integer data type."""
        self.dtype = ensure_scalar_dtype(dtype)
        if self.dtype.kind != 'i' or self.dtype.itemsize not in (1, 2, 4, 8):
            raise ValueError('ZigZag only supports 8, 16, 32 and 64 bit signed integers')
        self.native_dtype = self.dtype.newbyteorder('=')
        self.uint_dtype = np.dtype(f'u{self.dtype.itemsize}')
        self.encoded_dtype = self.uint_dtype.newbyteorder(self.dtype.byteorder)
        self.bits = self.dtype.itemsize * 8

    def encode(self, buf):
        """Encode signed integers.

        Parameters
        ----------
        buf : buffer-like
            Signed integer data.

        Returns
        -------
        encoded : numpy.ndarray
            Flattened array of ZigZag encoded unsigned integers.
        """
        arr = ensure_ndarray(buf).view(self.dtype).reshape(-1, order='A')
        values = arr.astype(self.native_dtype, copy=False).view(self.uint_dtype)
        sign = np.zeros_like(values) - (values >> (self.bits - 1))
        encoded = (values << 1) ^ sign
        return encoded.astype(self.encoded_dtype, copy=False)

    def decode(self, buf, out=None):
        """Decode ZigZag encoded data.

        Parameters
        ----------
        buf : buffer-like
            Encoded unsigned integer data.
        out : buffer-like, optional
            Buffer to write the decoded data into.

        Returns
        -------
        decoded : buffer-like
            Decoded signed integer data, or `out` if provided.
        """
        enc = ensure_ndarray(buf).view(self.encoded_dtype).reshape(-1, order='A')
        values = enc.astype(self.uint_dtype, copy=False)
        decoded = (values >> 1) ^ (np.zeros_like(values) - (values & 1))
        decoded = decoded.view(self.native_dtype).astype(self.dtype, copy=False)
        if isinstance(out, bytearray):
            data = memoryview(decoded).cast('B')
            if len(out) != len(data):
                raise ValueError('output buffer size does not match decoded data')
            out[:] = data
            return out
        return ndarray_copy(decoded, out)

    def get_config(self):
        """Return the configuration of this codec."""
        return {'id': self.codec_id, 'dtype': self.dtype.str}

    def __repr__(self):
        return f'ZigZag(dtype={self.dtype.str!r})'
