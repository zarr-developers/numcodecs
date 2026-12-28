import numpy as np

from . import _buffers, _numcodecs
from .abc import Codec
from .compat import ensure_contiguous_ndarray


class Shuffle(Codec):
    """Codec providing shuffle

    Parameters
    ----------
    elementsize : int
        Size in bytes of the array elements.  Default = 4

    """

    codec_id = 'shuffle'

    def __init__(self, elementsize=4):
        self.elementsize = elementsize

    def _transform(self, buf, out, reverse):
        arr = ensure_contiguous_ndarray(buf)
        if self.elementsize > 1 and arr.nbytes % self.elementsize:
            raise ValueError("Shuffle buffer is not an integer multiple of elementsize")
        data = _numcodecs.shuffle(_buffers.as_bytes(arr), max(self.elementsize, 1), reverse)
        if out is None:
            return np.frombuffer(data, dtype='u1')
        return _buffers.copy_result(data, out)

    def encode(self, buf, out=None):
        return self._transform(buf, out, False)

    def decode(self, buf, out=None):
        return self._transform(buf, out, True)
