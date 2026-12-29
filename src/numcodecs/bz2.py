from . import _buffers, _numcodecs
from .abc import Codec


class BZ2(Codec):
    """Codec providing compression using bzip2.

    Parameters
    ----------
    level : int
        Compression level.

    """

    codec_id = 'bz2'

    def __init__(self, level=1):
        self.level = level

    def encode(self, buf):
        return _numcodecs.compress(self.codec_id, _buffers.as_bytes(buf), self.level)

    def decode(self, buf, out=None):
        capacity = None if out is None else len(_buffers.destination(out))
        result = _numcodecs.decompress(self.codec_id, _buffers.as_bytes(buf), capacity)
        return _buffers.copy_result(result, out, exact=True)
