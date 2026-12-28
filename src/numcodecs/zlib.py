from . import _buffers, _numcodecs
from .abc import Codec


class Zlib(Codec):
    """Codec providing zlib compression.

    Parameters
    ----------
    level : int
        Compression level.

    """

    codec_id = 'zlib'

    def __init__(self, level=1):
        self.level = level

    def encode(self, buf):
        return _numcodecs.compress(self.codec_id, _buffers.as_bytes(buf), self.level)

    def decode(self, buf, out=None):
        capacity = None if out is None else len(_buffers.destination(out))
        data = _buffers.as_bytes(buf)
        try:
            result = _numcodecs.decompress(self.codec_id, data, capacity)
        except ValueError as exc:
            from zlib import error

            raise error(str(exc)) from exc
        return _buffers.copy_result(result, out, exact=True)
