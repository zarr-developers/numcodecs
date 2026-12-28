from . import _buffers, _numcodecs
from .abc import Codec

_major, _rest = divmod(_numcodecs.LZ4_VERSION, 10000)
_minor, _patch = divmod(_rest, 100)
VERSION_STRING = __version__ = f'{_major}.{_minor}.{_patch}'
DEFAULT_ACCELERATION = 1


def compress(source, acceleration=DEFAULT_ACCELERATION):
    """Compress data as an LZ4 block with a little-endian size prefix."""
    return _numcodecs.lz4_compress(_buffers.source(source, LZ4.max_buffer_size), acceleration)


def decompress(source, dest=None):
    """Decode a size-prefixed block into bytes or a writable destination."""
    return _buffers.decode(_numcodecs.lz4_decompress, _buffers.as_bytes(source), dest)


class LZ4(Codec):
    """Codec providing compression using LZ4.

    Parameters
    ----------
    acceleration : int
        Acceleration level. The larger the acceleration value, the faster the algorithm, but also
        the lesser the compression.

    Notes
    -----
    A small amount of compressed data can decode to a very large output. When reading data
    from untrusted sources, set ``numcodecs.limits.MAX_DECOMPRESS_BYTES`` or the
    ``NUMCODECS_MAX_DECOMPRESS_BYTES`` environment variable to limit it.

    See Also
    --------
    numcodecs.zstd.Zstd, numcodecs.blosc.Blosc

    """

    codec_id = 'lz4'
    max_buffer_size = 0x7E000000

    def __init__(self, acceleration=DEFAULT_ACCELERATION):
        self.acceleration = acceleration

    def encode(self, buf):
        return _numcodecs.lz4_compress(
            _buffers.source(buf, self.max_buffer_size), self.acceleration
        )

    def decode(self, buf, out=None):
        return decompress(_buffers.as_bytes(buf, self.max_buffer_size), out)
