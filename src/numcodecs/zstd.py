from . import _buffers, _numcodecs
from .abc import Codec

VERSION_NUMBER = _numcodecs.ZSTD_VERSION
MAJOR_VERSION_NUMBER, _rest = divmod(VERSION_NUMBER, 10000)
MINOR_VERSION_NUMBER, MICRO_VERSION_NUMBER = divmod(_rest, 100)
__version__ = f'{MAJOR_VERSION_NUMBER}.{MINOR_VERSION_NUMBER}.{MICRO_VERSION_NUMBER}'
DEFAULT_CLEVEL = 0
MAX_CLEVEL = _numcodecs.ZSTD_MAX_LEVEL


def compress(source, level=DEFAULT_CLEVEL, checksum=False):
    """Compress a contiguous buffer into a Zstandard frame."""
    return _numcodecs.zstd_compress(_buffers.source(source), level, bool(checksum))


def decompress(source, dest=None):
    """Decode one or more Zstandard frames into bytes or a writable destination."""
    return _buffers.decode(_numcodecs.zstd_decompress, _buffers.as_bytes(source), dest)


class Zstd(Codec):
    """Codec providing compression using Zstandard.

    Parameters
    ----------
    level : int
        Compression level (-131072 to 22).
    checksum : bool
        Flag to enable checksums. The default is False.

    Notes
    -----
    A small amount of compressed data can decode to a very large output. When reading data
    from untrusted sources, set ``numcodecs.limits.MAX_DECOMPRESS_BYTES`` or the
    ``NUMCODECS_MAX_DECOMPRESS_BYTES`` environment variable to limit it.

    See Also
    --------
    numcodecs.lz4.LZ4, numcodecs.blosc.Blosc

    """

    codec_id = 'zstd'

    # Note: unlike the LZ4 and Blosc codecs, there does not appear to be a (currently)
    # practical limit on the size of buffers that Zstd can process and so we don't
    # enforce a max_buffer_size option here.

    def __init__(self, level=DEFAULT_CLEVEL, checksum=False):
        self.level = level
        self.checksum = checksum

    def encode(self, buf):
        return compress(buf, self.level, self.checksum)

    def decode(self, buf, out=None):
        return decompress(buf, out)

    def __repr__(self):
        return f"{type(self).__name__}(level={self.level!r})"

    @classmethod
    def default_level(cls):
        """Returns the default compression level of the underlying zstd library."""
        return _numcodecs.ZSTD_DEFAULT_LEVEL

    @classmethod
    def min_level(cls):
        """Returns the minimum compression level of the underlying zstd library."""
        return _numcodecs.ZSTD_MIN_LEVEL

    @classmethod
    def max_level(cls):
        """Returns the maximum compression level of the underlying zstd library."""
        return _numcodecs.ZSTD_MAX_LEVEL
