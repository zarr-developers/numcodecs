import multiprocessing
import os
import struct
import threading

from . import _buffers, _numcodecs
from .abc import Codec
from .compat import ensure_contiguous_ndarray
from .errors import DecodeError

MAX_OVERHEAD = 16
MAX_BUFFERSIZE = 2**31 - 1 - MAX_OVERHEAD
MAX_THREADS = _numcodecs.BLOSC_MAX_THREADS
MAX_TYPESIZE = 255
VERSION_STRING = __version__ = _numcodecs.BLOSC_VERSION
VERSION_DATE = '$Date:: 2024-06-24 #$'
NOSHUFFLE = 0
SHUFFLE = 1
BITSHUFFLE = 2
AUTOSHUFFLE = -1
AUTOBLOCKS = 0

_COMPRESSORS = tuple(_numcodecs.BLOSC_COMPRESSORS.split(','))
_importer_pid = os.getpid()
use_threads: bool | None = None


get_nthreads = _numcodecs.get_nthreads
set_nthreads = _numcodecs.set_nthreads


def list_compressors():
    """Get the compressors supported by this build."""
    return list(_COMPRESSORS)


def _get_use_threads():
    if os.getpid() != _importer_pid:
        return False
    if use_threads is not None:
        return use_threads
    return (
        multiprocessing.current_process().name == 'MainProcess'
        and threading.main_thread() == threading.current_thread()
    )


def _header(source):
    view = ensure_contiguous_ndarray(source).view('u1')
    if view.size < 16:
        raise DecodeError('buffer too small to contain a blosc header')
    return struct.unpack_from('<BBBBIII', view)


def _cbuffer_sizes(source):
    """Return the uncompressed size, compressed size and block size."""
    version, _, _, _, size, block, compressed = _header(source)
    return (size, compressed, block) if version == 2 else (0, 0, 0)


def _cbuffer_metainfo(source):
    """Return type size, shuffle mode and the memcpy flag."""
    version, _, flags, size, *_ = _header(source)
    shuffle = SHUFFLE if flags & 1 else BITSHUFFLE if flags & 4 else NOSHUFFLE
    return (size, shuffle, flags & 2) if version == 2 else (0, 0, 0)


def cbuffer_complib(source):
    """Return the name of the compression library used to compress source."""
    code = _header(source)[2] >> 5
    try:
        return ('BloscLZ', 'LZ4', 'Snappy', 'Zlib', 'Zstd')[code]
    except IndexError:
        raise DecodeError(f'unknown compression library code {code}') from None


def compress(source, cname, clevel, shuffle=SHUFFLE, blocksize=AUTOBLOCKS, typesize=None):
    """Compress a contiguous buffer, reusing the Blosc pool for threaded calls."""
    name = cname.decode('ascii')
    if name not in _COMPRESSORS:
        raise ValueError(
            f'bad compressor or compressor not supported: {name!r}; expected one of {list_compressors()}'
        )
    if not isinstance(typesize, int):
        typesize = 1 if isinstance(source, bytes) else ensure_contiguous_ndarray(source).itemsize
    if typesize < 1:
        raise ValueError(f"Cannot use typesize {typesize} less than 1.")
    return _numcodecs.blosc_compress(
        _buffers.source(source, MAX_BUFFERSIZE),
        name,
        clevel,
        shuffle,
        blocksize,
        typesize,
        _get_use_threads(),
    )


def decompress(source, dest=None):
    """Decode a Blosc frame, optionally writing directly into a writable destination."""
    return _buffers.decode(
        _numcodecs.blosc_decompress, _buffers.as_bytes(source), dest, _get_use_threads()
    )


_shuffle_repr = ['AUTOSHUFFLE', 'NOSHUFFLE', 'SHUFFLE', 'BITSHUFFLE']


class Blosc(Codec):
    """Codec providing compression using the Blosc meta-compressor.

    Parameters
    ----------
    cname : string, optional
        A string naming one of the compression algorithms available within blosc, e.g.,
        'zstd', 'blosclz', 'lz4', 'lz4hc', 'zlib' or 'snappy'.
    clevel : integer, optional
        An integer between 0 and 9 specifying the compression level.
    shuffle : integer, optional
        Either NOSHUFFLE (0), SHUFFLE (1), BITSHUFFLE (2) or AUTOSHUFFLE (-1). If AUTOSHUFFLE,
        bit-shuffle will be used for buffers with itemsize 1, and byte-shuffle will
        be used otherwise. The default is `SHUFFLE`.
    blocksize : int
        The requested size of the compressed blocks.  If 0 (default), an automatic
        blocksize will be used.
    typesize : int, optional
        The size in bytes of uncompressed array elements.

    Notes
    -----
    A small amount of compressed data can decode to a very large output. When reading data
    from untrusted sources, set ``numcodecs.limits.MAX_DECOMPRESS_BYTES`` or the
    ``NUMCODECS_MAX_DECOMPRESS_BYTES`` environment variable to limit it.

    See Also
    --------
    numcodecs.zstd.Zstd, numcodecs.lz4.LZ4

    """

    codec_id = 'blosc'
    NOSHUFFLE = NOSHUFFLE
    SHUFFLE = SHUFFLE
    BITSHUFFLE = BITSHUFFLE
    AUTOSHUFFLE = AUTOSHUFFLE
    max_buffer_size = 2**31 - 1

    def __init__(self, cname='lz4', clevel=5, shuffle=SHUFFLE, blocksize=AUTOBLOCKS, typesize=None):
        if isinstance(typesize, int) and typesize < 1:
            raise ValueError(f"Cannot use typesize {typesize} less than 1.")
        self.cname = cname
        if isinstance(cname, str):
            self._cname_bytes = cname.encode('ascii')
        else:
            self._cname_bytes = cname
        self.clevel = clevel
        self.shuffle = shuffle
        self.blocksize = blocksize
        self._typesize = typesize

    def encode(self, buf):
        if not isinstance(buf, bytes) or len(buf) > self.max_buffer_size:
            buf = ensure_contiguous_ndarray(buf, self.max_buffer_size)
        return compress(
            buf, self._cname_bytes, self.clevel, self.shuffle, self.blocksize, self._typesize
        )

    def decode(self, buf, out=None):
        return decompress(_buffers.as_bytes(buf, self.max_buffer_size), out)

    def __repr__(self):
        shuffle = _shuffle_repr[self.shuffle + 1]
        return (
            f"{type(self).__name__}(cname={self.cname!r}, clevel={self.clevel!r}, "
            f"shuffle={shuffle}, blocksize={self.blocksize})"
        )
