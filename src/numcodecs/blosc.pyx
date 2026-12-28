# cython: embedsignature=True
# cython: profile=False
# cython: linetrace=False
# cython: binding=False
# cython: language_level=3
# cython: freethreading_compatible=True
import threading
import multiprocessing
import os


from cpython.bytes cimport PyBytes_AS_STRING, PyBytes_FromStringAndSize
from cpython.memoryview cimport PyMemoryView_GET_BUFFER

from .compat_ext cimport PyBytes_RESIZE, ensure_contiguous_memoryview

from . import limits
from .compat import ensure_contiguous_ndarray
from .abc import Codec
from .errors import DecodeError


cdef extern from "blosc.h":
    cdef enum:
        BLOSC_MAX_OVERHEAD,
        BLOSC_MIN_HEADER_LENGTH,
        BLOSC_VERSION_FORMAT,
        BLOSC_VERSION_STRING,
        BLOSC_VERSION_DATE,
        BLOSC_NOSHUFFLE,
        BLOSC_SHUFFLE,
        BLOSC_BITSHUFFLE,
        BLOSC_MAX_BUFFERSIZE,
        BLOSC_MAX_THREADS,
        BLOSC_MAX_TYPESIZE,
        BLOSC_MAX_BLOCKSIZE,
        BLOSC_DOSHUFFLE,
        BLOSC_DOBITSHUFFLE,
        BLOSC_MEMCPYED

    void blosc_init()
    void blosc_destroy()
    int blosc_get_nthreads()
    int blosc_set_nthreads(int nthreads)
    int blosc_set_compressor(const char *compname)
    void blosc_set_blocksize(size_t blocksize)
    char* blosc_list_compressors()
    int blosc_compress(int clevel, int doshuffle, size_t typesize, size_t nbytes,
                       void* src, void* dest, size_t destsize) nogil
    int blosc_decompress(void *src, void *dest, size_t destsize) nogil
    int blosc_getitem(void* src, int start, int nitems, void* dest)
    int blosc_compress_ctx(int clevel, int doshuffle, size_t typesize, size_t nbytes,
                           const void* src, void* dest, size_t destsize,
                           const char* compressor, size_t blocksize,
                           int numinternalthreads) nogil
    int blosc_decompress_ctx(const void* src, void* dest, size_t destsize,
                             int numinternalthreads) nogil
    void blosc_cbuffer_sizes(const void* cbuffer, size_t* nbytes, size_t* cbytes,
                             size_t* blocksize)
    char* blosc_cbuffer_complib(const void* cbuffer)
    void blosc_cbuffer_metainfo(const void* cbuffer, size_t* typesize, int* flags)


MAX_OVERHEAD = BLOSC_MAX_OVERHEAD
MAX_BUFFERSIZE = BLOSC_MAX_BUFFERSIZE
MAX_THREADS = BLOSC_MAX_THREADS
MAX_TYPESIZE = BLOSC_MAX_TYPESIZE
VERSION_STRING = <char *> BLOSC_VERSION_STRING
VERSION_DATE = <char *> BLOSC_VERSION_DATE
VERSION_STRING = VERSION_STRING.decode()
VERSION_DATE = VERSION_DATE.decode()
__version__ = VERSION_STRING
NOSHUFFLE = BLOSC_NOSHUFFLE
SHUFFLE = BLOSC_SHUFFLE
BITSHUFFLE = BLOSC_BITSHUFFLE
# automatic shuffle
AUTOSHUFFLE = -1
# automatic block size - let blosc decide
AUTOBLOCKS = 0

# How c-blosc splits blocks, from blosc.c, which does not export these. Bit 4 of the
# header flags is set when the blocks of a frame are not split. A block is otherwise
# split into one stream per byte of the type, if the type size is at most
# `_MAX_SPLITS` and each stream holds at least `_MIN_BUFFERSIZE` bytes. A last block
# shorter than the block size is never split.
cdef enum:
    _DONT_SPLIT = 0x10
    _MAX_SPLITS = 16
    _MIN_BUFFERSIZE = 128

# computed once at import; blosc_list_compressors() fills a static buffer without locking
_COMPRESSORS = tuple(blosc_list_compressors().decode('ascii').split(','))

# serializes access to blosc's global context
_MUTEX = threading.Lock()


def _reset_mutex_after_fork():
    global _MUTEX
    _MUTEX = threading.Lock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_reset_mutex_after_fork)

# store ID of process that first loads the module, so we can detect a fork later
_importer_pid = os.getpid()


def _init():
    """Initialize the Blosc library environment."""
    with _MUTEX:
        blosc_init()


def _destroy():
    """Destroy the Blosc library environment."""
    with _MUTEX:
        blosc_destroy()


def list_compressors():
    """Get a list of compressors supported in the current build."""
    return list(_COMPRESSORS)


def get_nthreads():
    """Get the number of threads that Blosc uses internally for compression and
    decompression."""
    with _MUTEX:
        return blosc_get_nthreads()


def set_nthreads(int nthreads):
    """Set the number of threads that Blosc uses internally for compression and
    decompression."""
    # blosc_set_nthreads re-creates the global context
    with _MUTEX:
        return blosc_set_nthreads(nthreads)


cdef int _check_header_length(const Py_buffer* source_pb) except -1:
    """Raise DecodeError if `source_pb` is too short to hold a blosc header."""
    if source_pb.len < BLOSC_MIN_HEADER_LENGTH:
        raise DecodeError(
            'buffer too small to contain a blosc header; expected at least %s bytes, '
            'got %s' % (BLOSC_MIN_HEADER_LENGTH, source_pb.len)
        )
    return 0


cdef int _check_frame(const Py_buffer* source_pb, size_t* nbytes) except -1:
    """Raise DecodeError unless `source_pb` holds a blosc header and the whole
    compressed frame that header declares, and store the declared decompressed size
    in `nbytes`.

    c-blosc bounds every read against the compressed size stored in the header, so
    the header must not claim more bytes than `source_pb` holds. This is the check
    `blosc_cbuffer_validate` performs, except that trailing bytes after the
    compressed frame are tolerated.

    It also applies the checks c-blosc makes on the format version, the sizes and the
    block layout in the header, so that a header c-blosc would reject anyway is
    rejected before `decompress` allocates `nbytes` for the output. This does not
    bound the ratio of output to input size: the block offsets are only checked by
    c-blosc while it decodes, and valid frames of highly compressible data have large
    ratios too.

    The block layout check does not depend on the c-blosc version. c-blosc before
    1.21.7 decodes a split block whose size is not a multiple of the type size
    without writing the last `blocksize % typesize` bytes of the block.
    """
    cdef size_t cbytes, blocksize, typesize, nblocks
    cdef int flags
    cdef const unsigned char* header
    _check_header_length(source_pb)
    header = <const unsigned char*>source_pb.buf
    # the readers below report every size as 0 for a format version they do not know
    if header[0] != BLOSC_VERSION_FORMAT:
        raise DecodeError(
            'the blosc header declares format version %s; expected %s' % (
                header[0], BLOSC_VERSION_FORMAT
            )
        )
    blosc_cbuffer_sizes(source_pb.buf, nbytes, &cbytes, &blocksize)
    if cbytes < BLOSC_MIN_HEADER_LENGTH:
        raise DecodeError(
            'the blosc header declares %s compressed bytes, fewer than the %s-byte '
            'header' % (cbytes, BLOSC_MIN_HEADER_LENGTH)
        )
    if cbytes > <size_t>source_pb.len:
        raise DecodeError(
            'the blosc header declares %s compressed bytes, but the buffer holds %s '
            'bytes' % (cbytes, source_pb.len)
        )
    if nbytes[0] > BLOSC_MAX_BUFFERSIZE:
        raise DecodeError(
            'the blosc header declares %s decompressed bytes, more than the maximum '
            'of %s' % (nbytes[0], BLOSC_MAX_BUFFERSIZE)
        )
    if nbytes[0] == 0:
        # c-blosc decodes an empty frame without looking at the rest of the header
        return 0
    if blocksize == 0 or blocksize > nbytes[0] or blocksize > BLOSC_MAX_BLOCKSIZE:
        raise DecodeError(
            'the blosc header declares a block size of %s bytes, which is not valid '
            'for %s decompressed bytes' % (blocksize, nbytes[0])
        )
    blosc_cbuffer_metainfo(source_pb.buf, &typesize, &flags)
    if typesize == 0:
        raise DecodeError('the blosc header declares a type size of 0')
    if flags & BLOSC_MEMCPYED:
        if cbytes != nbytes[0] + BLOSC_MAX_OVERHEAD:
            raise DecodeError(
                'the blosc header declares an uncompressed frame of %s bytes, but '
                '%s compressed bytes; expected %s' % (
                    nbytes[0], cbytes, nbytes[0] + BLOSC_MAX_OVERHEAD
                )
            )
    else:
        nblocks = nbytes[0] // blocksize + (nbytes[0] % blocksize != 0)
        if nblocks > (cbytes - BLOSC_MIN_HEADER_LENGTH) // 4:
            raise DecodeError(
                'the blosc header declares %s blocks, but %s compressed bytes cannot '
                'hold their offsets' % (nblocks, cbytes)
            )
        # The frame has at least one block of `blocksize` bytes, because `blocksize`
        # is at most `nbytes`. If c-blosc splits that block, each of the `typesize`
        # streams decodes to `blocksize // typesize` bytes. `flags` holds only the
        # three lowest bits of the flags byte, so read the split flag from the header.
        if (
            not (header[2] & _DONT_SPLIT)
            and typesize <= _MAX_SPLITS
            and blocksize // typesize >= _MIN_BUFFERSIZE
            and blocksize % typesize != 0
        ):
            raise DecodeError(
                'the blosc header declares split blocks of %s bytes, which is not a '
                'multiple of the type size of %s bytes' % (blocksize, typesize)
            )
    return 0


def _cbuffer_sizes(source):
    """Return information about a compressed buffer, namely the number of uncompressed
    bytes (`nbytes`) and compressed (`cbytes`).  It also returns the `blocksize` (which
    is used internally for doing the compression by blocks).

    Returns
    -------
    nbytes : int
    cbytes : int
    blocksize : int

    """
    cdef:
        memoryview source_mv
        const Py_buffer* source_pb
        size_t nbytes, cbytes, blocksize

    # obtain source memoryview
    source_mv = ensure_contiguous_memoryview(source)
    source_pb = PyMemoryView_GET_BUFFER(source_mv)
    _check_header_length(source_pb)

    # determine buffer size
    blosc_cbuffer_sizes(source_pb.buf, &nbytes, &cbytes, &blocksize)

    return nbytes, cbytes, blocksize


def cbuffer_complib(source):
    """Return the name of the compression library used to compress `source`."""
    cdef:
        memoryview source_mv
        const Py_buffer* source_pb
        const char* complib_ptr

    # obtain source memoryview
    source_mv = ensure_contiguous_memoryview(source)
    source_pb = PyMemoryView_GET_BUFFER(source_mv)
    _check_header_length(source_pb)

    # determine compression library
    complib_ptr = blosc_cbuffer_complib(source_pb.buf)
    if complib_ptr == NULL:
        raise DecodeError(
            'the blosc header names unknown compression library code %s'
            % ((<const unsigned char*>source_pb.buf)[2] >> 5)
        )

    return complib_ptr.decode('ascii')


def _cbuffer_metainfo(source):
    """Return some meta-information about the compressed buffer in `source`, including
    the typesize, whether the shuffle or bit-shuffle filters were used, and the
    whether the buffer was memcpyed.

    Returns
    -------
    typesize
    shuffle
    memcpyed

    """
    cdef:
        memoryview source_mv
        const Py_buffer* source_pb
        size_t typesize
        int flags

    # obtain source memoryview
    source_mv = ensure_contiguous_memoryview(source)
    source_pb = PyMemoryView_GET_BUFFER(source_mv)
    _check_header_length(source_pb)

    # determine buffer size
    blosc_cbuffer_metainfo(source_pb.buf, &typesize, &flags)

    # decompose flags
    if flags & BLOSC_DOSHUFFLE:
        shuffle = SHUFFLE
    elif flags & BLOSC_DOBITSHUFFLE:
        shuffle = BITSHUFFLE
    else:
        shuffle = NOSHUFFLE
    memcpyed = flags & BLOSC_MEMCPYED

    return typesize, shuffle, memcpyed

def _err_bad_cname(cname):
    raise ValueError('bad compressor or compressor not supported: %r; expected one of '
                     '%s' % (cname, list_compressors()))


def compress(source, char* cname, int clevel, int shuffle=SHUFFLE,
             int blocksize=AUTOBLOCKS, typesize=None):
    """Compress data.

    Parameters
    ----------
    source : bytes-like
        Data to be compressed. Can be any object supporting the buffer
        protocol.
    cname : bytes
        Name of compression library to use.
    clevel : int
        Compression level.
    shuffle : int
        Either NOSHUFFLE (0), SHUFFLE (1), BITSHUFFLE (2) or AUTOSHUFFLE (-1). If AUTOSHUFFLE,
        bit-shuffle will be used for buffers with itemsize 1, and byte-shuffle will
        be used otherwise. The default is `SHUFFLE`.
    blocksize : int
        The requested size of the compressed blocks.  If 0, an automatic blocksize will
        be used.

    Returns
    -------
    dest : bytes
        Compressed data.

    """

    cdef:
        memoryview source_mv
        const Py_buffer* source_pb
        const char* source_ptr
        size_t nbytes, itemsize
        int cbytes
        bytes dest
        char* dest_ptr

    # check valid cname early
    cname_str = cname.decode('ascii')
    if cname_str not in _COMPRESSORS:
        _err_bad_cname(cname_str)

    # obtain source memoryview
    source_mv = ensure_contiguous_memoryview(source)
    source_pb = PyMemoryView_GET_BUFFER(source_mv)

    # extract metadata
    source_ptr = <const char*>source_pb.buf
    nbytes = source_pb.len

    # validate typesize
    if isinstance(typesize, int):
        if typesize < 1:
            raise ValueError(f"Cannot use typesize {typesize} less than 1.")
        itemsize = typesize
    else:
        itemsize = source_pb.itemsize
        if itemsize == 0:
            # blosc does not accept a typesize of 0 (older versions crashed on it),
            # which zero-size dtypes such as a structured dtype with a zero-length
            # field give; the buffer is empty in that case, so any typesize works
            itemsize = 1

    # determine shuffle
    if shuffle == AUTOSHUFFLE:
        if itemsize == 1:
            shuffle = BITSHUFFLE
        else:
            shuffle = SHUFFLE
    elif shuffle not in [NOSHUFFLE, SHUFFLE, BITSHUFFLE]:
        raise ValueError('invalid shuffle argument; expected -1, 0, 1 or 2, found %r' %
                         shuffle)

    try:

        # setup destination
        dest = PyBytes_FromStringAndSize(NULL, nbytes + BLOSC_MAX_OVERHEAD)
        dest_ptr = PyBytes_AS_STRING(dest)

        # perform compression
        if _get_use_threads():
            # allow blosc to use threads internally

            # N.B., we are using blosc's global context, and so we need to use a lock
            # to ensure no-one else can modify the global context while we're setting it
            # up and using it (including set_nthreads/_destroy re-initializing it).
            with _MUTEX:

                # set compressor
                compressor_set = blosc_set_compressor(cname)
                if compressor_set < 0:
                    # shouldn't happen if we checked against list of compressors
                    # already, but just in case
                    _err_bad_cname(cname_str)

                # set blocksize
                blosc_set_blocksize(blocksize)

                # perform compression
                with nogil:
                    cbytes = blosc_compress(clevel, shuffle, itemsize, nbytes, source_ptr,
                                            dest_ptr, nbytes + BLOSC_MAX_OVERHEAD)

        else:
            with nogil:
                cbytes = blosc_compress_ctx(clevel, shuffle, itemsize, nbytes, source_ptr,
                                            dest_ptr, nbytes + BLOSC_MAX_OVERHEAD,
                                            cname, blocksize, 1)

    finally:
        pass

    # check compression was successful
    if cbytes <= 0:
        raise RuntimeError('error during blosc compression: %d' % cbytes)

    # resize after compression
    PyBytes_RESIZE(dest, cbytes)

    return dest


def decompress(source, dest=None):
    """Decompress data.

    Parameters
    ----------
    source : bytes-like
        Compressed data, including blosc header. Can be any object supporting the buffer
        protocol.
    dest : array-like, optional
        Object to decompress into.

    Returns
    -------
    dest : bytes
        Object containing decompressed data.

    Notes
    -----
    If `dest` is not provided, the size of the output is limited by
    ``numcodecs.limits.MAX_DECOMPRESS_BYTES``, which is not set by default.

    """
    cdef:
        int ret
        memoryview source_mv
        const Py_buffer* source_pb
        const char* source_ptr
        memoryview dest_mv
        Py_buffer* dest_pb
        char* dest_ptr
        size_t nbytes

    # obtain source memoryview
    source_mv = ensure_contiguous_memoryview(source)
    source_pb = PyMemoryView_GET_BUFFER(source_mv)

    # get source pointer
    source_ptr = <const char*>source_pb.buf

    _check_frame(source_pb, &nbytes)

    # setup destination buffer
    if dest is None:
        # the header checks in `_check_frame` do not bound the declared size, so a few
        # bytes can declare 2 GiB
        limits._check_decompressed_size('Blosc', nbytes, limits.MAX_DECOMPRESS_BYTES)
        # allocate memory
        dest_1d = dest = PyBytes_FromStringAndSize(NULL, nbytes)
    else:
        dest_1d = ensure_contiguous_ndarray(dest)

    # obtain dest memoryview
    dest_mv = memoryview(dest_1d)
    dest_pb = PyMemoryView_GET_BUFFER(dest_mv)
    dest_ptr = <char*>dest_pb.buf
    dest_nbytes = dest_pb.len

    try:

        # guard condition
        if dest_nbytes < nbytes:
            raise ValueError('destination buffer too small; expected at least %s, '
                             'got %s' % (nbytes, dest_nbytes))

        # c-blosc returns 0 for an empty frame, which would read as an error below
        if nbytes == 0:
            return dest

        # perform decompression
        if _get_use_threads():
            # allow blosc to use threads internally
            with _MUTEX:
                with nogil:
                    ret = blosc_decompress(source_ptr, dest_ptr, nbytes)
        else:
            with nogil:
                ret = blosc_decompress_ctx(source_ptr, dest_ptr, nbytes, 1)

    finally:
        pass

    # handle errors
    if ret <= 0:
        raise DecodeError('error during blosc decompression: %d' % ret)
    # c-blosc returns the number of bytes it wrote, so a smaller count means part of
    # `dest` was left unwritten
    if <size_t>ret != nbytes:
        raise DecodeError(
            'blosc decompressed %s bytes, but the header declares %s' % (ret, nbytes)
        )

    return dest


# set the value of this variable to True or False to override the
# default adaptive behaviour
use_threads = None


def _get_use_threads():
    global use_threads
    proc = multiprocessing.current_process()

    # check for fork
    if proc.pid != _importer_pid:
        # If this module has been imported in the parent process, and the current process
        # is a fork, attempting to use blosc in multi-threaded mode will cause a
        # program hang, so we force use of blosc ctx functions, i.e., no threads.
        return False

    if use_threads in [True, False]:
        # user has manually overridden the default behaviour
        _use_threads = use_threads

    else:
        # Adaptive behaviour: allow blosc to use threads if it is being called from the
        # main Python thread in the main Python process, inferring that it is being run
        # from within a single-threaded, single-process program; otherwise do not allow
        # blosc to use threads, inferring it is being run from within a multi-threaded
        # program or multi-process program

        if proc.name != 'MainProcess':
            _use_threads = False
        elif hasattr(threading, 'main_thread'):
            _use_threads = (threading.main_thread() == threading.current_thread())
        else:
            _use_threads = threading.current_thread().name == 'MainThread'

    return _use_threads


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
        buf = ensure_contiguous_ndarray(buf, self.max_buffer_size)
        return compress(buf, self._cname_bytes, self.clevel, self.shuffle, self.blocksize, self._typesize)

    def decode(self, buf, out=None):
        buf = ensure_contiguous_ndarray(buf, self.max_buffer_size)
        return decompress(buf, out)

    def __repr__(self):
        r = '%s(cname=%r, clevel=%r, shuffle=%s, blocksize=%s)' % \
            (type(self).__name__,
             self.cname,
             self.clevel,
             _shuffle_repr[self.shuffle + 1],
             self.blocksize)
        return r
