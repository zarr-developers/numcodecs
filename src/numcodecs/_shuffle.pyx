# cython: embedsignature=True
# cython: profile=False
# cython: linetrace=False
# cython: binding=False
# cython: language_level=3
# cython: freethreading_compatible=True

cimport cython


cdef int _check_destination(const unsigned char[::1] src, unsigned char[::1] des) except -1:
    if des.shape[0] < src.shape[0]:
        raise ValueError(
            'destination buffer too small; expected at least %s, got %s'
            % (src.shape[0], des.shape[0])
        )
    return 0


@cython.boundscheck(False)
@cython.wraparound(False)
cpdef void _doShuffle(const unsigned char[::1] src, unsigned char[::1] des, Py_ssize_t element_size):
    cdef Py_ssize_t count, i, j, offset, byte_index
    # Bounds checking is off, so the destination must be checked here.
    _check_destination(src, des)
    count = len(src) // element_size
    with nogil:
        for i in range(count):
            offset = i*element_size
            for byte_index in range(element_size):
                j = byte_index*count + i
                des[j] = src[offset + byte_index]


@cython.boundscheck(False)
@cython.wraparound(False)
cpdef void _doUnshuffle(const unsigned char[::1] src, unsigned char[::1] des, Py_ssize_t element_size):
    cdef Py_ssize_t count, i, j, offset, byte_index
    # Bounds checking is off, so the destination must be checked here.
    _check_destination(src, des)
    count = len(src) // element_size
    with nogil:
        for i in range(element_size):
            offset = i*count
            for byte_index in range(count):
                j = byte_index*element_size + i
                des[j] = src[offset+byte_index]
