import array
import codecs
from collections.abc import Buffer
from typing import Literal

import numpy as np

from .ndarray_like import NDArrayLike, is_ndarray_like


def ensure_ndarray_like(buf) -> NDArrayLike:
    """Convenience function to coerce `buf` to ndarray-like array.

    Parameters
    ----------
    buf : ndarray-like, array-like, or bytes-like
        A numpy array like object such as numpy.ndarray, cupy.ndarray, or
        any object exporting a buffer interface.

    Returns
    -------
    arr : NDArrayLike
        A ndarray-like, sharing memory with `buf`.

    Notes
    -----
    This function will not create a copy under any circumstances, it is guaranteed to
    return a view on memory exported by `buf`.
    """

    if not is_ndarray_like(buf):
        if isinstance(buf, array.array) and buf.typecode in "cu":
            # Guard condition, do not support array.array with unicode type, this is
            # problematic because numpy does not support it on all platforms. Also do not
            # support char as it was removed in Python 3.
            raise TypeError("array.array with char or unicode type is not supported")
        else:
            # N.B., first take a memoryview to make sure that we subsequently create a
            # numpy array from a memory buffer with no copy
            mem = memoryview(buf)
            # instantiate array from memoryview, ensures no copy
            buf = np.array(mem, copy=False)
    return buf


def ensure_ndarray(buf) -> np.ndarray:
    """Convenience function to coerce `buf` to a numpy array, if it is not already a
    numpy array.

    Parameters
    ----------
    buf : array-like or bytes-like
        A numpy array or any object exporting a buffer interface.

    Returns
    -------
    arr : ndarray
        A numpy array, sharing memory with `buf`.

    Notes
    -----
    This function will not create a copy under any circumstances, it is guaranteed to
    return a view on memory exported by `buf`.
    """
    return np.array(ensure_ndarray_like(buf), copy=False)


def ensure_contiguous_ndarray_like(buf, max_buffer_size=None, flatten=True) -> NDArrayLike:
    """Convenience function to coerce `buf` to ndarray-like array.
    Also ensures that the returned value exports fully contiguous memory,
    and supports the new-style buffer interface. If the optional max_buffer_size is
    provided, raise a ValueError if the number of bytes consumed by the returned
    array exceeds this value.

    Parameters
    ----------
    buf : ndarray-like, array-like, or bytes-like
        A numpy array like object such as numpy.ndarray, cupy.ndarray, or
        any object exporting a buffer interface.
    max_buffer_size : int
        If specified, the largest allowable value of arr.nbytes, where arr
        is the returned array.
    flatten : bool
        If True, the array are flatten.

    Returns
    -------
    arr : NDArrayLike
        A ndarray-like, sharing memory with `buf`.

    Notes
    -----
    This function will not create a copy under any circumstances, it is guaranteed to
    return a view on memory exported by `buf`.
    """
    arr = ensure_ndarray_like(buf)

    # check for object arrays, these are just memory pointers, actual memory holding
    # item data is scattered elsewhere
    if arr.dtype == object:
        raise TypeError("object arrays are not supported")

    # check for datetime or timedelta ndarray, the buffer interface doesn't support those
    if arr.dtype.kind in "Mm":
        arr = arr.view(np.int64)  # type: ignore[arg-type]

    # check memory is contiguous, if so flatten
    if arr.flags.c_contiguous or arr.flags.f_contiguous:
        if flatten:
            # can flatten without copy
            arr = arr.reshape(-1, order="A")
    else:
        raise ValueError("an array with contiguous memory is required")

    if max_buffer_size is not None and arr.nbytes > max_buffer_size:
        msg = f"Codec does not support buffers of > {max_buffer_size} bytes"
        raise ValueError(msg)

    return arr


def ensure_contiguous_ndarray(buf, max_buffer_size=None, flatten=True) -> np.ndarray:
    """Convenience function to coerce `buf` to a numpy array, if it is not already a
    numpy array. Also ensures that the returned value exports fully contiguous memory,
    and supports the new-style buffer interface. If the optional max_buffer_size is
    provided, raise a ValueError if the number of bytes consumed by the returned
    array exceeds this value.

    Parameters
    ----------
    buf : array-like or bytes-like
        A numpy array or any object exporting a buffer interface.
    max_buffer_size : int
        If specified, the largest allowable value of arr.nbytes, where arr
        is the returned array.
    flatten : bool
        If True, the array are flatten.

    Returns
    -------
    arr : ndarray
        A numpy array, sharing memory with `buf`.

    Notes
    -----
    This function will not create a copy under any circumstances, it is guaranteed to
    return a view on memory exported by `buf`.
    """

    return ensure_ndarray(
        ensure_contiguous_ndarray_like(buf, max_buffer_size=max_buffer_size, flatten=flatten)
    )


def ensure_bytes(buf) -> bytes:
    """Obtain a bytes object from memory exposed by `buf`."""

    if not isinstance(buf, bytes):
        arr = ensure_ndarray_like(buf)

        # check for object arrays, these are just memory pointers,
        # actual memory holding item data is scattered elsewhere
        if arr.dtype == object:
            raise TypeError("object arrays are not supported")

        # create bytes
        buf = arr.tobytes(order="A")

    return buf


# Kinds of data type that `ensure_scalar_dtype` accepts. This is an allowlist, so that a kind
# added to numpy later is refused until it is known to be safe. Object ("O") is safe because
# numpy refuses to view a buffer as object, and codecs that can't support it say so.
_SCALAR_KINDS = frozenset("biufcmMSUVO")


def ensure_scalar_dtype(dtype, *, allow_string=False) -> np.dtype:
    """Convenience function to coerce `dtype` to a numpy data type that is safe to use when
    it comes from an untrusted codec configuration.

    Parameters
    ----------
    dtype : data-type
        Anything accepted by :class:`numpy.dtype`.
    allow_string : bool, optional
        If True, also accept the variable-width :class:`numpy.dtypes.StringDType`. Only safe
        if arrays that already have this data type are not viewed as it, see Notes.

    Returns
    -------
    dtype : dtype
        A numpy data type in which every byte of an item holds data.

    Notes
    -----
    Structured and subarray data types are refused. The configuration chooses their field
    offsets and item size, so they can contain padding, which numpy does not initialise,
    and with numpy < 2.6 their fields can lie outside the item. Extended precision floats
    are refused where they contain padding, i.e., on x86.

    An array of `StringDType` refers to memory owned by its data type instance. Viewing it as
    another instance, which numpy < 2.5 allows, makes it refer to unrelated or freed memory.
    """
    dtype = np.dtype(dtype)

    # N.B., check `names` and not `fields`, a structured data type can have no fields
    if dtype.names is not None or dtype.subdtype is not None:
        raise ValueError("structured and subarray data types are not supported")

    # the x87 80-bit format (63 bit mantissa) is stored in 12 or 16 bytes, other formats
    # of long double have no padding
    if dtype.type in (np.longdouble, np.clongdouble) and np.finfo(np.longdouble).nmant == 63:
        raise ValueError("extended precision data types with padding are not supported")

    if dtype.kind not in _SCALAR_KINDS and not (allow_string and dtype.kind == "T"):
        raise ValueError(f"data type {dtype} is not supported")

    return dtype


def check_dtype_conversion(a: np.dtype, b: np.dtype) -> None:
    """Raise ValueError if a codec configuration converts between `a` and `b`, in either
    direction, and that is not safe.

    numpy < 2.4.5 writes past the end of the output when it converts timedelta to a string
    data type of one or two characters.
    """
    kinds = {a.kind, b.kind}
    if "m" in kinds and kinds & {"S", "U"}:
        raise ValueError(f"conversion between {a} and {b} is not supported")


# numpy < 2.5.5 can crash the interpreter when it converts bytes strings to datetimes and
# one of them is not a valid date
_BYTES_TO_DATETIME_UNSAFE = np.lib.NumpyVersion(np.__version__) < "2.5.5"


def astype_checked(arr: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Return a copy of `arr` converted to `dtype`, like :meth:`numpy.ndarray.astype`, for
    data that may come from an untrusted source.

    Bytes strings are converted to datetimes by way of text, where numpy converts them
    directly and that is not safe, see `_BYTES_TO_DATETIME_UNSAFE`. A string that is not a
    valid date raises ValueError either way.
    """
    if _BYTES_TO_DATETIME_UNSAFE and arr.dtype.kind == "S" and dtype.kind == "M":
        arr = arr.astype(f"U{max(arr.dtype.itemsize, 1)}")
    return arr.astype(dtype)


def ensure_text(s, encoding="utf-8"):
    if not isinstance(s, str):
        s = ensure_contiguous_ndarray(s)
        s = codecs.decode(s, encoding)
    return s


def ndarray_copy(src, dst) -> NDArrayLike | Buffer:
    """Copy the contents of the array from `src` to `dst`."""

    if dst is None:
        # no-op
        return src

    # ensure ndarray like
    original = dst
    src = ensure_ndarray_like(src)
    dst = ensure_ndarray_like(dst)

    # flatten source array
    src = src.reshape(-1, order="A")

    # ensure same data type, see `ensure_scalar_dtype` for why this must not view needlessly
    casting: Literal["same_kind", "unsafe"] = "same_kind"
    if src.dtype.kind == "T" and dst.dtype.kind == "T":
        # Never view one variable-width string data type as another. Instances that differ,
        # e.g. in `na_object`, are converted by the copy below instead.
        casting = "unsafe"
    elif dst.dtype != object and src.dtype != dst.dtype:
        src = src.view(dst.dtype)

    # reshape source to match destination
    if src.shape != dst.shape:
        if dst.flags.f_contiguous:
            order = "F"
        else:
            order = "C"
        src = src.reshape(dst.shape, order=order)

    # copy via numpy
    np.copyto(dst, src, casting=casting)

    return original
