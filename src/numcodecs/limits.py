import os

from .errors import DecompressedSizeLimitError

_ENV_VAR = "NUMCODECS_MAX_DECOMPRESS_BYTES"


def _read_limit_from_env() -> int | None:
    """Return the limit set by the ``NUMCODECS_MAX_DECOMPRESS_BYTES`` environment variable,
    or ``None`` if the variable is not set."""
    value = os.environ.get(_ENV_VAR)
    if value is None:
        return None
    try:
        limit = int(value)
    except ValueError:
        limit = 0
    if limit <= 0:
        # Ignoring the value would leave the process without the limit it asked for.
        raise ValueError(f"{_ENV_VAR} must be a positive integer number of bytes, got {value!r}")
    return limit


#: The largest output, in bytes, that decoding one buffer with :class:`numcodecs.zstd.Zstd`,
#: :class:`numcodecs.lz4.LZ4` or :class:`numcodecs.blosc.Blosc` may produce, or ``None`` (the
#: default) for no limit. A few kilobytes of valid compressed data can decode to hundreds of
#: megabytes, so set this when reading data from untrusted sources. Decoding raises
#: :class:`numcodecs.errors.DecompressedSizeLimitError`, a ``RuntimeError``, if the output
#: would be larger. The limit does not apply when the caller provides the output buffer, and
#: no other codec currently checks it.
#:
#: This limits the size of the output, not the memory used to decode it. Zstandard data that
#: does not declare its content size is decoded into a temporary buffer and then copied, which
#: can use about twice the limit.
#:
#: The initial value is read from the ``NUMCODECS_MAX_DECOMPRESS_BYTES`` environment
#: variable when ``numcodecs`` is imported. The import raises ``ValueError`` if the variable
#: is set to anything other than a positive integer, including an empty string.
#:
#: Assigning to this attribute affects only the current process. Worker processes started with
#: the ``spawn`` or ``forkserver`` method do not see the assigned value, so set the environment
#: variable to limit them too.
#:
#: This is deliberately a process-wide setting rather than a codec parameter, because codec
#: parameters are read from array metadata, which may be untrusted.
MAX_DECOMPRESS_BYTES: int | None = _read_limit_from_env()


def _check_decompressed_size(codec: str, size: int, limit: int | None) -> None:
    """Raise if the output of `codec`, which is at least `size` bytes, is over `limit`."""
    if limit is None:
        return
    if limit <= 0:
        raise ValueError(
            f"numcodecs.limits.MAX_DECOMPRESS_BYTES must be a positive integer or None, got {limit!r}"
        )
    if size > limit:
        raise DecompressedSizeLimitError(
            f"{codec} decompression error: output of at least {size} bytes is over the "
            f"{limit}-byte limit set by numcodecs.limits.MAX_DECOMPRESS_BYTES or the "
            f"environment variable {_ENV_VAR}"
        )
