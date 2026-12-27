"""
This module defines custom exceptions that are raised in the `numcodecs` codebase.
"""


class UnknownCodecError(ValueError):
    """
    An exception that is raised when trying to receive a codec that has not been registered.

    Parameters
    ----------
    codec_id : str
        Codec identifier.

    Examples
    ----------
    >>> import numcodecs
    >>> numcodecs.get_codec({"codec_id": "unknown"})
    Traceback (most recent call last):
        ...
    UnknownCodecError: codec not available: 'unknown'
    """

    def __init__(self, codec_id: str):
        self.codec_id = codec_id
        super().__init__(f"codec not available: '{codec_id}'")


class UnsafeDecodeError(RuntimeError):
    """
    An exception that is raised when a codec refuses to decode data because decoding
    could execute arbitrary code, and the running process has not opted in.
    """


class DecodeError(ValueError, RuntimeError):
    """
    An exception that is raised when a codec cannot decode its input because the input
    is malformed or truncated. Currently only `Blosc` raises it.

    Before it was added, `Blosc` usually raised `RuntimeError` for undecodable input. It
    subclasses `RuntimeError` so that handlers written for that catch it, and
    `ValueError` because the input is invalid.
    """


class DecompressedSizeLimitError(RuntimeError):
    """
    An exception that is raised when a codec refuses to decode data because the output
    would be larger than `numcodecs.limits.MAX_DECOMPRESS_BYTES`.

    It subclasses `RuntimeError`, which `Zstd` and `LZ4` also raise for input they cannot
    decode, so catch this exception first to tell the two cases apart.
    """
