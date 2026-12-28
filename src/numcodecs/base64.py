from . import _buffers, _numcodecs
from .abc import Codec


class Base64(Codec):
    """Codec providing base64 encoding."""

    codec_id = "base64"

    def encode(self, buf):
        return _numcodecs.base64_encode(_buffers.as_bytes(buf))

    def decode(self, buf, out=None):
        data = _buffers.as_bytes(buf)
        try:
            result = _numcodecs.base64_decode(data)
        except ValueError:
            # Preserve the permissive stdlib handling of whitespace and excess padding.
            from base64 import standard_b64decode

            result = standard_b64decode(data)
        return _buffers.copy_result(result, out, exact=True)
