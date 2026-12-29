import struct

from . import _buffers, _numcodecs
from .abc import Codec


class Fletcher32(Codec):
    """HDF5 Fletcher checksum using 16-bit words and a 32-bit little-endian footer."""

    codec_id = 'fletcher32'

    def encode(self, buf):
        data = _buffers.as_bytes(buf)
        return data + struct.pack('<I', _numcodecs.fletcher32(data))

    def decode(self, buf, out=None):
        data = _buffers.as_bytes(buf)
        if len(data) < 4:
            raise ValueError('Input buffer is too short to contain a fletcher32 checksum.')
        payload = data[:-4]
        found = struct.unpack_from('<I', data, len(payload))[0]
        val = _numcodecs.fletcher32(payload)
        if found != val:
            raise RuntimeError(
                f"The fletcher32 checksum of the data ({val}) did not"
                f" match the expected checksum ({found}).\n"
                "This could be a sign that the data has been corrupted."
            )
        return _buffers.copy_result(memoryview(payload), out, exact=True)
