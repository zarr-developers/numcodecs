from . import _buffers, _numcodecs


def jenkins_lookup3(_data, initval=0):
    """Compute Bob Jenkins' lookup3 checksum with an optional 32-bit seed."""
    return _numcodecs.jenkins_lookup3(_buffers.as_bytes(_data), initval)
