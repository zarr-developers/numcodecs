from . import _buffers, _numcodecs


def _doShuffle(src, des, element_size):
    _buffers.copy_result(_numcodecs.shuffle(_buffers.as_bytes(src), element_size, False), des)


def _doUnshuffle(src, des, element_size):
    _buffers.copy_result(_numcodecs.shuffle(_buffers.as_bytes(src), element_size, True), des)
