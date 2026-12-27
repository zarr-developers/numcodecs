import itertools
import json as _json
import textwrap

import numpy as np

from .abc import Codec
from .compat import ensure_scalar_dtype, ensure_text


def _empty_for_items(items, out=None):
    """Allocate the array for `items`, a decoded JSON or MsgPack chunk: the (nested)
    elements, followed by the dtype string and the shape.

    All of it is untrusted, so nothing is allocated unless every declared element is there.
    """
    if not isinstance(items, list) or len(items) < 2:
        raise ValueError("corrupt buffer, dtype or shape missing")
    *data, dtype, shape = items

    # `encode` writes `dtype.str`, which MsgPack(raw=True) unpacks as bytes. Anything else
    # could describe padding, which would expose uninitialized memory, or fields outside the
    # item. A string can also hold fields or a subarray, e.g. "(1000,)f8".
    if not isinstance(dtype, (str, bytes)):
        raise ValueError("corrupt buffer, unexpected dtype")  # noqa: TRY004
    try:
        dtype = np.dtype(dtype)
        # The same rule as for the data types in a codec configuration, except that long
        # doubles are dealt with below. N.B., a data type that numpy cannot parse raises
        # TypeError, SyntaxError or ValueError.
        if dtype.char not in "gG":
            dtype = ensure_scalar_dtype(dtype)
    except (TypeError, SyntaxError, ValueError) as e:
        raise ValueError("corrupt buffer, unexpected dtype") from e

    # N.B., bool is a subclass of int
    if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("corrupt buffer, invalid shape")

    # long doubles can have padding too, and `encode` only supports empty arrays of them
    if dtype.char in "gG" and 0 not in shape:
        raise ValueError("corrupt buffer, unexpected dtype")

    # Elements of object arrays can be lists, so only look as deep as the shape goes.
    # `encode` writes a 0-d array as one element.
    level = [data]
    for i, n in enumerate(shape or [1]):
        if i > 0:
            level = list(itertools.chain.from_iterable(level))
        if any(not isinstance(x, list) or len(x) != n for x in level):
            raise ValueError("corrupt buffer, elements do not match shape")

    # `encode` writes raw void elements in full, so a larger item size than that is corrupt
    if dtype.kind == "V" and any(
        not isinstance(x, bytes) or len(x) != dtype.itemsize
        for x in itertools.chain.from_iterable(level)
    ):
        raise ValueError("corrupt buffer, elements do not match dtype")

    # If the caller provided an output array, verify shape compatibility before allocating.
    if isinstance(out, np.ndarray):
        try:
            broadcast_shape = np.broadcast_shapes(tuple(shape), out.shape)
        except ValueError as e:
            raise ValueError("corrupt buffer, shape does not match out") from e
        if broadcast_shape != out.shape:
            raise ValueError("corrupt buffer, shape does not match out")

    return np.empty(shape, dtype=dtype)


class JSON(Codec):
    """Codec to encode data as JSON. Useful for encoding an array of Python objects.

    .. versionchanged:: 0.6
        The encoding format has been changed to include the array shape in the encoded
        data, which ensures that all object arrays can be correctly encoded and decoded.

    Examples
    --------
    >>> import numcodecs
    >>> import numpy as np
    >>> x = np.array(['foo', 'bar', 'baz'], dtype='object')
    >>> codec = numcodecs.JSON()
    >>> codec.decode(codec.encode(x))
    array(['foo', 'bar', 'baz'], dtype=object)

    See Also
    --------
    numcodecs.pickles.Pickle, numcodecs.msgpacks.MsgPack

    """

    codec_id = 'json2'

    def __init__(
        self,
        encoding='utf-8',
        skipkeys=False,
        ensure_ascii=True,
        check_circular=True,
        allow_nan=True,
        sort_keys=True,
        indent=None,
        separators=None,
        strict=True,
    ):
        self._text_encoding = encoding
        if separators is None:
            # ensure separators are explicitly specified, and consistent behaviour across
            # Python versions, and most compact representation if indent is None
            if indent is None:
                separators = ',', ':'
            else:
                separators = ', ', ': '
        separators = tuple(separators)
        self._encoder_config = {
            'skipkeys': skipkeys,
            'ensure_ascii': ensure_ascii,
            'check_circular': check_circular,
            'allow_nan': allow_nan,
            'indent': indent,
            'separators': separators,
            'sort_keys': sort_keys,
        }
        self._encoder = _json.JSONEncoder(**self._encoder_config)
        self._decoder_config = {'strict': strict}
        self._decoder = _json.JSONDecoder(**self._decoder_config)

    def encode(self, buf):
        try:
            buf = np.asarray(buf)
        except ValueError:  # pragma: no cover
            buf = np.asarray(buf, dtype=object)
        items = np.atleast_1d(buf).tolist()
        items.append(buf.dtype.str)
        items.append(buf.shape)
        return self._encoder.encode(items).encode(self._text_encoding)

    def decode(self, buf, out=None):
        items = self._decoder.decode(ensure_text(buf, self._text_encoding))
        dec = _empty_for_items(items, out=out)
        if not items[-1]:
            dec[...] = items[0]
        else:
            dec[:] = items[:-2]
        if out is not None:
            np.copyto(out, dec)
            return out
        else:
            return dec

    def get_config(self):
        config = {'id': self.codec_id, 'encoding': self._text_encoding}
        config.update(self._encoder_config)
        config.update(self._decoder_config)
        return config

    def __repr__(self):
        params = [f'encoding={self._text_encoding!r}']
        for k, v in sorted(self._encoder_config.items()):
            params.append(f'{k}={v!r}')
        for k, v in sorted(self._decoder_config.items()):
            params.append(f'{k}={v!r}')
        classname = type(self).__name__
        params = ', '.join(params)
        return textwrap.fill(
            f'{classname}({params})', width=80, break_long_words=False, subsequent_indent='     '
        )
