# Codec registry

```{eval-rst}
.. automodule:: numcodecs.registry

.. autofunction:: get_codec
.. autofunction:: register_codec
```

## Registering a codec in a separate package

A package that provides a NumCodecs-compatible codec can declare it in the
`numcodecs.codecs` entry point group in its `pyproject.toml`:

```toml
[project.entry-points."numcodecs.codecs"]
example_delta = "example_package.codecs:ExampleDelta"
```

Use the codec's `codec_id` as the entry point name and point it to the codec
class. When the package is installed, NumCodecs discovers its entry point.
The first call to `get_codec` for that ID loads and registers the class,
then builds the codec from the remaining configuration keys. For example,
if `ExampleDelta` accepts a `dtype` argument:

```python
from numcodecs import get_codec

codec = get_codec({"id": "example_delta", "dtype": "i4"})
```

