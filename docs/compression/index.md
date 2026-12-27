# Compression codecs

A few kilobytes of compressed data can decode to hundreds of megabytes. When reading data from
untrusted sources, limit the size of the output that `Zstd`, `LZ4` and `Blosc` may produce:

```{eval-rst}
.. autodata:: numcodecs.limits.MAX_DECOMPRESS_BYTES
    :no-value:
```

```{toctree}
:maxdepth: 2

blosc
bz2
gzip
lzma
lz4
pcodec
zfpy
zlib
zstd
```
