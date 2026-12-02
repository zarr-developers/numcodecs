# MsgPack

The MsgPack codec requires the optional `msgpack` dependency. If
`from numcodecs import MsgPack` raises an import error because this dependency is
missing, install the MsgPack extra:

```sh
python -m pip install "numcodecs[msgpack]"
```

```{eval-rst}
.. automodule:: numcodecs.msgpacks

.. autoclass:: MsgPack

    .. autoattribute:: codec_id
    .. automethod:: encode
    .. automethod:: decode
    .. automethod:: get_config
    .. automethod:: from_config
```
