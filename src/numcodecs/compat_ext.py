def ensure_contiguous_memoryview(obj):
    """Return a contiguous view without copying the exported buffer."""
    view = obj if isinstance(obj, memoryview) else memoryview(obj)
    if not view.contiguous:
        raise BufferError("Expected contiguous memory")
    return view
