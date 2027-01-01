"""exp48: read a whole-image bitshuffle/LZ4 HDF5 chunk without the HDF5 filter
pipeline.

h5py reading a bitshuffle/LZ4 chunk decompresses it into a newly allocated
buffer each time (36 MB for an Eiger 16M frame, all page faults) and then
copies it out. Here the compressed chunk is read with read_direct_chunk and
decompressed with the bitshuffle library from hdf5plugin into a reused
per-thread buffer: 9S04 frames 23.6 -> 13.5 ms. Any other layout returns None
so the caller reads through h5py as before.
"""

from __future__ import annotations

import ctypes
import os
import struct
import threading

import numpy as np

from dxtbx.util.array_pool import ArrayPool

BSHUF_FILTER_ID = 32008
_local = threading.local()

# The arrays of read_image(fresh=True)
_pool = ArrayPool(int(os.environ.get("DXTBX_BSLZ4_POOL", 64)))


def pooled_empty(shape, dtype) -> np.ndarray:
    """An array from the pool of read_image(fresh=True), for a converted image"""
    return _pool.empty(shape, dtype)


def release_pool() -> None:
    """Free the arrays of read_image(fresh=True) that are not in use"""
    _pool.clear()


_lib = None
_lib_failed = False


def _decompress_function():
    global _lib, _lib_failed
    if _lib is None and not _lib_failed:
        try:
            import hdf5plugin

            lib = ctypes.CDLL(os.path.join(hdf5plugin.PLUGIN_PATH, "libh5bshuf.so"))
            fn = lib.bshuf_decompress_lz4
            fn.restype = ctypes.c_int64
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
            ]
            _lib = fn
        except (ImportError, OSError, AttributeError):
            _lib_failed = True
    return _lib


def _is_whole_image_bslz4(dataset) -> bool:
    key = dataset.id.id
    cache = getattr(_local, "layouts", None)
    if cache is None:
        cache = _local.layouts = {}
    if key not in cache:
        ok = False
        try:
            if (
                dataset.ndim == 3
                and dataset.chunks == (1,) + dataset.shape[1:]
                and dataset.dtype in (np.uint16, np.uint32, np.int32)
            ):
                plist = dataset.id.get_create_plist()
                if plist.get_nfilters() == 1:
                    filter_id, _, cd_values, _ = plist.get_filter(0)
                    # cd_values[4] == 2: LZ4 compression after the bitshuffle
                    ok = (
                        filter_id == BSHUF_FILTER_ID
                        and len(cd_values) > 4
                        and cd_values[4] == 2
                    )
        except Exception:
            ok = False
        cache[key] = ok
    return cache[key]


def read_image(dataset, index: int, fresh: bool = False) -> np.ndarray | None:
    """Decompress image index of dataset into a reused buffer (valid until the
    next call from this thread), or an array no one else refers to if fresh,
    or return None if not applicable."""
    fn = _decompress_function()
    if fn is None or not _is_whole_image_bslz4(dataset):
        return None
    try:
        filter_mask, chunk = dataset.id.read_direct_chunk((index, 0, 0))
    except Exception:
        return None
    if filter_mask != 0 or len(chunk) < 12:
        return None
    shape = dataset.shape[1:]
    dtype = dataset.dtype
    nbytes, block_bytes = struct.unpack(">QI", chunk[:12])
    elem = dtype.itemsize
    if nbytes != shape[0] * shape[1] * elem or block_bytes % elem:
        return None
    if fresh:
        buf = _pool.empty(shape, dtype)
    else:
        buf = getattr(_local, "buffer", None)
        if buf is None or buf.shape != shape or buf.dtype != dtype:
            buf = _local.buffer = np.empty(shape, dtype)
    if fn(chunk[12:], buf.ctypes.data, nbytes // elem, elem, block_bytes // elem) < 0:
        return None
    return buf
