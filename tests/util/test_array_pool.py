from __future__ import annotations

import numpy as np

from dxtbx import flumpy
from dxtbx.util.array_pool import ArrayPool


def test_array_pool_reuses_only_unused_arrays():
    pool = ArrayPool(max_arrays=4)
    a = pool.empty((10, 10), np.int32)
    flex_a = flumpy.from_numpy(a)
    a_id = id(a)
    del a
    # in use through the flex array: a new array
    b = pool.empty((10, 10), np.int32)
    assert id(b) != a_id
    del flex_a
    # unused now: reused, also when requests of another type come in between
    raw = pool.empty((100,), np.uint16)
    c = pool.empty((10, 10), np.int32)
    assert id(c) == a_id
    del raw
    raw2 = pool.empty((100,), np.uint16)
    assert raw2.dtype == np.uint16 and raw2.shape == (100,)


def test_array_pool_bounded():
    pool = ArrayPool(max_arrays=2)
    held = [pool.empty((4,), np.float64) for _ in range(5)]
    assert len(pool._arrays) == 2
    del held
    # full of unused arrays of another shape: one is replaced
    x = pool.empty((3,), np.float64)
    assert len(pool._arrays) == 2 and any(y is x for y in pool._arrays)
    pool.clear()
    assert not pool._arrays
