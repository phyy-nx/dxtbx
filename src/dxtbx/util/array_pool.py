"""
Reuse of large numpy arrays once nothing refers to them any more. A new array
of an image costs a page fault per page (and the kernel's zeroing of it) on
first touch, which dominates reading images on a busy machine. Wrap a pooled
array with flumpy.from_numpy to use it as a flex array: the flex array (and
any C++ copy of it) holds a reference to the numpy array, so it is not reused
while it is in use.
"""

from __future__ import annotations

import sys
import threading

import numpy as np


class ArrayPool:
    """Arrays handed out by empty(), reused once no one else refers to them"""

    def __init__(self, max_arrays: int = 64):
        self._lock = threading.Lock()
        self._arrays: list[np.ndarray] = []
        self._max = max_arrays

    def empty(self, shape, dtype) -> np.ndarray:
        """An array of shape and dtype that no one else refers to (with
        undefined contents)"""
        shape = tuple(shape)
        dtype = np.dtype(dtype)
        with self._lock:
            arrays = self._arrays
            unused = None
            for i in range(len(arrays)):
                array = arrays[i]
                # The references: arrays, array and getrefcount's argument
                if sys.getrefcount(array) == 3:
                    if array.shape == shape and array.dtype == dtype:
                        return array
                    unused = i
            array = None
            if len(arrays) >= self._max and unused is not None:
                # make room: forget an unused array of another shape or type
                del arrays[unused]
            array = np.empty(shape, dtype)
            if len(arrays) < self._max:
                arrays.append(array)
            return array

    def clear(self) -> None:
        """Forget the arrays (those in use stay valid)"""
        with self._lock:
            self._arrays.clear()
