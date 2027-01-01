from __future__ import annotations

import h5py
import hdf5plugin
import numpy as np
import pytest

from dxtbx.format import _bslz4_direct


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32])
def test_read_image_matches_h5py(tmp_path, dtype):
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 50, size=(3, 37, 53)).astype(dtype)
    frames[:, 5, :] = np.iinfo(dtype).max
    with h5py.File(tmp_path / "d.h5", "w") as f:
        f.create_dataset(
            "data",
            data=frames,
            chunks=(1, 37, 53),
            **hdf5plugin.Bitshuffle(cname="lz4"),
        )
        f.create_dataset("plain", data=frames, chunks=(1, 37, 53))
        f.create_dataset("zstd", data=frames, **hdf5plugin.Bitshuffle(cname="zstd"))
    with h5py.File(tmp_path / "d.h5") as f:
        for i in range(3):
            image = _bslz4_direct.read_image(f["data"], i)
            assert image is not None and image.dtype == dtype
            np.testing.assert_array_equal(image, f["data"][i])
            fresh = _bslz4_direct.read_image(f["data"], i, fresh=True)
            np.testing.assert_array_equal(fresh, frames[i])
        # other layouts are left to h5py
        assert _bslz4_direct.read_image(f["plain"], 0) is None
        assert _bslz4_direct.read_image(f["zstd"], 0) is None
