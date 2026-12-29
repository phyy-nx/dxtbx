from __future__ import annotations

import os
import re
from importlib.metadata import metadata

import h5py
import numpy as np
import nxmx

from scitbx.array_family import flex

import dxtbx.ext
from dxtbx import flumpy
from dxtbx.format.FormatNXmx import FormatNXmx
from dxtbx.nexus import _dataset_as_flex, get_detector_module_slices

author_email = metadata("dxtbx")["Author-Email"]

DATA_FILE_RE = re.compile(r"data_\d{6}")

# Starting with known Eiger2 module sizes
KNOWN_MODULE_SLOW_FAST_DIMS = {
    (4362, 4148),
    (3262, 3108),
    (2162, 2068),
    (1062, 1028),
    (512, 4148),
    (512, 2068),
    (512, 1028),
}
# Now include known Eiger1 module sizes
KNOWN_MODULE_SLOW_FAST_DIMS.update(
    {
        (514, 1030),
        (1065, 1030),
        (2167, 2070),
        (3269, 3110),
        (4371, 4150),
        (2180, 2073),
    }
)

KNOWN_MODULE_FAST_SLOW_DIMS = {shape[::-1] for shape in KNOWN_MODULE_SLOW_FAST_DIMS}


class FormatNXmxEigerFilewriter(FormatNXmx):
    _cached_file_handle = None

    @staticmethod
    def understand(image_file):
        with h5py.File(image_file) as handle:
            if "/entry/instrument/detector/detectorSpecific/eiger_fw_version" in handle:
                return True
        return False

    def __init__(self, image_file, **kwargs):
        """Initialise the image structure from the given file."""
        super().__init__(image_file, **kwargs)

    def _start(self):
        super()._start()
        try:
            # This is (currently) a DECTRIS-specific non-standard item that
            # we will use in preference to bit_depth_readout (see below)
            self._bit_depth_image = int(
                self._cached_file_handle["/entry/instrument/detector/bit_depth_image"][
                    ()
                ]
            )
        except KeyError:
            self._bit_depth_image = None
        # number of images in each data_nnnnnn dataset, filled in by get_raw_data
        self._data_file_sizes = {}

    def _get_nxmx(self, fh: h5py.File):
        nxmx_obj = nxmx.NXmx(fh)
        nxentry = nxmx_obj.entries[0]

        nxdetector = nxentry.instruments[0].detectors[0]
        if nxdetector.underload_value is None:
            nxdetector.underload_value = 0

        # Some firmware versions had the detector dimensions swapped. The correct way
        # is the number of pixels along the slow axis first, then the fast axis. Here
        # swap any that look like they are (fast, slow) instead.
        for module in nxdetector.modules:
            if (tuple(module.data_size)) in KNOWN_MODULE_FAST_SLOW_DIMS:
                module.data_size = module.data_size[::-1]

        # Fail if we find an unknown Eiger module size
        try:
            assert tuple(module.data_size) in KNOWN_MODULE_SLOW_FAST_DIMS
        except AssertionError:
            raise ValueError(
                f"Unknown Eiger module size: {module.data_size}, please report to {author_email}"
            )

        return nxmx_obj

    def get_raw_data(self, index):
        nxmx_obj = self._get_nxmx(self._cached_file_handle)
        nxdata = nxmx_obj.entries[0].data[0]
        nxdetector = nxmx_obj.entries[0].instruments[0].detectors[0]

        # Prefer bit_depth_image over bit_depth_readout since the former
        # actually corresponds to the bit depth of the images as stored on
        # disk. See also:
        #   https://www.dectris.com/support/downloads/header-docs/nexus/
        bit_depth = self._bit_depth_image or self._bit_depth_readout
        raw_data = get_raw_data(
            nxdata, nxdetector, index, bit_depth, self._data_file_sizes
        )

        remapped = isinstance(raw_data, _TopRemapped)
        raw_data = tuple(raw_data)
        if bit_depth and not remapped:
            # if 32 bit then it is a signed int, I think if 8, 16 then it is
            # unsigned with the highest two values assigned as masking values
            if bit_depth == 32:
                top = 2**31
            else:
                top = 2**bit_depth
            for data in raw_data:
                # Usually no pixel is at the top of the range
                if flex.max(data) >= top - 2:
                    d1d = data.as_1d()
                    d1d.set_selected(d1d == top - 1, -1)
                    d1d.set_selected(d1d == top - 2, -2)
        return raw_data


def get_raw_data(
    nxdata: nxmx.NXdata,
    nxdetector: nxmx.NXdetector,
    index: int,
    bit_depth: int | None = None,
    data_file_sizes: dict[str, int] | None = None,
) -> tuple[flex.float | flex.double | flex.int, ...]:
    """Return the raw data for an NXdetector.

    This will be a tuple of flex.float, flex.double or flex.int arrays, of length equal
    to the number of modules. The result is intended to be compatible with the
    get_raw_data() method of dxtbx format classes.

    Specialized version for files written by the DECTRIS EIGER filewriter, which don't
    write a virtual dataset, and instead we have to manually identify the correct
    data_nnnnnn sub-dataset for a given index.

    data_file_sizes maps data_nnnnnn dataset names to their number of images, for
    the datasets opened so far. It is filled in as datasets are opened, so passing
    the same dict to later calls means each call opens only the dataset that holds
    the requested image. Datasets after that one are never opened, so their data
    files need not exist.
    """
    if data_file_sizes is None:
        data_file_sizes = {}
    for key in sorted(k for k in nxdata if DATA_FILE_RE.match(k)):
        data = None
        if key not in data_file_sizes:
            data = nxdata[key]
            data_file_sizes[key] = data.shape[0]
        if index < data_file_sizes[key]:
            if data is None:
                data = nxdata[key]
            break
        index -= data_file_sizes[key]
    else:
        raise IndexError(f"Out of range index for raw data {index}")
    fast = _read_whole_image_fast(data, index, nxdetector, bit_depth)
    if fast is not None:
        return fast
    all_data = []
    sliced_outer = data[index]
    for module_slices in get_detector_module_slices(nxdetector):
        data_as_flex = _dataset_as_flex(
            sliced_outer, tuple(module_slices), bit_depth=bit_depth
        )
        all_data.append(data_as_flex)
    return tuple(all_data)


class _TopRemapped(tuple):
    """exp48: image modules whose top two values are already mapped to -1/-2"""


def _read_whole_image_fast(data, index, nxdetector, bit_depth):
    """exp48: single-module uint16 images in whole-image bitshuffle/LZ4 chunks:
    decompress directly (dxtbx.format._bslz4_direct) and convert to int32 with
    the top two values mapped to -1/-2 in one place. Returns None otherwise."""
    if os.environ.get("DXTBX_NO_DIRECT_CHUNK"):
        return None
    slices = list(get_detector_module_slices(nxdetector))
    if len(slices) != 1 or bit_depth not in (None, 16):
        return None
    shape = data.shape[1:]
    if tuple(slices[0]) != tuple(slice(0, n, 1) for n in shape):
        return None
    if data.dtype != np.uint16:
        return None
    from dxtbx.format import _bslz4_direct

    raw = _bslz4_direct.read_image(data, index)
    if raw is None:
        return None
    # one pass in C++; for 16 bit, top - 1 -> -1 and top - 2 -> -2 (as the
    # caller would do afterwards)
    out = dxtbx.ext.uint16_as_flex_int(
        raw,
        shape[0],
        shape[1],
        bit_depth == 16,
        out=flumpy.from_numpy(_bslz4_direct.pooled_empty(shape, np.int32)),
    )
    if bit_depth == 16:
        return _TopRemapped((out,))
    return (out,)
