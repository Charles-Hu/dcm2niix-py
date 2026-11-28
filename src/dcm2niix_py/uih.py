"""United Imaging classic MR branches from readDICOMv and nii_SaveBIDSX.

Source dcm2niix commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause, see NOTICE.
"""

import math
import re
from collections.abc import Sequence

import numpy as np
from pydicom.dataset import Dataset

from .dicom.numeric import multi_doubles
from .diffusion import DiffusionOutput, gradient_sidecars
from .exceptions import UnsupportedInputError

# Source switch has six scalar UIH callbacks in group 0065. Verified remaining
# scalar elements in the uMR 770 exports fall through the source switch.
PRIVATE_TAGS = {0x00611002, 0x00614001, 0x00614002} | {
    0x00651000 + offset for offset in (
        0x00, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x09, 0x0A, 0x0D, 0x0F, 0x11,
        0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x21, 0x23, 0x25, 0x29, 0x2B, 0x2C,
        0x2D, 0x2E, 0x2F, 0x31, 0x32, 0x33, 0x36, 0x37, 0x38, 0x39, 0x40, 0x41,
        0x50, 0x51, 0x58,
    )
}


def text(ds: Dataset, tag: int) -> str:
    if tag not in ds:
        return ""
    value = ds[tag].value
    if isinstance(value, bytes):
        return value.decode("latin-1").rstrip("\x00 ")
    return str(value)


def validate(ds: Dataset) -> None:
    if getattr(ds, "_dcm2niix_uih_grid", 0):
        return
    acquisition = str(ds.get("MRAcquisitionType", ""))
    if acquisition != "2D" and not (acquisition == "3D" and "gre_fsp" in str(ds.get("SequenceName", ""))):
        raise UnsupportedInputError("UIH acquisition requires verified structural or grid geometry")
    if 0x00651051 in ds or 0x00651050 in ds:
        raise UnsupportedInputError("UIH VFRAME callbacks require mosaic geometry")


def prepare_grid(ds: Dataset) -> None:
    """Apply public callbacks nested in the private VFRAME sequence in wire order."""
    if 0x00651050 not in ds or ds.__dict__.get("_dcm2niix_uih_grid"):
        return
    n = int(float(text(ds, 0x00651050)))
    if n < 2 or n > 1023 or 0x00651051 not in ds or ds[0x00651051].VR != "SQ":
        raise UnsupportedInputError("UIH grid requires 2..1023 explicit VFRAME items")
    items = ds[0x00651051].value
    cols = math.ceil(math.sqrt(n))
    if (str(ds.get("MRAcquisitionType")) != "2D" or len(items) != n or int(ds.Columns) % cols
            or int(ds.Rows) % math.ceil(n / cols)):
        raise UnsupportedInputError("inconsistent UIH grid dimensions or number of slices")
    permitted = {0x00080022, 0x0008002A, 0x00080032, 0x00189073, 0x00200032, 0x00201041,
                 0x0065100F, 0x00651015, 0x00651029}
    if any("ImagePositionPatient" not in item or any(int(tag) not in permitted for tag in item.keys())
           for item in items):
        raise UnsupportedInputError("unverified UIH VFRAME callback")
    ds._dcm2niix_uih_grid = n
    ds._dcm2niix_uih_last = items[-1]
    times = [float(ds.AcquisitionTime)] if ds.get("AcquisitionTime") else []
    times.extend(float(item.AcquisitionTime) for item in items if item.get("AcquisitionTime"))
    if times and len(times) != n:
        raise UnsupportedInputError("inconsistent UIH VFRAME acquisition times")
    ds._dcm2niix_uih_times = times
    if "ImagePositionPatient" not in ds:
        ds.ImagePositionPatient = items[0].ImagePositionPatient
    for item in items:
        for key in ("AcquisitionDate", "AcquisitionTime", "AcquisitionDateTime", "AcquisitionDuration"):
            if key in item:
                setattr(ds, key, item[key].value)


def grid_shape(ds: Dataset) -> tuple[int, int, int]:
    n = ds._dcm2niix_uih_grid
    cols = math.ceil(math.sqrt(n))
    return int(ds.Columns) // cols, int(ds.Rows) // math.ceil(n / cols), n


def _numbers(ds: Dataset, tag: int, count: int) -> list[np.float32]:
    if tag not in ds:
        return [np.float32(0)] * count
    return multi_doubles(ds, tag, count)


def diffusion_vector(ds: Dataset) -> list[np.float32]:
    return _numbers(ds, 0x00651009, 1) + _numbers(ds, 0x00651037, 3)


def ordered_interleaved_dwi(slices: Sequence[Dataset], spatial: int, volumes: int) -> list[Dataset] | None:
    """Identify volumes by acquisition number and the repeated physical grid."""
    from .dicom.grouping import interslice_distance_signed
    from .dicom.layout import TOLERANCE, acquisition_difference, same_position

    groups: dict[int, list[Dataset]] = {}
    for ds in slices:
        if ds.get("AcquisitionNumber") is None or 0x00651037 not in ds:
            return None
        groups.setdefault(int(ds.AcquisitionNumber), []).append(ds)
    if len(groups) != volumes or any(len(group) != spatial for group in groups.values()):
        return None
    ordered = [groups[number] for number in sorted(groups)]
    first = ordered[0]
    if any(same_position(ds, other) for index, ds in enumerate(first) for other in first[:index]):
        return None
    step = interslice_distance_signed(first[0], first[1])
    if not step or any(abs(interslice_distance_signed(a, b) - step) > TOLERANCE
                       for a, b in zip(first, first[1:])):
        return None
    for group in ordered:
        if not all(same_position(ds, base) for ds, base in zip(group, first)):
            return None
        if any(diffusion_vector(ds) != diffusion_vector(group[0]) for ds in group[1:]):
            return None
    for earlier, later in zip(ordered, ordered[1:]):
        if any(not a.get("AcquisitionTime") or not b.get("AcquisitionTime") or
               acquisition_difference(a, b) <= 0 for a, b in zip(earlier, later)):
            return None
    return [ds for group in ordered for ds in group]


def diffusion_sidecars(slices: Sequence[Dataset], flip_y: bool, bids: bool) -> DiffusionOutput:
    if not any(0x00651037 in s for s in slices):
        return DiffusionOutput()
    vectors = [diffusion_vector(ds) for ds in slices]

    def correct(vectors: list[list[np.float32]], result: DiffusionOutput) -> None:
        for v in vectors:
            v[2] = -v[2]
            for axis in range(4):
                if v[axis] == 0:
                    v[axis] = np.float32(0)

    return gradient_sidecars(slices[0], vectors, all_b0=False, threshold=50,
                             negative_determinant=False, flip_y=flip_y, bids=bids, correct_vectors=correct)


def acceleration(ds: Dataset) -> float:
    match = re.search(r":([0-9.]+)", text(ds, 0x0065100D))
    if match:
        number = re.match(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", match[1])
        if number:
            return float(np.float32(number[0]))
    return 0.0


def polarity(ds: Dataset) -> int:
    value = text(ds, 0x00651058)
    return {"0": 1, "1": 0}.get(value, -1)
