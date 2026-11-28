"""Canon/Toshiba classic diffusion from pinned readDICOMv and nii_saveDTI.

Source console/nii_dicom.cpp::readDICOMv, _update_tvd, dcmMultiFloat and
console/nii_dicom_batch.cpp::saveDcm2NiiCore, nii_saveDTI, geCorrectBvecs,
siemensPhilipsCorrectBvecs at 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
The pinned build does not define swizzleCanon.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np
from pydicom.dataset import Dataset

from ..dicom.classic_diffusion import collect
from ..dicom.layout import same_position
from ..diffusion import EPSILON, DiffusionOutput, gradient_sidecars
from ..exceptions import UnsupportedInputError
from ..ge.diffusion import correct_ge
from ..geometry.core import dicom_affine

F32 = np.float32
CLASSIC_MR = "1.2.840.10008.5.1.4.1.1.4"


def _flagged(ds: Dataset) -> bool:
    image_type = "_".join(str(v) for v in ds.get("ImageType", []))
    return "_DIFFUSION_" in image_type or "DIFFUSION" in str(ds.get("AcquisitionContrast", ""))


def is_classic_canon_dwi(ds: Dataset) -> bool:
    return (str(ds.get("SOPClassUID", "")) == CLASSIC_MR
            and str(ds.get("Manufacturer", ""))[:2].upper() in ("CA", "TO")
            and (_flagged(ds) or "DiffusionBValue" in ds or "MRDiffusionSequence" in ds or "EP" in str(ds.get("ScanningSequence", ""))))


def _comment_vector(ds: Dataset) -> list[np.float32] | None:
    comments = str(ds.get("ImageComments", ""))
    if "b=" not in comments:
        return None
    bvalue = collect(ds, vendor="Canon").last_b
    if not np.isfinite(bvalue):
        raise UnsupportedInputError("nonfinite Canon diffusion b value")
    if bvalue <= 0:
        return None
    marker = f"b={math.floor(float(bvalue) + 0.5)}("
    if marker not in comments:
        return None
    # readDICOMv advances by marker length from the string start, even when
    # strstr found the marker later. Retain that source offset.
    tail = comments[len(marker):]
    text = "".join(c if c in "0123456789.-" else " " for c in tail)
    values: list[np.float32] = []
    start, ready = 0, False
    for i in range(len(text) + 1):
        char = text[i] if i < len(text) else "\0"
        if char.isdigit():
            ready = True
        if ready and (i == len(text) or char == " "):
            if len(values) < 3:
                match = re.match(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", text[start:i])
                values.append(F32(float(match[1])) if match else F32(0))
                ready = False
            start = i + 1
    if len(values) != 3:
        raise UnsupportedInputError("short Canon comment vector leaves source coordinates undefined")
    return [values[1], values[0], values[2]]


def effective_manufacturer(ds: Dataset) -> str | None:
    if (str(ds.get("SOPClassUID", "")) == CLASSIC_MR
            and str(ds.get("Manufacturer", ""))[:2].upper() in ("CA", "TO")
            and _comment_vector(ds) is not None):
        return "Canon"
    return None


def gradient(ds: Dataset) -> tuple[bool, list[np.float32], bool]:
    """Return source presence, b/XYZ and the public world-coordinate flag."""
    records = collect(ds, vendor="Canon")
    values = records.gradient
    rescued = _comment_vector(ds)
    if rescued is not None:
        values = [values[0], *rescued]
    return bool(records.last_b >= 0), values, records.public_vector


def validate_canon_dwi(ds: Dataset) -> None:
    if str(ds.get("MRAcquisitionType", "")) != "2D":
        raise UnsupportedInputError("Canon classic diffusion requires verified 2D acquisition")
    if "EP" not in str(ds.get("ScanningSequence", "")) and not str(ds.get("EchoPlanarPulseSequence", "")).startswith("Y"):
        raise UnsupportedInputError("Canon classic non-EPI diffusion is not yet verified")
    gradient(ds)


def canon_diffusion_sidecars(slices: Sequence[Dataset], spatial: int, *,
                             flip_y: bool = True, bids: bool = True) -> DiffusionOutput:
    first = slices[0]
    samples = [gradient(ds) for ds in slices]
    vectors = [sample[1] for ds, sample in zip(slices, samples, strict=True) if same_position(first, ds)]
    if not vectors or len(vectors) * spatial != len(slices):
        raise UnsupportedInputError("Canon diffusion does not match the spatial volume layout")
    embedded = collect(first, vendor="Canon").vectors
    if len(embedded) > 1:
        vectors = embedded
    has_vectors = samples[0][0]
    if not has_vectors and len(vectors) > 1 and any(sample[0] for sample in samples[1:]):
        has_vectors = True  # saveDcm2NiiCore omitted-first-B0 rescue.
    all_b0 = _flagged(first) and len(embedded) <= 1 and (len(slices) == 1 or all(abs(float(s[1][0])) <= EPSILON for s in samples))
    if not has_vectors and not all_b0:
        return DiffusionOutput()
    callback = None
    vendor = effective_manufacturer(first) or ("Canon" if str(first.Manufacturer)[:2].upper() == "CA" else "Toshiba")
    if vendor == "Canon" and not samples[0][2]:
        spacing = [float(first.PixelSpacing[1]), float(first.PixelSpacing[0]), float(first.get("SpacingBetweenSlices", 1))]
        _, axis = dicom_affine(first.ImageOrientationPatient, first.ImagePositionPatient,
                               slices[spatial - 1].ImagePositionPatient, spacing, spatial)
        def correct(v, r):
            return correct_ge(v, r, first=first, axis=abs(axis))

        callback = correct
    return gradient_sidecars(first, vectors, all_b0=all_b0, threshold=6,
                             negative_determinant=False, flip_y=flip_y, bids=bids,
                             correct_vectors=callback, allow_single_vector=len(slices) > 1,
                             zero_epsilon=0.0001)
