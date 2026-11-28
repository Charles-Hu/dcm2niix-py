"""Source-faithful optional 3D neck cropping, retaining full output separately.

Port of console/nii_dicom_batch.cpp::smooth1D and nii_saveCrop at
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt. Output writing/return-code propagation belongs
to the caller. Source failure is possible after the original image was saved.
"""

from __future__ import annotations

import math
from typing import Any

import nibabel as nib
import numpy as np
from numpy.typing import NDArray

from .core import mat44_to_quatern
from .ortho import sform_matrix


def smooth_1d(values: list[float]) -> list[float]:
    """smooth1D leaves endpoints unchanged and uses a copy of original data."""
    result = values.copy()
    if len(values) < 3:
        return result
    fraction = 0.25
    for i in range(1, len(values) - 1):
        result[i] = values[i - 1] * fraction + values[i] * fraction * 2 + values[i + 1] * fraction
    return result


def crop_volume(voxels: NDArray[Any], header: nib.Nifti1Header,
                messages: list[str] | None = None) -> tuple[nib.Nifti1Header, NDArray[Any]] | None:
    """nii_saveCrop result, or None for its EXIT_FAILURE branch.

    Call after source orthogonal reorientation. Success adds a `_Crop` NIfTI
    companion (`_Crop_1` for this single-volume branch), with no copied JSON;
    the original output remains. Input header
    and voxels are never modified. BIDS-only skips this routine upstream.
    """
    messages = messages if messages is not None else []
    plane = int(header["dim"][1]) * int(header["dim"][2])
    slices = int(header["dim"][3])
    spacing = float(header["pixdim"][3])
    if plane < 1 or abs(spacing) < 0.001 or int(header["dim"][0]) != 3 or slices < 128:
        return None
    if int(header["datatype"]) not in (4, 512):
        messages.append("Only able to crop 16-bit volumes.")
        return None
    sums = [0.0] * slices
    maximum = 0.0
    data = voxels.ravel(order="F")
    for i in range(slices - 1, -1, -1):
        start = i * plane
        for j in range(plane):
            sums[i] += float(data[start + j])
        if sums[i] > maximum:
            maximum = sums[i]
    if maximum <= 0:
        return None
    sums = smooth_1d(sums)
    for i in range(slices):
        sums[i] /= maximum
    threshold = float(np.float32(0.09))
    dorsal = slices - 1
    while dorsal >= 1:
        if sums[dorsal - 1] > threshold:
            break
        dorsal -= 1
    if dorsal <= 1:
        return None
    ratio = 169.0 / spacing
    rounded = math.floor(ratio + 0.5) if ratio >= 0 else math.ceil(ratio - 0.5)
    ventral = max(0, dorsal - rounded)
    messages.append(f" Cropping from slice {ventral} to {dorsal} (of {slices})")
    result = header.copy()
    result["dim"][3] = dorsal - ventral + 1
    # nii_saveCrop delegates to nii_saveNII3D, which clears dimensions 4..7.
    result["dim"][4:8] = 0
    for name in ("srow_x", "srow_y", "srow_z"):
        result[name][3] = np.float32(result[name][3] + np.float32(header[name][2] * np.float32(ventral)))
    quaternion = mat44_to_quatern(sform_matrix(result))
    for name, value in zip(("quatern_b", "quatern_c", "quatern_d", "qoffset_x", "qoffset_y", "qoffset_z"),
                           quaternion[:6], strict=True):
        result[name] = value
    result["pixdim"][0] = quaternion[-1]
    return result, voxels[:, :, ventral:dorsal + 1].copy(order="F")
