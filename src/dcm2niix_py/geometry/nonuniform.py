"""Source port of nii_saveNII3Deq's scalar/RGB unequal-spacing correction.

Source: console/nii_dicom_batch.cpp, commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
Scalar operations retain the source float assignments and C round semantics.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import nibabel as nib
import numpy as np
from numpy.typing import NDArray

f32 = np.float32


def _round_float(value: np.float32) -> np.float32:
    """C round: ties away from zero, preserving signed zero and nonfinite bits."""
    if not np.isfinite(value):
        return value
    return f32(math.copysign(math.floor(abs(float(value)) + 0.5), float(value)))


@dataclass
class EqualizationResult:
    """The source may fail after saving the original image and metadata."""

    header: nib.Nifti1Header | None = None
    voxels: NDArray[Any] | None = None
    exit_code: int = 0
    messages: tuple[str, ...] = ()


def equalize_slice_spacing(
    header: nib.Nifti1Header, voxels: NDArray[Any], distances: Sequence[float]
) -> EqualizationResult:
    """Produce `_Eq` after the original volume's range and spatial flips.

    Deliberately preserve the source's FLOAT32 rounding and srow_z-only scale.
    A nonzero return represents the upstream post-write failure, not an input
    rejection; callers must retain already-generated original outputs.
    """
    slices = int(header["dim"][3])
    if (
        int(header["dim"][1]) * int(header["dim"][2]) < 1
        or int(header["dim"][0]) != 3
        or slices < 3
    ):
        return EqualizationResult(exit_code=1)
    if int(header["datatype"]) not in (2, 4, 16, 128):
        return EqualizationResult(
            exit_code=1,
            messages=(
                "Only able to make equidistant slices from 8,16,24-bit integer or 32-bit float image data.",
            ),
        )
    mm = [f32(value) for value in distances]
    minimum = f32(mm[1] - mm[0])
    for index in range(1, slices):
        interval = f32(mm[index] - mm[index - 1])
        if interval < minimum and abs(float(interval)) > np.finfo(np.float32).eps:
            minimum = interval
    if minimum <= 0:
        return EqualizationResult(
            exit_code=1,
            messages=(
                "Unable to equalize slice distances: slice order not consistently ascending:",
                "dx=[0" + "".join(f" {float(mm[index - 1]):g}" for index in range(1, slices)) + "]",
                " Recompiling with '-DmyInstanceNumberOrderIsNotSpatial' might help.",
            ),
        )
    count = math.ceil((float(mm[-1]) - 0.5 * float(f32(mm[-1] - mm[-2]))) / float(minimum))
    if count > slices * 2:
        count = slices * 2
        minimum = f32(mm[-1] / f32(count - 1))
    if count < 3:
        return EqualizationResult(exit_code=1)
    corrected = header.copy()
    corrected["dim"][3] = count
    # The companion is saved through nii_saveNII3D, even for a single volume.
    corrected["dim"][4:8] = 0
    corrected["pixdim"][3] = minimum
    original_spacing = f32(header["pixdim"][3])
    if original_spacing != 0 and original_spacing != minimum:
        scale = f32(minimum / original_spacing)
        for axis in range(3):
            corrected["srow_z"][axis] = f32(header["srow_z"][axis] * scale)
    output = np.empty((*voxels.shape[:2], count), dtype=voxels.dtype, order="F")
    for target in range(count):
        position = f32(f32(target) * minimum)
        upper = 0
        while upper < slices - 1 and mm[upper] < position:
            upper += 1
        lower = max(0, upper - 1)
        high, low = mm[upper], mm[lower]
        if high == low or position > high:
            output[:, :, target] = voxels[:, :, upper]
            continue
        high_weight = f32(f32(position - low) / f32(high - low))
        low_weight = f32(1.0 - float(high_weight))
        # The RGB branch runs the same unsigned-byte interpolation over all
        # three channels. Structured voxels retain their individual byte order.
        channels = ("R", "G", "B") if int(header["datatype"]) == 128 else (None,)
        with np.errstate(invalid="ignore", over="ignore"):
            for channel in channels:
                source = voxels if channel is None else voxels[channel]
                destination = output if channel is None else output[channel]
                for y in range(voxels.shape[1]):
                    for x in range(voxels.shape[0]):
                        low_term = f32(f32(source[x, y, lower]) * low_weight)
                        high_term = f32(f32(source[x, y, upper]) * high_weight)
                        value = f32(low_term + high_term)
                        # The pinned MSC1942 Windows binary retains the upper
                        # product's payload when both addends are NaN. NumPy's
                        # scalar addition retains the lower payload. C++ does
                        # not specify which payload to propagate; keep this
                        # measured build behavior separate from finite math.
                        if sys.platform == "win32" and np.isnan(low_term) and np.isnan(high_term):
                            value = high_term
                        destination[x, y, target] = _round_float(value)
    return EqualizationResult(corrected, output)
