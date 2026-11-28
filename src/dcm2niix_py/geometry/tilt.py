"""Scalar classic-CT ports of dcm2niix's gantry angle and tilt correction.

Source: console/nii_dicom_batch.cpp::computeGantryTiltPrecise, vec3Length,
vec3maxMag, makePositive, adjustOriginForNegativeTilt, nii_saveNII3Dtilt,
nii_saveNII3DtiltFloat32, saveDcm2NiiCore. Commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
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
from pydicom.dataset import Dataset

from ..exceptions import UnsupportedInputError
from .ortho import quaternion_matrix

f32 = np.float32
EPSILON = np.finfo(np.float32).eps


def gantry_tilt(ds: Dataset) -> np.float32:
    return f32(getattr(ds, "_dcm2niix_gantry_tilt", ds.get("GantryDetectorTilt", 0)))


def cross(left: Sequence[np.float32], right: Sequence[np.float32]) -> list[np.float32]:
    return [
        f32(left[1] * right[2] - right[1] * left[2]),
        f32(-left[0] * right[2] + right[0] * left[2]),
        f32(left[0] * right[1] - right[0] * left[1]),
    ]


def length(vector: Sequence[np.float32]) -> np.float32:
    return f32(
        math.sqrt(
            float(f32(f32(vector[0] * vector[0] + vector[1] * vector[1]) + vector[2] * vector[2]))
        )
    )


def maximum_magnitude(vector: Sequence[np.float32]) -> np.float32:
    maximum = vector[0]
    for value in vector[1:]:
        if abs(float(value)) > abs(float(maximum)):
            maximum = value
    return maximum


def positive(vector: list[np.float32]) -> list[np.float32]:
    return vector if maximum_magnitude(vector) >= 0 else [f32(-value) for value in vector]


def compute_gantry_tilt(
    first: Dataset, last: Dataset, messages: list[str] | None = None, *, verbosity: int = 1
) -> np.float32:
    """computeGantryTiltPrecise, including its vector report on an invalid acos."""
    if getattr(first, "_dcm2niix_missing_position", False):
        return f32(0)
    vector = [
        f32(f32(b) - f32(a)) for a, b in zip(first.ImagePositionPatient, last.ImagePositionPatient)
    ]
    distance = length(vector)
    if abs(float(distance)) <= EPSILON or np.isnan(vector[0]):
        return f32(0)
    vector = positive(vector)
    read = [f32(v) for v in first.ImageOrientationPatient[:3]]
    phase = [f32(v) for v in first.ImageOrientationPatient[3:]]
    perpendicular = positive(cross(read, phase))
    normal_length = length(perpendicular)
    if abs(float(normal_length)) <= EPSILON:
        return f32(0)
    dot = f32(
        f32(perpendicular[0] * vector[0] + vector[1] * perpendicular[1])
        + vector[2] * perpendicular[2]
    )
    cosine = f32(dot / f32(distance * normal_length))
    # isSameFloatGE returns false on NaN, allowing the diagnostic path below.
    if abs(float(f32(cosine - f32(1)))) <= 0.0001:
        return f32(0)
    if abs(float(cosine)) <= 1:
        result = f32(math.acos(float(cosine)) * (180.0 / math.pi))
    else:
        with np.errstate(invalid="ignore"):
            result = f32(np.arccos(float(cosine)))
    if abs(float(result)) <= 0.0001:
        return f32(0)
    if maximum_magnitude(cross(vector, perpendicular)) > 0:
        result = f32(-result)
    if messages is not None and (verbosity or np.isnan(result)):
        messages.append("Gantry Tilt Parameters (see issue 253)")
        for label, values in (("Read", read), ("Phase", phase), ("CrossReadPhase", perpendicular), ("Slice", vector)):
            messages.append(f" {label} =[" + " ".join(f"{float(v):g}" for v in values) + "]")
    return result


def prepare_tilt(series: Any, verbosity: int = 0) -> bool:
    """saveDcm2NiiCore estimates only the initial first slice before repair."""
    from ..dicom.grouping import is_xray
    from ..dicom.reader import manufacturer

    first = series[0]
    declared = gantry_tilt(first)
    if len(series) < 2 or not (first.Modality == "CT" or is_xray(first) or declared > 0):
        return True
    angle = compute_gantry_tilt(first, series[-1], series.messages, verbosity=verbosity)
    first._dcm2niix_gantry_tilt = angle
    if angle == 0:
        return True
    estimate = f"{float(angle):g}"
    if np.isnan(angle) and np.signbit(angle):
        estimate = "-nan(ind)" if sys.platform == "win32" else "-nan"
    series.messages.append(
        f"Gantry Tilt based on 0018,1120 {float(declared):g}, estimated from slice vector {estimate}"
    )
    if np.isnan(angle):
        return False
    identity = {
        "Siemens": 1,
        "GE": 2,
        "Philips": 3,
        "Toshiba": 4,
        "UIH": 5,
        "Bruker": 6,
        "Hitachi": 7,
        "Canon": 8,
        "Mediso": 9,
        "MRSolutions": 10,
        "Hyperfine": 11,
    }.get(manufacturer(first), 0)
    series.warnings.append(
        f"Note these images have gantry tilt of {float(angle):g} degrees (manufacturer ID = {identity})"
    )
    return True


def original_tilt_header(header: nib.Nifti1Header, angle: float) -> nib.Nifti1Header:
    """saveDcm2NiiCore modifies only the original's sform before saving."""
    output = header.copy()
    if abs(float(f32(angle))) > 0.0001:
        radians = f32(float(f32(angle)) * math.pi / 180.0)
        cosine = f32(math.cos(float(radians)))
        if abs(float(cosine)) > 0.0001:
            output["srow_y"][2] = 0
            output["srow_z"][2] = output["pixdim"][3]
    return output


@dataclass
class TiltResult:
    header: nib.Nifti1Header
    voxels: NDArray[Any]
    write_companion: bool = False
    messages: tuple[str, ...] = ()


def adjust_negative_origin(header: nib.Nifti1Header, padding: int) -> None:
    shift = f32(padding)
    if header["sform_code"] > 0:
        for axis, name in enumerate(("srow_x", "srow_y", "srow_z")):
            header[name][3] = f32(header[name][3] - f32(shift * header["srow_y"][axis]))
    if header["qform_code"] > 0:
        matrix = quaternion_matrix(header)
        for axis, name in enumerate(("qoffset_x", "qoffset_y", "qoffset_z")):
            header[name] = f32(header[name] - f32(shift * matrix[1, axis]))


def correct_tilt(
    header: nib.Nifti1Header,
    voxels: NDArray[Any],
    angle: float,
    first: Dataset,
    distances: Sequence[float] | None = None,
) -> TiltResult:
    """Source linear row interpolation, C rounding, and padding-neighbor rule."""
    if angle == 0 or int(header["dim"][0]) != 3 or voxels.shape[2] < 3:
        return TiltResult(header, voxels)
    if int(header["datatype"]) not in (4, 16):
        return TiltResult(
            header,
            voxels,
            messages=(
                "Only able to correct gantry tilt for 16-bit integer data with at least 3 slices.",
            ),
        )
    tangent = f32(math.tan(float(f32(angle)) / (180 / math.pi)) / float(header["pixdim"][2]))
    maximum = f32(abs(float(f32(f32(voxels.shape[2] - 1) * header["pixdim"][3]))))
    if distances is not None:
        maximum = f32(abs(float(f32(distances[-1]))))
    padding = math.ceil(abs(float(f32(tangent * maximum))))
    corrected = header.copy()
    corrected["dim"][2] += padding
    if int(corrected["dim"][2]) < 1:
        raise UnsupportedInputError("tilt-corrected rows exceed NIfTI-1 limits")
    if tangent < 0:
        adjust_negative_origin(corrected, padding)
    # readDICOMx also reads Float Pixel Padding Value (0028,0122), which
    # follows the integer form in tag order. NaN is the source's absent flag.
    padding_tag = first.get("FloatPixelPaddingValue", first.get("PixelPaddingValue"))
    has_padding = padding_tag is not None and not math.isnan(float(padding_tag))
    if has_padding:
        padding_value = f32(padding_tag)
        if voxels.dtype.kind == "i":
            padding_value = f32(
                math.floor(float(padding_value) + 0.5)
                if padding_value >= 0
                else math.ceil(float(padding_value) - 0.5)
            )
    else:
        padding_value = voxels[0, 0, 0]
        for sample in voxels.ravel(order="F"):
            if sample < padding_value:
                padding_value = sample
    output = np.full(
        (voxels.shape[0], voxels.shape[1] + padding, voxels.shape[2]),
        padding_value,
        dtype=voxels.dtype,
        order="F",
    )
    for z in range(voxels.shape[2]):
        distance = f32(f32(z) * header["pixdim"][3]) if distances is None else f32(distances[z])
        if tangent < 0:
            distance = f32(distance - maximum)
        offset = f32(tangent * distance)
        high_weight = f32(math.ceil(float(offset)) - float(offset))
        low_weight = f32(f32(1) - high_weight)
        for y in range(output.shape[1]):
            row = f32(f32(y) - offset)
            if row < 0 or row >= voxels.shape[1]:
                continue
            lower = math.floor(float(row))
            upper = min(lower + 1, voxels.shape[1] - 1)
            for x in range(voxels.shape[0]):
                low, high = f32(voxels[x, lower, z]), f32(voxels[x, upper, z])
                if has_padding and (low == padding_value or high == padding_value):
                    output[x, y, z] = high if high_weight >= 0.5 else low
                else:
                    value = f32(f32(low * low_weight) + f32(high * high_weight))
                    # C round preserves negative zero, NaNs and infinities
                    # when the destination itself is floating point.
                    rounded = np.floor(abs(float(value)) + 0.5)
                    output[x, y, z] = np.copysign(rounded, value)
    if distances is None:
        corrected["dim"][4:8] = 0
    return TiltResult(
        corrected,
        output,
        distances is None,
        ("Gantry Tilt Correction is new: please validate conversions",),
    )
