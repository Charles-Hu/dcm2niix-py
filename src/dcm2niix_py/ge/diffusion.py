"""Classic GE private diffusion vectors and gradient-cycling metadata.

Ports console/nii_dicom.cpp::readDICOMv, set_bValGE,
set_diffusion_directionGE and console/nii_dicom_batch.cpp::nii_saveDTI,
geCorrectBvecs, nii_SaveBIDSX at commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydicom.dataset import Dataset

from ..dicom.classic_diffusion import collect
from ..dicom.layout import same_position
from ..diffusion import EPSILON, F32, DiffusionOutput, gradient_sidecars
from ..exceptions import UnsupportedInputError
from ..geometry.core import dicom_affine
from .private import binary_value, decimal_value
from .protocol import epi_version, internal_name


def is_diffusion(ds: Dataset) -> bool:
    return epi_version(ds) == 2 or internal_name(ds) == "EPI2"


def rounded(ds: Dataset, tag: int) -> int:
    value = decimal_value(ds, tag)
    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


def direction_count(ds: Dataset) -> int:
    count = rounded(ds, 0x001910E0)
    image_type = int(binary_value(ds, 0x00431030, "h"))
    series_type = int(binary_value(ds, 0x0021105A, "i"))
    if image_type > 0 and image_type not in (14, 16):
        count = 0
    if series_type > 0 and series_type != 16:
        count = 0
    return count


def cycling(ds: Dataset) -> tuple[int, int]:
    """Return source cycling code and tensor-file number; OFF=0 is omitted in JSON."""
    model = str(ds.get("ManufacturerModelName", ""))
    tensor, mode = rounded(ds, 0x001910B2), rounded(ds, 0x001910B3)
    derating = decimal_value(ds, 0x001910B6)
    if any(value in model for value in ("Premier", "UHP", "7.0T")):
        if (("Premier" in model and abs(float(F32(F32(derating) - F32(0.72)))) <= 0.0001)
                or (any(value in model for value in ("UHP", "7.0T")) and 0.5 <= derating <= 1)):
            return 100, tensor
        if mode in (2, 3):
            return mode, tensor or mode
        return 1, tensor
    return 0, tensor


class OverriddenCycling(str):
    """A GE mode preceded by a second JSON member with the same name in the reference."""


def metadata(ds: Dataset, override: int = -1) -> dict:
    if not is_diffusion(ds):
        return {}
    values: dict = {}
    count = direction_count(ds)
    if count > 0:
        values["NumberOfDiffusionDirectionGE"] = count
    t2 = rounded(ds, 0x001910DF)
    if t2 > 0:
        values["NumberOfDiffusionT2GE"] = t2
    mode, tensor = cycling(ds)
    if tensor > 0:
        values["TensorFileNumberGE"] = tensor
    if override >= 0:
        mode = override
        values["DiffGradientCyclingGE"] = "OVERRIDE"
    if mode > 0:
        label = {1: "ALLTR", 2: "2TR", 3: "3TR", 100: "SPOFF"}[mode]
        values["DiffGradientCyclingGE"] = OverriddenCycling(label) if override >= 0 else label
    return values


def gradient(ds: Dataset) -> list[np.float32]:
    return collect(ds, vendor="GE").gradient


def validate_diffusion(ds: Dataset) -> None:
    if not is_diffusion(ds):
        return
    if str(ds.get("MRAcquisitionType", "")) != "2D" or "EP" not in str(ds.get("ScanningSequence", "")):
        raise UnsupportedInputError("GE diffusion currently requires classic 2D EPI")
    if 0x00431039 not in ds:
        raise UnsupportedInputError("GE diffusion requires the private b-value field")
    vector = gradient(ds)
    if any(not math.isfinite(float(v)) for v in vector) or vector[0] < 0:
        raise UnsupportedInputError("nonfinite or negative GE diffusion encoding")


def correct_ge(vectors: list[list[np.float32]], result: DiffusionOutput, *,
               first: Dataset, axis: int) -> None:
    if str(first.get("PatientPosition", ""))[:3].upper() != "HFS":
        result.warnings.append("Limited validation for non-HFS (Head first supine) GE DTI: confirm gradient vector transformation")
    phase = str(first.get("InPlanePhaseEncodingDirection", ""))[:1].upper()
    col = phase == "C"
    if not col and phase != "R":
        result.warnings.append("Unable to determine DTI gradients, 0018,1312 should be either R or C")
        return
    if axis != 3:
        result.warnings.append("Limited validation for non-Axial DTI: confirm gradient vector transformation.")
    flips = {1: (1, 1, 0), 2: (0, 1, 1), 3: (0, 0, 1)}.get(axis, (0, 0, 1))
    if axis not in (1, 2, 3):
        result.messages.append("Impossible GE slice orientation!")
    if not col:
        from ..dicom.reader import protocol_name

        result.messages.append(f"Saving {len(vectors)} DTI gradients. GE Reorienting {protocol_name(first)} : please validate. "
                               f"isCol=0 sliceDir={axis} flp={flips[0]} {flips[1]} {flips[2]}")
        result.warnings.append("Reorienting for ROW phase-encoding untested.")
    scaled = False
    for vector in vectors:
        length = F32(math.sqrt(float(F32(F32(vector[1] * vector[1] + vector[2] * vector[2])
                                         + F32(vector[3] * vector[3])))))
        if vector[0] <= EPSILON or length <= EPSILON:
            vector[1:] = [F32(0)] * 3
            continue
        if 0.03 < float(length) < 0.97:
            temporary = F32(vector[0] * F32(length * length))
            bvalue = F32(5 if 0 < temporary < 5 else math.trunc(float(F32(F32(temporary + F32(2.5)) / F32(5)))) * 5)
            scale = F32(0) if bvalue == 0 else F32(math.sqrt(float(F32(vector[0] / bvalue))))
            if not scaled:
                result.messages.append(f"GE BVal scaling (e.g. {float(vector[0]):g} -> {float(bvalue):g} s/mm^2)")
                scaled = True
            vector[0] = bvalue
            for i in (1, 2, 3):
                vector[i] = F32(vector[i] * scale)
        if not col:
            vector[1], vector[2] = vector[2], -vector[1]
        for i in range(3):
            if flips[i]:
                vector[i + 1] = -vector[i + 1]
        vector[2] = -vector[2]
    for vector in vectors:
        for i in (1, 2, 3):
            vector[i] = -vector[i]
            if abs(float(vector[i])) <= EPSILON:
                vector[i] = F32(0)


def diffusion_sidecars(slices: Sequence[Dataset], spatial: int, *, flip_y: bool = True,
                       bids: bool = True) -> DiffusionOutput:
    if not slices or not is_diffusion(slices[0]):
        return DiffusionOutput()
    first = slices[0]
    samples = [gradient(ds) for ds in slices]
    vectors = [v for ds, v in zip(slices, samples, strict=True) if same_position(first, ds)]
    if not vectors or len(vectors) * spatial != len(slices):
        raise UnsupportedInputError("GE diffusion does not match the spatial volume layout")
    all_b0 = len(slices) == 1 or all(abs(float(vector[0])) <= EPSILON for vector in samples)
    spacing = [float(first.PixelSpacing[1]), float(first.PixelSpacing[0]), float(first.get("SpacingBetweenSlices", 1))]
    _, axis = dicom_affine(first.ImageOrientationPatient, first.ImagePositionPatient,
                           slices[spatial - 1].ImagePositionPatient, spacing, spatial)
    world = collect(first, vendor="GE").public_vector
    return gradient_sidecars(first, vectors, all_b0=all_b0, threshold=6,
                             negative_determinant=False, flip_y=flip_y, bids=bids,
                             correct_vectors=None if world else lambda v, r: correct_ge(v, r, first=first, axis=abs(axis)),
                             allow_single_vector=len(slices) > 1, zero_epsilon=0.0001,
                             adc_mode="ge_adc" if direction_count(first) == 0 else "ge_dti")
