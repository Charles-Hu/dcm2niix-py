"""Verified world-coordinate diffusion correction and NIfTI sidecars.

Source: console/nii_dicom_batch.cpp::nii_saveDTI and siemensPhilipsCorrectBvecs,
console/nifti1_io_core.cpp::crossProduct, dotProduct and nifti_vect33_norm.
Target 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from pydicom.dataset import Dataset

F32 = np.float32
EPSILON = float(np.finfo(np.float32).eps)


@dataclass
class DiffusionOutput:
    files: dict[str, bytes] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    vectors: list[list[np.float32]] = field(default_factory=list)
    initial_zero_files: dict[str, bytes] = field(default_factory=dict)
    adc_count: int = 0
    volume_order: tuple[int, ...] = ()
    isotropic: bool = False


def _norm(vector: list[np.float32]) -> list[np.float32]:
    length = F32(math.sqrt(float(F32(F32(vector[0] * vector[0] + vector[1] * vector[1])
                                     + F32(vector[2] * vector[2])))))
    if length <= EPSILON:
        return vector.copy()
    return [F32(v / length) for v in vector]


def _dot(left: list[np.float32], right: list[np.float32]) -> np.float32:
    return F32(F32(left[0] * right[0] + right[1] * left[1]) + F32(right[2] * left[2]))


def _select_adc(vectors: list[list[np.float32]], result: DiffusionOutput, mode: str) -> list[list[np.float32]]:
    """nii_saveDTI ADC marking plus reorderVolumes' exact in-place swap order."""
    is_adc = [
        abs(float(v[0])) > EPSILON and all(abs(float(component)) <= EPSILON for component in v[1:])
        for v in vectors
    ]
    count = sum(is_adc)
    if not count:
        return vectors
    total = len(vectors)
    result.isotropic = count == total
    if mode == "ge_dti":
        for vector, marked in zip(vectors, is_adc, strict=True):
            if marked:
                vector[0] = F32(0)
        return vectors
    if total - count < 2:
        if count == 1:
            result.messages.append("Note: this appears to be a b=0+trace DWI; ADC/trace removal has been disabled.")
        else:
            result.warnings.append("Isotropic DWI series, all bvecs are zero (issue 405)")
        return vectors
    result.adc_count = count
    result.messages.append(f"Note: {count} volumes appear to be ADC or trace images that will be removed to allow processing")
    mark_value = F32(max(v[0] for v in vectors) + F32(1))
    order = list(range(total))
    dest = 0
    for i, (v, marked) in enumerate(zip(vectors, is_adc, strict=True)):
        value = mark_value if marked else v[0]
        if F32(float(value) + 0.5 * i / total) < mark_value:
            order[dest] = i
            dest += 1
    # nii_saveDTI overwrites the acquired prefix only. reorderVolumes later
    # swaps in place using inPos, even when an original trailing index repeats.
    if any(b <= a for a, b in zip(order, order[1:])):
        result.messages.append("DTI volumes re-ordered by ascending b-value")
        stored = list(range(total))
        current = stored.copy()
        for out, index in enumerate(order):
            src = current[index]
            if src != out:
                stored[out], stored[src] = stored[src], stored[out]
                current[out] = src
        result.volume_order = tuple(stored)
    return [vectors[index] for index in order[:total - count]]


def gradient_sidecars(first: Dataset, vectors: list[list[np.float32]], *, all_b0: bool,
                      threshold: float, negative_determinant: bool, flip_y: bool, bids: bool,
                      warn_philips_orientation: bool = False,
                      correct_vectors: Callable[[list[list[np.float32]], DiffusionOutput], None] | None = None,
                      allow_single_vector: bool = False, zero_epsilon: float = 0.0001,
                      adc_mode: str | None = None) -> DiffusionOutput:
    """Serialize a private mutable copy of ordered B/XYZ tuples in source precision."""
    result = DiffusionOutput()
    separator = " " if bids else "\t"
    if all_b0:
        zero_line = "".join("0" + separator for _ in vectors) + os.linesep
        result.files = {".bval": zero_line.encode("ascii"), ".bvec": (zero_line * 3).encode("ascii")}
        result.initial_zero_files = result.files.copy()
    if len(vectors) < 2 and not allow_single_vector:
        result.vectors = vectors
        return result
    varies = any(v[0] != vectors[0][0] for v in vectors[1:])
    if min(v[0] for v in vectors) > threshold:
        varies = True
    if any(abs(float(v)) > zero_epsilon for v in vectors[0][1:]):
        varies = True
    if not varies:
        vector_varies = any(v[1:] != vectors[0][1:] for v in vectors[1:])
        if not vector_varies:
            result.vectors = [[F32(0)] * 4 for _ in vectors] if all_b0 else vectors
            return result
        zero_vector = False
        for vector in vectors:
            if all(abs(float(v)) <= zero_epsilon for v in vector[1:]):
                vector[0] = F32(0)
                zero_vector = True
        if zero_vector:
            result.warnings.append("Assuming volumes without gradients are actually B=0")
        else:
            result.warnings.append("No bvec/bval files created. Only one B-value reported for all volumes: "
                                   + format(float(vectors[0][0]), ".6g"))
            return result
    minimum = min(v[0] for v in vectors)
    min_index = next(i for i, v in enumerate(vectors) if v[0] == minimum)
    if minimum > 50:
        result.warnings.append("This diffusion series does not have a B0 (reference) volume")
    if min_index > 0:
        result.messages.append("Note: B0 not the first volume in the series (FSL eddy reference volume is "
                               + str(min_index) + ")")
    if adc_mode is not None:
        vectors = _select_adc(vectors, result, adc_mode)
    if correct_vectors is not None:
        correct_vectors(vectors, result)
        return _serialize_vectors(result, vectors, flip_y, bids)
    read = [F32(v) for v in first.ImageOrientationPatient[:3]]
    phase = [F32(v) for v in first.ImageOrientationPatient[3:]]
    normal = [F32(read[1] * phase[2] - phase[1] * read[2]),
              F32(-read[0] * phase[2] + phase[0] * read[2]),
              F32(read[0] * phase[1] - phase[0] * read[1])]
    read, phase, normal = _norm(read), _norm(phase), _norm(normal)
    patient = str(first.get("PatientPosition", ""))
    if patient[:3].upper() != "HFS":
        result.messages.append(f"Check bvecs: expected Patient Position (0018,5100) to be 'HFS' not '{patient}'")
    for i, vector in enumerate(vectors):
        original = vector[1:]
        length = F32(math.sqrt(float(F32(F32(original[0] * original[0] + original[1] * original[1])
                                         + F32(original[2] * original[2])))))
        if vector[0] <= EPSILON or length <= EPSILON:
            if vector[0] > threshold:
                result.warnings.append(f"Volume {i} appears to be derived image ADC/Isotropic (non-zero b-value with zero vector length)")
            continue
        rotated = _norm([_dot(original, read), _dot(original, phase), _dot(original, normal)])
        vector[1], vector[2], vector[3] = rotated[0], -rotated[1], rotated[2]
        if negative_determinant:
            vector[2] = -vector[2]
        for j in range(4):
            if vector[j] == 0:
                vector[j] = F32(0)
    if negative_determinant:
        result.warnings.append(f"Saving {len(vectors)} DTI gradients. Validate vectors (matrix had a negative determinant).")
    elif warn_philips_orientation:
        result.warnings.append(f"Saving {len(vectors)} DTI gradients. Validate vectors (image slice orientation not reported, e.g. 2001,100B).")
    return _serialize_vectors(result, vectors, flip_y, bids)


def _serialize_vectors(result: DiffusionOutput, vectors: list[list[np.float32]],
                       flip_y: bool, bids: bool) -> DiffusionOutput:
    separator = " " if bids else "\t"
    if not flip_y:
        for vector in vectors:
            for axis in (2, 1):
                if abs(float(vector[axis])) > EPSILON:
                    vector[axis] = -vector[axis]
    def line(component: int) -> str:
        return separator.join(format(float(v[component]), ".6g") for v in vectors) + os.linesep
    result.files[".bval"] = line(0).encode("ascii")
    if not result.isotropic:
        result.files[".bvec"] = "".join(line(axis) for axis in (1, 2, 3)).encode("ascii")
    result.vectors = vectors
    return result
