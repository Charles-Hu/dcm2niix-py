"""Scalar port of dcm2niix's orthogonal 3D axis permutation/reflection.

Source: console/nii_ortho.cpp::matDotMul33, matMul33, getOrthoResidual,
getBestOrient, isMat44Canonical, setOrientVec, setMat44Vec, sFormMat,
mat2sForm, orthoOffsetArray, reOrientImg, reOrient, getDistance, xyz2mm,
minCornerFlip, nii_setOrtho; console/nifti1_io_core.cpp::nifti_quatern_to_mat44.
Commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt. NIfTI math carries the original public-domain
notice in third_party_licenses/nifti-public-domain.txt. No interpolation is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import nibabel as nib
import numpy as np
from numpy.typing import NDArray

from ..exceptions import UnsupportedInputError
from .core import mat44_to_quatern

F32 = np.float32
Matrix = NDArray[np.float32]


def sform_matrix(header: nib.Nifti1Header) -> Matrix:
    result = np.eye(4, dtype=np.float32)
    for i, key in enumerate(("srow_x", "srow_y", "srow_z")):
        result[i, :] = header[key]
    return result


def quaternion_matrix(header: nib.Nifti1Header) -> Matrix:
    """nifti_quatern_to_mat44: double arithmetic and float matrix stores."""
    b, c, d = (float(header[key]) for key in ("quatern_b", "quatern_c", "quatern_d"))
    a = 1.0 - (b * b + c * c + d * d)
    if a < 1e-7:
        a = 1.0 / math.sqrt(b * b + c * c + d * d)
        b, c, d = b * a, c * a, d * a
        a = 0.0
    else:
        a = math.sqrt(a)
    dx, dy, dz = (float(v) if v > 0 else 1.0 for v in header["pixdim"][1:4])
    if header["pixdim"][0] < 0:
        dz = -dz
    result = np.eye(4, dtype=np.float32)
    result[:3, :3] = [
        [(a * a + b * b - c * c - d * d) * dx, 2.0 * (b * c - a * d) * dy,
         2.0 * (b * d + a * c) * dz],
        [2.0 * (b * c + a * d) * dx, (a * a + c * c - b * b - d * d) * dy,
         2.0 * (c * d - a * b) * dz],
        [2.0 * (b * d - a * c) * dx, 2.0 * (c * d + a * b) * dy,
         (a * a + d * d - c * c - b * b) * dz],
    ]
    result[:3, 3] = [header[key] for key in ("qoffset_x", "qoffset_y", "qoffset_z")]
    return result


def is_canonical(matrix: Matrix) -> bool:
    for i in range(3):
        for j in range(3):
            if (i == j and matrix[i, j] <= 0) or (i != j and matrix[i, j] != 0):
                return False
    return True


def xyz_to_mm(matrix: Matrix, vector: Sequence[float]) -> Matrix:
    xyz = np.asarray(vector, dtype=np.float32)
    result = np.zeros(3, dtype=np.float32)
    for i in range(3):
        result[i] = F32(F32(F32(matrix[i, 0] * xyz[0]) + F32(matrix[i, 1] * xyz[1]))
                        + F32(matrix[i, 2] * xyz[2])) + matrix[i, 3]
    return result


def distance(left: Matrix, right: Matrix) -> np.float32:
    # Subtraction is float; C++ pow(float,int) promotes to double, as does sqrt.
    differences = [float(F32(left[i] - right[i])) for i in range(3)]
    return F32(math.sqrt(math.pow(differences[0], 2) + math.pow(differences[1], 2)
                         + math.pow(differences[2], 2)))


def minimum_corner(matrix: Matrix, shape: Sequence[int]) -> tuple[Matrix, tuple[int, ...]]:
    corners, flips = [], []
    for i in range(8):
        flip = tuple(-1 if i & (1 << axis) else 1 for axis in range(3))
        point = [shape[axis] - 1 if flip[axis] < 1 else 0 for axis in range(3)]
        flips.append(flip)
        corners.append(xyz_to_mm(matrix, point))
    minimum = corners[0].copy()
    for i in range(1, 8):
        for j in range(3):
            if corners[i][j] < minimum[j]:
                minimum[j] = corners[i][j]
    best_distance, best_index = distance(corners[0], minimum), 0
    for i in range(1, 8):
        new_distance = distance(corners[i], minimum)
        if new_distance < best_distance:
            best_distance, best_index = new_distance, i
    return corners[best_index], flips[best_index]


def orthogonal_residual(original: Matrix, transform: Matrix) -> np.float32:
    result = F32(0)
    for i in range(3):
        for j in range(3):
            result = F32(result + F32(original[i, j] * transform[j, i]))
    return result


def best_orientation(matrix: Matrix, flips: Sequence[int]) -> Matrix:
    best = F32(0)
    result = None
    for permutation in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        candidate = np.zeros((3, 3), dtype=np.float32)
        for i in range(3):
            candidate[i, permutation[i]] = flips[i]
        value = orthogonal_residual(matrix, candidate)
        if value > best:
            best, result = value, candidate
    if result is None:
        raise UnsupportedInputError("degenerate 3D transform has no source orthogonal orientation")
    return result


def orientation_vector(matrix: Matrix) -> tuple[int, ...]:
    result = [0, 0, 0]
    for i in range(3):
        for j in range(3):
            if matrix[i, j] > 0:
                result[j] = i + 1
            if matrix[i, j] < 0:
                result[j] = -(i + 1)
    return tuple(result)


def matrix_multiply(left: Matrix, right: Matrix) -> Matrix:
    """nii_ortho matMul33 starts the sum at +0, unlike nifti_mat33_mul."""
    result = np.zeros((3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                result[j, i] = F32(result[j, i] + F32(left[j, k] * right[k, i]))
    return result


def offset_array(dimension: int, step: int) -> list[int]:
    first = 0 if step > 0 else -step * (dimension - 1)
    return [first + i * step for i in range(dimension)]


def reorient_voxels(voxels: NDArray[Any], vector: Sequence[int]) -> NDArray[Any]:
    """reOrientImg lookup-table traversal; supports one spatial volume."""
    if voxels.ndim != 3 or sorted(abs(v) for v in vector) != [1, 2, 3]:
        raise ValueError("orthogonal reorientation requires XYZ data and a signed permutation")
    shape = tuple(voxels.shape[abs(v) - 1] for v in vector)
    increments = (1, voxels.shape[0], voxels.shape[0] * voxels.shape[1])
    steps = [increments[abs(v) - 1] * (1 if v > 0 else -1) for v in vector]
    lookups = [offset_array(shape[i], steps[i]) for i in range(3)]
    source = voxels.ravel(order="F")
    output = np.empty(shape, dtype=voxels.dtype, order="F")
    for z in range(shape[2]):
        for y in range(shape[1]):
            for x in range(shape[0]):
                output[x, y, z] = source[lookups[0][x] + lookups[1][y] + lookups[2][z]]
    return output


def set_ortho(voxels: NDArray[Any], header: nib.Nifti1Header) -> NDArray[Any]:
    """nii_setOrtho: mutate header and return faithfully reordered voxels.

    Caller applies any Z flip first and makes this mutually exclusive with its
    ordinary Y flip. Input is one admitted classic grayscale spatial volume.
    """
    shape = tuple(int(v) for v in header["dim"][1:4])
    if min(shape) < 1:
        return voxels
    if int(header["sform_code"]) == 0 and int(header["qform_code"]) != 0:
        matrix = quaternion_matrix(header)
        for i, key in enumerate(("srow_x", "srow_y", "srow_z")):
            header[key] = matrix[i, :]
        header["sform_code"] = header["qform_code"]
    if int(header["sform_code"]) == 0:
        return voxels
    matrix = sform_matrix(header)
    if is_canonical(matrix):
        return voxels
    minimum, flips = minimum_corner(matrix, shape)
    orientation = best_orientation(matrix, flips)
    vector = orientation_vector(orientation)
    if vector == (1, 2, 3) or int(header["bitpix"]) == 24:
        return voxels
    output = reorient_voxels(voxels, vector)
    pixel_sizes = [header["pixdim"][abs(v)] for v in vector]
    header["dim"][1:4] = output.shape
    header["pixdim"][1:4] = pixel_sizes
    new_matrix = np.eye(4, dtype=np.float32)
    new_matrix[:3, :3] = matrix_multiply(matrix[:3, :3], orientation)
    new_matrix[:3, 3] = minimum
    for i, key in enumerate(("srow_x", "srow_y", "srow_z")):
        header[key] = new_matrix[i, :]
    header["qform_code"] = header["sform_code"]
    quaternion = mat44_to_quatern(new_matrix)
    for name, value in zip(("quatern_b", "quatern_c", "quatern_d", "qoffset_x", "qoffset_y", "qoffset_z"),
                           quaternion[:6], strict=True):
        header[name] = value
    header["pixdim"][0] = quaternion[-1]
    return output
