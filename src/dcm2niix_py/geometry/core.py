"""Scalar ports of the pinned dcm2niix spatial routines.

Upstream: console/nifti1_io_core.cpp (public domain, Robert W. Cox/NIH,
extended by Chris Rorden) and console/nii_dicom.cpp (BSD-3-Clause,
Copyright (c) 2014-2021 Chris Rorden). Commit:
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).

Functions retain upstream float/double boundaries and arithmetic ordering.
See third_party_licenses for full notices. No BLAS, SVD or vectorized algebra
is used in place of the original algorithms.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .._platform import MACOS_ARM64

Matrix = NDArray[np.float32]
f32 = np.float32
# Both the GCC target and the official Clang arm64 slice sum C++ fabs results
# in binary32. The MSC1942 build accumulates these expressions in double.
_FLOAT_FABS = sys.platform == "linux" or MACOS_ARM64


def mat33_determ(matrix: Matrix) -> np.float32:
    """nifti_mat33_determ: double intermediates and float return."""
    a, b, c = (float(v) for v in matrix[0])
    d, e, f = (float(v) for v in matrix[1])
    g, h, i = (float(v) for v in matrix[2])
    return f32(a * e * i - a * h * f - d * b * i + d * h * c + g * b * f - g * e * c)


def mat33_inverse(matrix: Matrix) -> Matrix:
    """nifti_mat33_inverse, including its singular-matrix behavior."""
    a, b, c = (float(v) for v in matrix[0])
    d, e, f = (float(v) for v in matrix[1])
    g, h, i = (float(v) for v in matrix[2])
    det = a * e * i - a * h * f - d * b * i + d * h * c + g * b * f - g * e * c
    if det != 0.0:
        det = 1.0 / det
    return np.array(
        [
            [det * (e * i - h * f), det * (-b * i + h * c), det * (b * f - e * c)],
            [det * (-d * i + g * f), det * (a * i - g * c), det * (-a * f + d * c)],
            [det * (d * h - g * e), det * (-a * h + g * b), det * (a * e - d * b)],
        ],
        dtype=np.float32,
    )


def mat33_mul(left: Matrix, right: Matrix) -> Matrix:
    """nifti_mat33_mul: three f32 products and left-associated sum."""
    result = np.zeros((3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            result[i, j] = (
                left[i, 0] * right[0, j] + left[i, 1] * right[1, j] + left[i, 2] * right[2, j]
            )
    return result


def mat33_rownorm(matrix: Matrix) -> np.float32:
    """nifti_mat33_rownorm with the pinned build's C++ fabs precision."""
    if _FLOAT_FABS:
        return max(abs(row[0]) + abs(row[1]) + abs(row[2]) for row in matrix)
    norms = [f32(abs(float(row[0])) + abs(float(row[1])) + abs(float(row[2]))) for row in matrix]
    return max(norms)


def mat33_colnorm(matrix: Matrix) -> np.float32:
    """nifti_mat33_colnorm."""
    return mat33_rownorm(matrix.T)


def mat33_polar(matrix: Matrix) -> Matrix:
    """nifti_mat33_polar, preserving its iteration and stopping rule."""
    x = matrix.copy()
    difference = f32(1.0)
    k = 0
    gamma = mat33_determ(x)
    while gamma == 0.0:
        gamma = f32(0.00001 * (0.001 + float(mat33_rownorm(x))))
        for i in range(3):
            x[i, i] += gamma
        gamma = mat33_determ(x)
    while True:
        y = mat33_inverse(x)
        if difference > 0.3:
            alpha = f32(math.sqrt(float(mat33_rownorm(x) * mat33_colnorm(x))))
            beta = f32(math.sqrt(float(mat33_rownorm(y) * mat33_colnorm(y))))
            gamma = f32(math.sqrt(float(beta / alpha)))
            inverse_gamma = f32(1.0 / float(gamma))
        else:
            gamma = inverse_gamma = f32(1.0)
        z = np.zeros((3, 3), dtype=np.float32)
        for i in range(3):
            for j in range(3):
                z[i, j] = f32(0.5 * float(gamma * x[i, j] + inverse_gamma * y[j, i]))
        fabs_precision = f32 if _FLOAT_FABS else float
        difference_sum = fabs_precision(abs(z[0, 0] - x[0, 0]))
        for i, j in ((0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
            difference_sum += fabs_precision(abs(z[i, j] - x[i, j]))
        difference = f32(difference_sum)
        k += 1
        if k > 100 or difference < 3.0e-6:
            return z
        x = z


def mat44_to_quatern(matrix: Matrix) -> tuple[np.float32, ...]:
    """nifti_mat44_to_quatern; returns b,c,d,x,y,z,dx,dy,dz,qfac."""
    r = [[float(matrix[i, j]) for j in range(3)] for i in range(3)]
    lengths = []
    for j in range(3):
        length = math.sqrt(r[0][j] * r[0][j] + r[1][j] * r[1][j] + r[2][j] * r[2][j])
        if length == 0.0:
            for i in range(3):
                r[i][j] = 1.0 if i == j else 0.0
            length = 1.0
        lengths.append(f32(length))
        for i in range(3):
            r[i][j] /= length
    p = mat33_polar(np.array(r, dtype=np.float32))
    r11, r12, r13 = (float(v) for v in p[0])
    r21, r22, r23 = (float(v) for v in p[1])
    r31, r32, r33 = (float(v) for v in p[2])
    det = (
        r11 * r22 * r33
        - r11 * r32 * r23
        - r21 * r12 * r33
        + r21 * r32 * r13
        + r31 * r12 * r23
        - r31 * r22 * r13
    )
    qfac = f32(1.0 if det > 0 else -1.0)
    if det <= 0:
        r13, r23, r33 = -r13, -r23, -r33
    a = r11 + r22 + r33 + 1.0
    if a > 0.5:
        a = 0.5 * math.sqrt(a)
        b = 0.25 * (r32 - r23) / a
        c = 0.25 * (r13 - r31) / a
        d = 0.25 * (r21 - r12) / a
    else:
        xd = 1.0 + r11 - (r22 + r33)
        yd = 1.0 + r22 - (r11 + r33)
        zd = 1.0 + r33 - (r11 + r22)
        if xd > 1.0:
            b = 0.5 * math.sqrt(xd)
            c = 0.25 * (r12 + r21) / b
            d = 0.25 * (r13 + r31) / b
            a = 0.25 * (r32 - r23) / b
        elif yd > 1.0:
            c = 0.5 * math.sqrt(yd)
            b = 0.25 * (r12 + r21) / c
            d = 0.25 * (r23 + r32) / c
            a = 0.25 * (r13 - r31) / c
        else:
            d = 0.5 * math.sqrt(zd)
            b = 0.25 * (r13 + r31) / d
            c = 0.25 * (r23 + r32) / d
            a = 0.25 * (r21 - r12) / d
        if a < 0.0:
            b, c, d = -b, -c, -d
    return (
        f32(b),
        f32(c),
        f32(d),
        matrix[0, 3],
        matrix[1, 3],
        matrix[2, 3],
        lengths[0],
        lengths[1],
        lengths[2],
        qfac,
    )


def dicom2mat(
    orientation: Sequence[float], position: Sequence[float], spacing: Sequence[float]
) -> Matrix:
    """nifti_dicom2mat. Public interface uses zero-based DICOM vectors."""
    q = np.zeros((3, 3), dtype=np.float32)
    q[0] = orientation[:3]
    q[1] = orientation[3:]
    for row in range(2):
        val = float(q[row, 0] * q[row, 0] + q[row, 1] * q[row, 1] + q[row, 2] * q[row, 2])
        if val > 0.0:
            normalizer = f32(1.0 / math.sqrt(val))
            for col in range(3):
                q[row, col] *= normalizer
        else:
            q[row] = [1, 0, 0] if row == 0 else [0, 1, 0]
    q[2, 0] = q[0, 1] * q[1, 2] - q[0, 2] * q[1, 1]
    q[2, 1] = q[0, 2] * q[1, 0] - q[0, 0] * q[1, 2]
    q[2, 2] = q[0, 0] * q[1, 1] - q[0, 1] * q[1, 0]
    q = q.T.copy()
    if mat33_determ(q) < 0.0:
        for row in range(3):
            q[row, 2] = -q[row, 2]
    scale = np.zeros((3, 3), dtype=np.float32)
    for i in range(3):
        scale[i, i] = spacing[i]
    q = mat33_mul(q, scale)
    result = np.eye(4, dtype=np.float32)
    result[:3, :3] = q
    result[:3, 3] = position
    return result


def reorder_columns(matrix: Matrix, indices: Sequence[int]) -> Matrix:
    """nifti_mat33_reorder_cols with Python's zero-based column indices."""
    return matrix[:, indices].copy()


def vect44mat44_mul(vector: Sequence[float], matrix: Matrix) -> Matrix:
    """nifti_vect44mat44_mul: f32 accumulator initialized to zero."""
    result = np.zeros(4, dtype=np.float32)
    for i in range(4):
        for j in range(4):
            result[i] += matrix[i, j] * f32(vector[j])
    return result


def verify_slice_dir(
    matrix: Matrix, first: Sequence[float], last: Sequence[float], slices: int,
    *, fallback_position: float | None = None,
) -> int:
    """verify_slice_dir for finite, distinct classic CT image positions.

    Mutates the slice column exactly as the source. Missing-position guesses,
    mosaics and vendor fallbacks are excluded by the caller's input validation.
    """
    if slices < 2:
        return 0
    axis = 0
    if abs(matrix[1, 2]) >= abs(matrix[0, 2]) and abs(matrix[1, 2]) >= abs(matrix[2, 2]):
        axis = 1
    if abs(matrix[2, 2]) >= abs(matrix[0, 2]) and abs(matrix[2, 2]) >= abs(matrix[1, 2]):
        axis = 2
    pos = f32(last[axis])
    if abs(pos - f32(first[axis])) <= np.finfo(np.float32).eps:
        if fallback_position is None:
            raise ValueError("Distinct slice positions are required along the slice axis")
        pos = f32(fallback_position)
    elif np.isnan(pos) and fallback_position is not None:
        pos = f32(fallback_position)
    projected = vect44mat44_mul([0, 0, slices - 1, 1], matrix)[axis]
    if np.isnan(pos):
        # verify_slice_dir falls back to the sum of row x column direction
        # cosines when the final position along the slice axis is absent.
        flip = np.sum(matrix[:3, 2], dtype=np.float32) < 0
    else:
        flip = (pos > matrix[axis, 3]) != (projected > matrix[axis, 3])
    if flip:
        for i in range(4):
            matrix[i, 2] = -matrix[i, 2]
    return -(axis + 1) if flip else axis + 1


def dicom_affine(
    orientation: Sequence[float],
    first: Sequence[float],
    last: Sequence[float],
    spacing: Sequence[float],
    slices: int,
    *,
    fallback_position: float | None = None,
) -> tuple[Matrix, int]:
    """set_nii_header_x, non-mosaic/non-Segami branch."""
    result = dicom2mat(orientation, first, spacing)
    direction = verify_slice_dir(result, first, last, slices, fallback_position=fallback_position)
    for col in range(4):
        for row in range(2):
            result[row, col] = -result[row, col]
    return result, direction


def flip_affine(matrix: Matrix, axis: int, size: int) -> Matrix:
    """Spatial part of nii_flipY / nii_flipZ, including signed-zero behavior."""
    vector = [0, 0, 0, 1]
    vector[axis] = size - 1
    position = vect44mat44_mul(vector, matrix)
    reflection = np.eye(3, dtype=np.float32)
    reflection[axis, axis] = -1
    spatial = mat33_mul(matrix[:3, :3], reflection)
    result = np.eye(4, dtype=np.float32)
    result[:3, :3] = spatial
    result[:3, 3] = position[:3]
    return result
