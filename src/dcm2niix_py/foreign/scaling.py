"""removeSclSlopeInter, console/nii_dicom_batch.cpp at 98ecd0bec9a1dfab.

Copyright 2014–2021 Chris Rorden, BSD-3-Clause. Used before foreign image output.
"""

import math

import nibabel as nib
import numpy as np


def bake_integer_scaling(header: nib.Nifti1Header, voxels: np.ndarray) -> None:
    datatype = int(header["datatype"])
    if datatype not in (4, 512):
        return
    slope, intercept = np.float32(header["scl_slope"]), np.float32(header["scl_inter"])
    eps = float(np.finfo(np.float32).eps)
    if abs(float(slope) - 1) <= eps and abs(float(intercept)) <= eps:
        return
    if abs(math.fmod(slope, 1)) > eps or abs(math.fmod(intercept, 1)) > eps:
        return
    low, high = (-32768, 32767) if datatype == 4 else (0, 65535)
    for endpoint in (voxels.min(), voxels.max()):
        if not low <= np.float32(endpoint * slope + intercept) <= high:
            return
    for ix in np.ndindex(voxels.shape):
        value = float(voxels[ix] * slope + intercept)
        voxels[ix] = math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)
    header["scl_slope"], header["scl_inter"] = 1, 0
