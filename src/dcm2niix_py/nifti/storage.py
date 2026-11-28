"""nii_SliceBytes, nii_ImgBytes and nii_flipImgY/Z, console/nii_dicom.cpp.

dcm2niix 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55, BSD-3-Clause.
"""

import math

import numpy as np


def stored_bytes(bitpix: int, dimensions) -> int:
    return (int(bitpix) // 8) * math.prod(int(n) for n in dimensions if n > 1)


def flip_image(voxels: np.ndarray, axis: int) -> np.ndarray:
    """Reverse rows or slices within each volume, retaining all higher dimensions."""
    return np.flip(voxels, axis=axis)
