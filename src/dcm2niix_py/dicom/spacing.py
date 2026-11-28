"""readDICOMx's single-axis voxel-size repair.

Source: console/nii_dicom.cpp::readDICOMx, lines 6339 and 7867–7874,
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014–2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

import numpy as np
from pydicom.dataset import Dataset


def repair_pixel_spacing(ds: Dataset, messages: list[str]) -> None:
    """Apply the two strict FLT_EPSILON comparisons after DS-to-float reads.

    Missing/malformed spacing and two unusable axes stay with the admission
    checks. This does not replace the source's separate slice-thickness repair.
    """
    spacing = ds.get("PixelSpacing")
    if spacing is None or not hasattr(spacing, "__len__") or len(spacing) != 2:
        return
    row, column = (np.float32(value) for value in spacing)
    epsilon = np.finfo(np.float32).eps
    if column > epsilon and row < epsilon:
        row = column
    elif row > epsilon and column < epsilon:
        column = row
    else:
        return
    ds.PixelSpacing = [float(row), float(column)]
    messages.append("Please check voxel size")
