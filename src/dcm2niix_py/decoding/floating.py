"""Float pixel data cases in readDICOMx, headerDcm2Nii, nii_loadImgXL and nii_byteswap.

Source: console/nii_dicom.cpp, v1.0.20241211, commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. Copyright (c) 2014-2021
Chris Rorden. BSD-3-Clause; see NOTICE.
"""

import numpy as np
from pydicom.dataset import Dataset

from ..exceptions import ConversionError, UnsupportedInputError
from .rle import PMSCT_PRIVATE_PIXEL, PMSCT_RLE1

FLOAT_WIDTHS = {"FloatPixelData": 32, "DoubleFloatPixelData": 64}
DOUBLE_WARNING = "Double-precision DICOM conversion untested: please provide samples to developer"


def pixel_keyword(ds: Dataset) -> str | None:
    if PMSCT_PRIVATE_PIXEL in ds and getattr(ds, "file_meta", {}).get("TransferSyntaxUID") == PMSCT_RLE1:
        return PMSCT_PRIVATE_PIXEL
    if "PixelData" in ds:
        if any(name in ds for name in FLOAT_WIDTHS):
            raise UnsupportedInputError("multiple top-level pixel data elements are unverified")
        return "PixelData"
    keys = [name for name in FLOAT_WIDTHS if name in ds]
    if len(keys) > 1:
        raise UnsupportedInputError(
            "multiple top-level floating pixel data elements are unverified"
        )
    return keys[0] if keys else None


def assemble_float(slices: list[Dataset], key: str) -> np.ndarray:
    from ..nifti.storage import stored_bytes

    rows, columns = int(slices[0].Rows), int(slices[0].Columns)
    width = FLOAT_WIDTHS[key] // 8
    # nii_loadImgCore reads bytes unchanged. Copy integer words to avoid a
    # floating-point assignment quieting signaling NaNs on the host platform.
    data = np.empty((columns, rows, len(slices)), dtype=f"<u{width}")
    for z, ds in enumerate(slices):
        raw = ds[key].value
        if len(raw) != stored_bytes(FLOAT_WIDTHS[key], (rows, columns)):
            raise ConversionError(f"{key} length {len(raw)} differs from declared frame size")
        endian = ">" if str(ds.file_meta.TransferSyntaxUID) == "1.2.840.10008.1.2.2" else "<"
        words = np.frombuffer(raw, dtype=f"{endian}u{width}").reshape(rows, columns)
        data[:, :, z] = words.T
    return data.view(f"<f{width}")
