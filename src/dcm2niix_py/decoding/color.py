"""Native RGB24 branch of headerDcm2Nii, nii_rgb2planar and nii_planar2rgb.

Source: console/nii_dicom.cpp and console/nii_dicom_batch.cpp (saveDcm2NiiCore)
at 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

import numpy as np
from pydicom.dataset import Dataset

from ..exceptions import ConversionError, UnsupportedInputError
from .charls_openjpeg import JPEG_LS
from .jpeg_baseline import JPEG_BASELINE, baseline_file_tail
from .jpeg_color import decode_jpeg_color
from .jpeg_lossless import JPEG_LOSSLESS, decode_jpeg_lossless
from .jpeg_ls import decode_jpeg_ls
from .rle import RLE_LOSSLESS, decode_rle

RGB24 = np.dtype([("R", "u1"), ("G", "u1"), ("B", "u1")])


def assemble_rgb(slices: list[Dataset]) -> np.ndarray:
    """Represent each RGB triplet as one NIfTI voxel through spatial flips."""
    first = slices[0]
    rows, columns = int(first.Rows), int(first.Columns)
    count = rows * columns
    output = np.empty((columns, rows, len(slices)), dtype=RGB24)
    for z, ds in enumerate(slices):
        if (int(ds.BitsAllocated), int(ds.SamplesPerPixel)) != (8, 3):
            raise UnsupportedInputError("only native three-channel eight-bit data is supported")
        syntax = str(ds.file_meta.TransferSyntaxUID)
        planar = int(ds.get("PlanarConfiguration", 0))
        if planar not in (0, 1):
            raise UnsupportedInputError("unverified PlanarConfiguration for RGB")
        payload = bytes(ds.PixelData)
        if syntax == RLE_LOSSLESS:
            # nii_loadImgRLE emits triplets; nii_loadImgXL then still passes
            # the DICOM PlanarConfiguration to nii_rgb2planar.
            payload = decode_rle(payload, count, 8, samples=3)
        elif syntax == JPEG_BASELINE:
            payload = decode_jpeg_color(payload, rows, columns, tail=baseline_file_tail(ds))
        elif syntax in JPEG_LS:
            rgb_bits = None
            stored = int(ds.get("BitsStored", 0))
            # clear_dicom_data defaults to packed RGB. In reduced-precision
            # streams the JPEG-LS scans themselves determine the channel layout.
            if planar == 0 and ds.PhotometricInterpretation == "RGB" and (
                stored in range(2, 8) or "PlanarConfiguration" in ds
            ):
                rgb_bits = stored
            payload = decode_jpeg_ls(
                payload, rows, columns, 8, 3, rgb_bits_stored=rgb_bits,
            )
        elif syntax in JPEG_LOSSLESS:
            # decode_JPEG_SOF_0XC3 emits three consecutive planes, and
            # nii_loadImgXL bypasses nii_rgb2planar for this syntax.
            payload = decode_jpeg_lossless(payload, rows, columns, 8, samples=3)
            planar = 1
        elif syntax not in ("1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2"):
            raise UnsupportedInputError("unverified transfer syntax for color data")
        expected = 3 * count
        if len(payload) != expected and not (expected % 2 and len(payload) == expected + 1):
            raise ConversionError(f"color payload length {len(payload)} != expected {expected}")
        for y in range(rows):
            for x in range(columns):
                index = y * columns + x
                if planar:
                    rgb = (payload[index], payload[count + index], payload[2 * count + index])
                else:
                    offset = 3 * index
                    rgb = (payload[offset], payload[offset + 1], payload[offset + 2])
                output[x, y, z] = rgb
    return output
