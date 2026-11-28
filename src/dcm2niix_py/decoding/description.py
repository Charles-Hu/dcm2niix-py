"""Image Pixel defaults and bounded reads from console/nii_dicom.cpp.

Source functions clear_dicom_data, readDICOMx and nii_loadImgCore, dcm2niix
v1.0.20241211, 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. BSD-3-Clause.
Copyright (c) 2014-2021 Chris Rorden. See NOTICE.
"""

from pathlib import Path

from pydicom.dataset import Dataset

from ..exceptions import UnsupportedInputError


def prepare_native_read(ds: Dataset, expected: int, extra_message: str | None = None) -> None:
    offset = getattr(ds["PixelData"], "file_tell", None)
    if offset is None:
        raise UnsupportedInputError("native pixel read requires the original file offset")
    source = Path(str(ds.filename))
    size = source.stat().st_size
    if size < offset + expected:
        messages = [extra_message] if extra_message else []
        messages.append(f"FileSize < (ImageSize+HeaderSize): {size} < ({expected}+{offset}) ")
        ds._dcm2niix_load_failure = {
            "messages": messages,
            "warnings": [f"File not large enough to store image data: {ds.filename}"],
        }
        return
    with source.open("rb") as stream:
        stream.seek(offset)
        ds.PixelData = stream.read(expected)


def prepare_classic_pixel_description(ds: Dataset) -> None:
    samples = int(ds.get("SamplesPerPixel", 1))
    if "BitsAllocated" not in ds:
        ds.BitsAllocated = 16
        if ("Rows" in ds and "Columns" in ds and int(ds.get("NumberOfFrames", 1) or 1) == 1
                and not ds.file_meta.TransferSyntaxUID.is_compressed):
            expected = int(ds.Rows) * int(ds.Columns) * samples * 2
            if len(ds.PixelData) != expected:
                prepare_native_read(ds, expected)
    for key in ("BitsStored", "HighBit", "PixelRepresentation"):
        if key not in ds:
            setattr(ds, key, 0)
    # readDICOMx's photometric callback selects only the PALETTE COLOR case.
    if "PhotometricInterpretation" not in ds:
        ds.PhotometricInterpretation = "RGB" if samples == 3 else "MONOCHROME2"
