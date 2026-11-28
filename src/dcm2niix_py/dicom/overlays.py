"""Classic CT overlay branches of readDICOMv, loadOverlay and saveDcm2NiiCore.

Source: console/nii_dicom.cpp and console/nii_dicom_batch.cpp, upstream
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. Copyright (c) 2014-2021
Chris Rorden. BSD-3-Clause, retained in third_party_licenses.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset

from ..decoding.floating import pixel_keyword
from ..exceptions import UnsupportedInputError
from .numeric import binary_bytes, int_value


@dataclass
class SliceOverlays:
    offsets: dict[int, int]
    valid: bool


def _group(number: int) -> bool:
    # The source uses "< 0x1e" even though its comment includes 601e.
    return 0x6000 <= number < 0x601E and number % 2 == 0


def read_overlays(ds: Dataset, messages: list[str]) -> SliceOverlays:
    """Source shares its final dimensions and validity flag across all groups."""
    offsets: dict[int, int] = {}
    rows = columns = 0
    valid = True
    for element in ds:
        if element.VR == "SQ" and any(
            _group(nested.tag.group) for item in element.value for nested in item.iterall()
        ):
            raise UnsupportedInputError("nested overlay extraction is not yet implemented")
    elements = []
    for element in ds:
        if _group(element.tag.group):
            if element.file_tell is None:
                raise UnsupportedInputError("overlay input requires file offsets")
            elements.append((element.file_tell, element))
    pixel_offset = ds[pixel_keyword(ds) or "PixelData"].file_tell
    for offset, element in sorted(elements, key=lambda pair: pair[0]):
        if pixel_offset is None or offset >= pixel_offset:
            break
        tag = element.tag.element
        if tag in (0x0010, 0x0011, 0x0100, 0x0102):
            value = int_value(ds, element.tag)
        if tag == 0x0010:
            rows = value
        elif tag == 0x0011:
            columns = value
        elif tag == 0x0050:
            raw, endian = binary_bytes(ds, element.tag)
            if len(raw) != 4:
                continue
            row, col = struct.unpack(endian + "HH", raw)
            if (row, col) != (1, 1):
                messages.append(f"Unsupported overlay origin {row}/{col}")
                valid = False
        elif tag == 0x0100 and value != 1:
            messages.append(
                f"Illegal/Obsolete DICOM ({ds.filename}): Overlay Bits Allocated "
                f"must be 1, not {value}"
            )
            valid = False
        elif tag == 0x0102 and value != 0:
            messages.append(
                f"Illegal/Obsolete DICOM ({ds.filename}): Overlay Bit Position "
                f"shall be 0, not {value}"
            )
            valid = False
        elif tag == 0x3000:
            offsets[(element.tag.group - 0x6000) // 2 + 1] = offset
    valid = valid and rows in (0, ds.Rows) and columns in (0, ds.Columns)
    return SliceOverlays(offsets, bool(offsets) and valid)


def volumes(
    slices: list[Dataset], overlays: list[SliceOverlays], warnings: list[str]
) -> Iterator[tuple[int, np.ndarray]]:
    """Load raw LSB-first bytes at saved offsets and zero absent slices."""
    if not any(overlay.valid for overlay in overlays):
        return
    nx, ny = int(slices[0].Columns), int(slices[0].Rows)
    size = (nx * ny + 7) // 8
    for number in sorted({key for entry in overlays for key in entry.offsets}):
        image = np.zeros((nx, ny, len(slices)), dtype=np.uint8)
        for z, (ds, entry) in enumerate(zip(slices, overlays, strict=True)):
            if number not in entry.offsets:
                continue
            # loadOverlay checks the physical file length, not the DICOM value
            # length. A short element can include bytes from the following tag.
            with Path(str(ds.filename)).open("rb") as file:
                file.seek(entry.offsets[number])
                payload = file.read(size)
            if len(payload) != size:
                warnings.append(f"File not large enough to store overlay: {ds.filename}")
                continue
            for index in range(nx * ny):
                image[index % nx, index // nx, z] = (payload[index // 8] >> (index % 8)) & 1
        yield number, image
