"""Classic Siemens private scalar branches from readDICOMv.

Source console/nii_dicom.cpp::readDICOMv, dcmStrDigitsOnlyKey at
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt. Only named Siemens V-series fields; XA and
generic private metadata are not admitted by this module.
"""

from __future__ import annotations

import math
import re
import struct

import numpy as np
from pydicom.dataset import Dataset

from ..exceptions import UnsupportedInputError

# These exact tags have no Siemens interpretation in the pinned readDICOMv
# switch. 0019,1017 belongs only to its GE-gated SeriesPlane branch.
IGNORED_TAGS = {
    0x00191008, 0x00191009, 0x0019100B, 0x0019100D, 0x0019100F, 0x00191011,
    0x00191012, 0x00191013, 0x00191015, 0x00191016, 0x00191017, 0x00191027,
    0x00291008, 0x00291009, 0x00291018, 0x00291019, 0x00291160,
    0x00511008, 0x00511009, 0x0051100A, 0x0051100C, 0x0051100D, 0x00511012,
    0x00511013, 0x00511015, 0x00511016, 0x00511017, 0x00511019,
}
PARSED_TAGS = {0x0019100A, 0x0019100C, 0x0019100E, 0x00191014, 0x00191018, 0x00191028, 0x00191029,
               0x0051100B, 0x0051100E, 0x0051100F, 0x00511011}


def coil_name(ds: Dataset) -> str:
    if 0x0051100F in ds:
        return private_text(ds, 0x0051100F)
    public = str(ds.get("ReceiveCoilName", ""))
    if public or 0x00291010 not in ds:
        return public
    from .csa import read_csa

    csa = read_csa(ds)
    return str(csa.coil_number) if csa and csa.coil_number > 0 else ""


def private_text(ds: Dataset, tag: int) -> str:
    if tag not in ds:
        return ""
    value = ds[tag].value
    return value.decode("ascii").rstrip(" \0") if isinstance(value, bytes) else str(value)


def private_vector(ds: Dataset, tag: int) -> list[float]:
    if tag == 0x0019100E:
        from ..dicom.numeric import multi_doubles

        return [float(v) for v in multi_doubles(ds, tag, 3)]
    value = ds[tag].value
    if isinstance(value, bytes):
        if tag == 0x00191014:
            return [float(v) for v in value.decode("ascii").rstrip(" \0").split("\\")]
        if len(value) % 8:
            raise UnsupportedInputError("Siemens private slice-time array requires double values")
        endian = ">" if str(ds.file_meta.TransferSyntaxUID) == "1.2.840.10008.1.2.2" else "<"
        return list(struct.unpack(endian + "d" * (len(value) // 8), value))
    return list(value) if hasattr(value, "__len__") else [value]


def private_number(ds: Dataset, tag: int) -> float:
    if tag not in ds:
        return 0.0
    # 0019,1028 is assigned to a double field; dwell time is parsed as integer.
    raw = ds[tag].value
    if tag == 0x00191028 and isinstance(raw, bytes):
        if len(raw) not in (4, 8):
            raise UnsupportedInputError("Siemens bandwidth requires float or double storage")
        endian = ">" if str(ds.file_meta.TransferSyntaxUID) == "1.2.840.10008.1.2.2" else "<"
        value = float(struct.unpack(endian + ("d" if len(raw) == 8 else "f"), raw)[0])
    else:
        value = float(raw) if tag == 0x00191028 else float(int(raw))
    if not math.isfinite(value):
        raise UnsupportedInputError("nonfinite Siemens private scalar")
    return value


def pat_factors(ds: Dataset) -> tuple[float, int]:
    tag = 0x00211009 if getattr(ds, "_dcm2niix_xa_multiframe", False) else 0x00511011
    if tag not in ds:
        return 0.0, 0
    text = private_text(ds, tag)
    output = []
    for key in ("p", "s"):
        selected = False
        characters = []
        for character in text:
            if not (character.isascii() and (character.isdigit() or character == ".")):
                selected = character == key
                characters.append(" ")
            else:
                characters.append(character if selected else " ")
        cleaned = "".join(characters)
        pattern = r"\s*(\d+(?:\.\d*)?|\.\d+)$" if key == "p" else r"\s*(\d+)$"
        match = re.fullmatch(pattern, cleaned)
        output.append(float(np.float32(match[1])) if match else 0.0)
    return output[0], int(output[1])


def validate_private(ds: Dataset) -> None:
    for tag in (0x00191028, 0x00191018):
        private_number(ds, tag)
    for tag in (0x0051100B, 0x0051100E, 0x0051100F, 0x00511011):
        if tag in ds:
            text = private_text(ds, tag)
            if len(text) >= 64 or any(ord(c) < 32 or ord(c) > 126 for c in text):
                raise UnsupportedInputError("Siemens private text requires bounded printable ASCII")
    if 0x0051100B in ds and "I" in private_text(ds, 0x0051100B):
        raise UnsupportedInputError("Siemens private interpolated matrix diagnostic is not yet implemented")
