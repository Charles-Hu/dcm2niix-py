"""GE classic scalar acquisition metadata from pinned readDICOMv/nii_SaveBIDSX.

Source console/nii_dicom.cpp::readDICOMv, dcmMultiFloat, dcmStrFloat,
dcmStrInt and console/nii_dicom_batch.cpp::nii_SaveBIDSX at
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt. Unknown private branches remain guarded.
"""

from __future__ import annotations

import math
import re
import struct

import numpy as np
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

from ..dicom.numeric import int_value
from ..exceptions import UnsupportedInputError

F32 = np.float32
# These named tags have no matching case in the pinned switch. The 0021,105B
# tag instead has an explicit Siemens-only guard in that switch.
IGNORED_TAGS = {
    0x00091002, 0x00091004, 0x00091027, 0x00091030, 0x00091031, 0x000910E3, 0x000910E9,
    0x0019100F, 0x00191011, 0x00191012, 0x00191019, 0x0019101A, 0x0019101E,
    0x0019107D, 0x0019107E, 0x00191081, 0x00191084, 0x00191087, 0x00191088,
    0x0019108A, 0x0019108B, 0x0019108D, 0x0019108F, 0x00191090, 0x00191091,
    0x00191092, 0x00191093, 0x00191094, 0x00191095, 0x00191096, 0x00191097,
    0x0019109B, 0x0019109D, 0x0019109F, 0x001910A0, 0x001910A1, 0x001910A3,
    0x001910A4, 0x001910A7, 0x001910A8, 0x001910AA, 0x001910AB, 0x001910AC,
    0x001910AD, 0x001910AE, 0x001910AF, 0x001910B0, 0x001910B1, 0x001910B4,
    0x001910B5, 0x001910B7, 0x001910B8, 0x001910B9, 0x001910BA, 0x001910BE,
    0x001910C0, 0x001910C2, 0x001910C3, 0x001910C4, 0x001910C5, 0x001910C6,
    0x001910C7, 0x001910C8, 0x001910C9, 0x001910CA, 0x001910CB, 0x001910CC,
    0x001910CD, 0x001910CE, 0x001910CF, 0x001910D2, 0x001910D3, 0x001910D5,
    0x001910D7, 0x001910D8, 0x001910D9, 0x001910F2, 0x001910F9,
    0x00211035, 0x00211036, 0x00211037, 0x00211050, 0x00211051, 0x00211052,
    0x00211053, 0x00211056, 0x00211057, 0x00211058, 0x00211059,
    0x0021105B, 0x0021105D, 0x0021105F, 0x00211081, 0x00211082,
    0x00211083, 0x00211084, 0x00231070, 0x00231074, 0x0023107D, 0x00231080,
    0x00251006, 0x00251007, 0x00251010, 0x00251011, 0x00251014, 0x00251017,
    0x00251018, 0x00251019, 0x0025101A, 0x00271006, 0x00271010, 0x00271030,
    0x00271031, 0x00271032, 0x00271033, 0x00271035, 0x00271040, 0x00271041,
    0x00291015, 0x00291016, 0x00291017, 0x00291018, 0x00291026, 0x00291034,
    0x00291035, 0x00431001, 0x00431006, 0x00431007, 0x00431008, 0x00431009,
    0x0043100A, 0x0043100B, 0x0043100C, 0x0043100D, 0x0043100E, 0x00431010,
    0x0043101C, 0x0043101D, 0x00431028, 0x00431029, 0x0043102E, 0x00431032,
    0x00431033, 0x00431034, 0x00431035, 0x00431036, 0x00431037, 0x00431038,
    0x00431060, 0x00431061, 0x00431062, 0x0043106F, 0x00431073, 0x00431074,
    0x00431075, 0x00431076, 0x00431079, 0x0043107A, 0x0043107B, 0x0043107D,
    0x00431080, 0x00431081, 0x00431082, 0x00431084, 0x00431088, 0x00431089,
    0x0043108A, 0x00431090, 0x00431091, 0x00431096, 0x00431097, 0x00431098,
    0x0043109A, 0x004310A8, 0x004310AA, 0x004310B3, 0x004310B8, 0x004310BA,
    0x004310BB, 0x004310BC, 0x004310C0, 0x004310C1, 0x004310C2, 0x004310C5,
    0x004310C6, 0x004310C7, 0x004310C8, 0x004310C9, 0x004310C3, 0x004310C4,
}
PARSED_TAGS = {
    0x00191017, 0x00191018, 0x0019101B, 0x0019105A, 0x0019107F, 0x001910A2,
    0x001910A9, 0x001910B2, 0x001910B3, 0x001910B6, 0x001910BB, 0x001910BC,
    0x001910BD, 0x001910DF, 0x001910E0, 0x001910E2, 0x0021104F, 0x0021105A, 0x0021105C, 0x0021105E,
    0x00271060, 0x00271061, 0x00271062, 0x00431002, 0x00431003, 0x00431004,
    0x0043102A, 0x0043102C, 0x00431030, 0x00431039, 0x00431083, 0x00431095,
    0x004310B2, 0x004310B6, 0x004310B7,
}


def text_value(ds: Dataset, tag: int) -> str:
    if tag not in ds:
        return ""
    value = ds[tag].value
    if isinstance(value, bytes):
        return value.decode("ascii").rstrip(" \0")
    if isinstance(value, (MultiValue, list, tuple)):
        return "\\".join(str(v) for v in value)
    return str(value)


def decimal_value(ds: Dataset, tag: int, missing: float = 0) -> float:
    if tag not in ds:
        return missing
    match = re.match(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)", text_value(ds, tag))
    return float(F32(float(match[1]))) if match else 0


def binary_value(ds: Dataset, tag: int, fmt: str, missing: float = 0) -> float:
    if tag not in ds:
        return missing
    if fmt in ("h", "H", "i"):
        return float(int_value(ds, tag, signed_short=fmt == "h"))
    value = ds[tag].value
    if isinstance(value, bytes):
        endian = ">" if str(ds.file_meta.TransferSyntaxUID) == "1.2.840.10008.1.2.2" else "<"
        if len(value) != struct.calcsize(fmt):
            raise UnsupportedInputError("GE private binary scalar has an unsupported size")
        value = struct.unpack(endian + fmt, value)[0]
    return float(F32(value)) if fmt == "f" else float(value)


def vector(ds: Dataset, tag: int, count: int) -> list[float]:
    values = text_value(ds, tag).split("\\")
    if len(values) < count:
        raise UnsupportedInputError("GE private vector is shorter than the source's required elements")
    return [float(F32(value)) for value in values[:count]]


def acceleration(ds: Dataset) -> tuple[float, float]:
    if 0x00431083 not in ds:
        return 0, 0
    values = vector(ds, 0x00431083, 2)
    factors = [float(F32(F32(1) / F32(value))) if value > 0 else 0 for value in values]
    return factors[0], factors[1]


def multiband(ds: Dataset) -> int:
    match = re.match(r"\s*([+-]?\d+)", text_value(ds, 0x004310B6))
    value = int(match[1]) if match else 0
    return value if value > 1 else 0


def phase_polarity(ds: Dataset) -> int:
    public = str(ds.get("RectilinearPhaseEncodeReordering", "")).upper()
    if len(public) > 1 and public.startswith(("L", "R")):
        return 4 if public.startswith("L") else 0
    if 0x0043102A not in ds:
        return -1
    raw = ds[0x0043102A].value
    if not isinstance(raw, bytes):
        raise UnsupportedInputError("GE user-defined acquisition header must be bytes")
    if len(raw) < 128:
        return -1
    if len(raw) < 916:
        raise UnsupportedInputError("GE short user header diagnostics are not yet implemented")
    offset = struct.unpack_from("<H", raw, 24)[0]
    if len(raw) < offset + 916:
        raise UnsupportedInputError("GE offset user header diagnostics are not yet implemented")
    version = struct.unpack_from("<f", raw, offset)[0]
    if not math.isfinite(version):
        raise UnsupportedInputError("nonfinite GE private acquisition header version")
    if version < 5 or version > 40:
        return -1
    ky_offset = 0x394
    if version >= 25.002:
        offset += 0x4C
        ky_offset -= 0x8C
    if not struct.unpack_from("<H", raw, offset + 0x3A)[0] & 0x800:
        return -1
    polarity = struct.unpack_from("<H", raw, offset + 0x30)[0] & 4
    if struct.unpack_from("<H", raw, offset + ky_offset)[0] == 2:
        polarity = 4 - polarity
    return polarity


def metadata(ds: Dataset, recon: int, phase_lines: int, accel: float) -> dict:
    result: dict = {}
    fallback_options = text_value(ds, 0x0021105C)
    if not str(ds.get("ScanOptions", "")) and len(fallback_options) > 1:
        result["ScanOptions"] = fallback_options
    if 0x0019105A in ds:
        duration = binary_value(ds, 0x0019105A, "f") / 1000000.0
        if duration > 0:
            result["AcquisitionDuration"] = duration
    if 0x00431002 in ds:
        result["ShimSetting"] = [int(binary_value(ds, tag, "h", -33333))
                                 for tag in (0x00431002, 0x00431003, 0x00431004)]
    if text_value(ds, 0x00431095):
        result["PrescanReuseString"] = text_value(ds, 0x00431095)
    if 0x004310B2 in ds:
        z = F32(F32(vector(ds, 0x004310B2, 5)[2]) - F32(decimal_value(ds, 0x0019107F)))
        result["TablePosition"] = [0.0, 0.0, float(z)]
    excitations = binary_value(ds, 0x00271062, "f")
    if excitations > 1:
        result["NumberOfExcitations"] = excitations
    through_plane = acceleration(ds)[1]
    if through_plane > 1:
        result["ParallelReductionFactorOutOfPlane"] = through_plane
    compressed = decimal_value(ds, 0x004310B7)
    if compressed > 1:
        result["CompressedSensingFactor"] = compressed
    polarity = phase_polarity(ds)
    if polarity >= 0:
        result["PhaseEncodingPolarityGE"] = "Unflipped" if polarity == 0 else "Flipped"
    spacing = int(binary_value(ds, 0x0043102C, "H"))
    if spacing > 0 and recon > 1 and accel > 0:
        if phase_lines <= 1:
            raise UnsupportedInputError("GE echo-spacing division by zero is not supported")
        partial = str(ds.get("PartialFourier", "")).startswith("Y") or "PFF" in str(ds.get("ScanOptions", ""))
        rounding = F32(4 if partial else 2)
        before_round = F32(F32(F32(F32(1) / rounding) * F32(phase_lines)) / F32(accel))
        lines = F32(math.ceil(float(before_round)) * float(rounding))
        total = F32((float(lines) - 1.0) * spacing * 0.000001)
        effective = float(F32(total / F32(phase_lines - 1)))
        if effective > 0:
            result["EffectiveEchoSpacing"] = effective
            result["TotalReadoutTime"] = effective * (recon - 1.0)
    return result


def locations_in_acquisition(ds: Dataset) -> tuple[int, int]:
    """readDICOMv GE public/private precedence, before spatial-repeat repair."""
    locations = int(ds.get("NumberOfSlices", 0) or 0)
    public = int(ds.get("ImagesInAcquisition", 0) or 0)
    private = int(binary_value(ds, 0x0021104F, "H"))
    if public > 0:
        locations = public
    conflict = 0
    if locations > 0 and private > 0 and locations != private:
        spacing = F32(ds.get("SpacingBetweenSlices", 0))
        thickness = F32(ds.get("SliceThickness", 0))
        if spacing <= 0:
            raise UnsupportedInputError("GE locations conflict requires positive slice spacing")
        ratio = F32(thickness / spacing)
        if math.floor(float(ratio) + 0.5) > 1:
            raise UnsupportedInputError("GE ZIP interpolation locations metadata is not yet implemented")
        locations, conflict = min(locations, private), max(locations, private)
    if locations == 0:
        locations = private
    return locations, conflict


def validate_private(ds: Dataset) -> None:
    from .diffusion import is_diffusion

    if int(binary_value(ds, 0x00191017, "H")) == 256:
        raise UnsupportedInputError("GE private localizer branch is not yet implemented")
    if 0x0019107F in ds and 0x004310B2 not in ds:
        raise UnsupportedInputError("GE table-delta fallthrough without a complete table vector is not yet verified")
    locations_in_acquisition(ds)
    if not is_diffusion(ds) and any(decimal_value(ds, tag) != 0 for tag in (0x001910BB, 0x001910BC, 0x001910BD)):
        raise UnsupportedInputError("GE gradient vectors outside the scoped EPI route are not yet implemented")
    if not is_diffusion(ds) and 0x00431039 in ds:
        # set_bValGE extracts the first atoi value modulo 1e9. Non-diffusion
        # GE EPI commonly carries the encoded zero (1000000000).
        match = re.match(r"\s*([+-]?\d+)", text_value(ds, 0x00431039))
        bvalue = int(match[1]) if match else 0
        if bvalue % 1000000000 != 0:
            raise UnsupportedInputError("positive GE private diffusion weighting is not yet implemented")
    phase_polarity(ds)
    acceleration(ds)
    for tag in (0x0019109C, 0x0019109E, 0x00431095):
        value = text_value(ds, tag)
        if len(value) > 64 or any(ord(c) < 32 or ord(c) > 126 for c in value):
            raise UnsupportedInputError("GE acquisition strings require bounded printable ASCII")
