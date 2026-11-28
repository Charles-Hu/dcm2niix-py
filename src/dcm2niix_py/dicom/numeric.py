"""Wire-level scalar callbacks from console/nii_dicom.cpp::dcmInt, dcmIntSS,
dcmMultiShorts, dcmMultiFloatDouble, dcmStrInt and dcmStrDouble at
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014–2021 Chris Rorden. BSD-3-Clause, see NOTICE.
"""

import re
import struct

import numpy as np
from pydicom.dataelem import DataElement, RawDataElement
from pydicom.dataset import Dataset
from pydicom.tag import BaseTag

from ..exceptions import UnsupportedInputError

# Wire IDs consumed by dcmInt/dcmIntSS in the supported image paths.
_IMAGE_INTEGERS = (0x00280002, 0x00280006, 0x00280010, 0x00280011, 0x00280100,
                   0x00280101, 0x00280102, 0x00280103, 0x00280120, 0x00540081, 0x00541330)
MR_ACQUISITION_INTEGERS = {0x00189058, 0x00189231, 0x00189232, 0x00189241}
_SCALAR_WORDS = {*_IMAGE_INTEGERS, *MR_ACQUISITION_INTEGERS, 0x0021104F}
_PRIVATE_WORDS = {
    "GE": {0x00191017, 0x0021105A, 0x00431002, 0x00431003, 0x00431004, 0x0043102C, 0x00431030},
    "PH": {0x20011013, 0x20011018, 0x20051063},
    "SI": {0x0019100A},
    "CP": {0x0019100A},
}


def callback_width(tag: BaseTag, vendor: str) -> int:
    if tag in (0x00209165, 0x00209128):  # DimensionIndexPointer, TemporalPositionIndex
        return 4
    # readDICOMx handles the stack index for Canon, Hitachi, Philips, Bruker
    # and unknown manufacturers. The other dcmStrManufacturer codes skip it.
    if tag == 0x00209057 and vendor not in ("SI", "CP", "GE", "ME", "TO", "UI", "MR", "HY"):
        return 4
    if tag in _SCALAR_WORDS or tag in _PRIVATE_WORDS.get(vendor, ()):
        return 2
    if (0x6000 <= tag.group < 0x601E and tag.group % 2 == 0
            and tag.element in (0x0010, 0x0011, 0x0100, 0x0102)):
        return 2
    return 0


def prepare_empty_numbers(ds: Dataset) -> None:
    """An empty scalar value reaches readDICOMx numeric callbacks as zero.

    A present, empty RescaleSlope differs from its absent default of one.
    NumberOfFrames of zero or one selects the ordinary single-frame load.
    """
    for name in ("SliceThickness", "SpacingBetweenSlices", "RescaleSlope", "RescaleIntercept",
                 "PatientWeight", "PatientSize", "AcquisitionNumber", "Exposure", "ExposureTime", "XRayTubeCurrent",
                 "GantryDetectorTilt", "EchoTime", "RepetitionTime", "InversionTime", "FlipAngle", "SAR",
                 "MagneticFieldStrength", "ImagingFrequency", "PixelBandwidth", "NumberOfAverages",
                 "PercentSampling", "PercentPhaseFieldOfView", "EchoTrainLength", "NumberOfPhaseEncodingSteps",
                 "AcquisitionDuration", "ParallelReductionFactorInPlane", "ParallelReductionFactorOutOfPlane"):
        if name in ds and ds[name].value is None:
            ds[name].value = 0
    if "NumberOfFrames" in ds and ds.NumberOfFrames is None:
        ds.NumberOfFrames = 1


def binary_bytes(ds: Dataset, tag, *, endian: str | None = None) -> tuple[bytes, str]:
    """Keep the encoded width even when the decoded VR has multiple values."""
    element = ds.get_item(tag)
    if endian is None:
        endian = ">" if str(getattr(ds, "file_meta", {}).get("TransferSyntaxUID", "")) == "1.2.840.10008.1.2.2" else "<"
    return element_bytes(element, endian), endian


def double_value(ds: Dataset, tag) -> float:
    """dcmFloatDouble returns zero for short values and reads the first full word."""
    raw, endian = binary_bytes(ds, tag)
    return struct.unpack_from(endian + "d", raw)[0] if len(raw) >= 8 else 0.0


def element_bytes(element, endian: str) -> bytes:
    if isinstance(element.value, bytes):
        return element.value
    if element.value is None:
        return b""
    if element.VR == "AT":
        tags = element.value if element.VM > 1 else [element.value]
        return b"".join(struct.pack(endian + "HH", tag.group, tag.element) for tag in tags)
    fmt = {"US": "H", "SS": "h", "UL": "I", "SL": "i", "FL": "f", "FD": "d"}.get(element.VR)
    if fmt is None:
        value = element.value if element.VM == 1 else "\\".join(map(str, element.value))
        data = str(value).encode("latin-1", "replace")
        return data + (b" " if len(data) % 2 else b"")
    values = element.value if element.VM > 1 else [element.value]
    return struct.pack(endian + str(len(values)) + fmt, *values)


def int_value(ds: Dataset, tag, *, signed_short: bool = False, endian: str | None = None) -> int:
    data, endian = binary_bytes(ds, tag, endian=endian)
    return int_from_bytes(data, endian, signed_short=signed_short)


def string_int_value(ds: Dataset, tag) -> int:
    """dcmStrInt applies atoi to the wire bytes regardless of the element VR."""
    if tag not in ds:
        return 0
    raw, _ = binary_bytes(ds, tag)
    match = re.match(rb"\s*([+-]?[0-9]+)", raw)
    if match is None:
        return 0
    digits = match[1].lstrip(b"+-").lstrip(b"0") or b"0"
    if len(digits) <= 10:
        value = int(digits) * (-1 if match[1].startswith(b"-") else 1)
        if -(2**31) <= value < 2**31:
            return value
    raise UnsupportedInputError("DICOM text integer exceeds the native signed integer range")


def int_from_bytes(data: bytes, endian: str, *, signed_short: bool = False) -> int:
    """dcmInt selects a two- or four-byte scalar using the encoded length."""
    if len(data) < 2:
        raise UnsupportedInputError("DICOM binary integer shorter than the native two-byte read")
    if signed_short:
        # Big-endian dcmIntSS reads byte 1 twice, without a shift.
        return data[1] if endian == ">" else struct.unpack_from("<h", data)[0]
    return struct.unpack_from(endian + ("H" if len(data) <= 3 else "i"), data)[0]


def multi_doubles(ds: Dataset, tag, count: int, *, endian: str | None = None) -> list[np.float32]:
    """dcmMultiFloatDouble reads the first double in each integer-width stride."""
    raw, endian = binary_bytes(ds, tag, endian=endian)
    stride = len(raw) // count
    if stride < 8:
        return [np.float32(0)] * count
    return [np.float32(struct.unpack_from(endian + "d", raw, i * stride)[0]) for i in range(count)]


def prepare_image_integers(ds: Dataset) -> None:
    """Apply readDICOMx integer casts before downstream typed metadata reads."""
    for tag in _IMAGE_INTEGERS:
        if tag not in ds:
            continue
        value = int_value(ds, tag)
        if tag in (0x00280006, 0x00280103):
            value = int(bool(value))
        elif tag == 0x00280120:
            value = (value + 32768) % 65536 - 32768
        raw = ds.get_item(tag)
        if isinstance(raw, RawDataElement) and raw.length % 2:
            # dcmInt has already consumed the first complete word. A second
            # typed VR conversion would reject the trailing unpaired byte.
            ds[tag] = DataElement(tag, "SL", value, file_value_tell=raw.value_tell)
            continue
        element = ds[tag]
        if not isinstance(element.value, int) or element.value != value:
            ds[tag] = DataElement(tag, "SL", value, file_value_tell=element.file_tell)


def decimal_prefix(raw: bytes) -> float:
    """atof's decimal/exponent, hexadecimal, infinity and NaN forms."""
    match = re.match(rb"\s*([+-]?(?:0x(?:[\da-f]+\.?[\da-f]*|\.[\da-f]+)(?:p[+-]?\d+)?|"
                     rb"(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?|inf(?:inity)?|nan))", raw, re.I)
    if not match:
        return 0.0
    number = match[1].decode("ascii")
    if "0x" in number.lower():
        try:
            return float.fromhex(number)
        except OverflowError:
            return float("-inf" if number.startswith("-") else "inf")
    return float(number)
