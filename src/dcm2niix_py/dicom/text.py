"""Raw string handling in readDICOMv/dcmStr and cleanISO8859/json_Str.

Sources console/nii_dicom.cpp and console/nii_dicom_batch.cpp at
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. Copyright 2014–2021 Chris Rorden,
BSD-3-Clause. Upstream interprets individual bytes when emitting JSON and filenames.
"""

from pydicom.datadict import tag_for_keyword
from pydicom.dataelem import RawDataElement
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

# Size is selected at each dcmStr call site, even if the destination is larger.
_SHORT = """
AccessionNumber BodyPartExamined ManufacturerModelName PatientName PatientID
ProtocolName SeriesDescription StudyDescription InstitutionName InstitutionalDepartmentName
StationName Manufacturer SoftwareVersions DeviceSerialNumber ReferringPhysicianName
ReceiveCoilName SequenceName ScanningSequence SequenceVariant PerformedProcedureStepDescription
StudyID PatientPosition ConvolutionKernel DeidentificationMethod
""".split()
_LARGE = ("InstitutionAddress", "ImageComments", "ScanOptions")
LIMITS = {**dict.fromkeys(_SHORT, 66), **dict.fromkeys(_LARGE, 256)}
TEXT_TAGS = {tag: key for key in LIMITS if (tag := tag_for_keyword(key)) is not None}


def dcm_string(raw: bytes, capacity: int) -> str:
    if raw.endswith(b" "):
        raw = raw[:-1]
    count = min(len(raw) + 1, capacity)
    if count == capacity and raw[count - 2] == ord("_"):
        count -= 2
    return raw[: count - 1].split(b"\0", 1)[0].decode("latin-1")


def prepare_text(ds: Dataset) -> None:
    """Preserve original bytes before pydicom decodes the declared character set."""
    frequency_tag = 0x00180084
    if 0x00189098 in ds:
        frequency_tag = next(tag for tag in reversed(list(ds.keys())) if tag in (0x00180084, 0x00189098))
    if frequency_tag == 0x00189098:
        from .numeric import double_value

        ds.ImagingFrequency = double_value(ds, frequency_tag)
    elif 0x00180084 in ds:
        frequency = ds.get_item(0x00180084)
        if isinstance(frequency, RawDataElement) and isinstance(frequency.value, bytes):
            from .numeric import decimal_prefix

            ds.ImagingFrequency = decimal_prefix(frequency.value)
    for tag, key in TEXT_TAGS.items():
        if tag not in ds:
            continue
        element = ds.get_item(tag)
        if isinstance(element, RawDataElement) and isinstance(element.value, bytes):
            value = dcm_string(element.value, LIMITS[key])
            if key == "DeidentificationMethod":
                ds._dcm2niix_deidentification_method = value
            setattr(ds, key, value)


def private_text_bytes(ds: Dataset, tag: int) -> bytes:
    """Get wire bytes or reconstruct the DICOM text VR's padding and VM separators."""
    if tag not in ds:
        return b""
    element = ds.get_item(tag)
    value = element.value
    if isinstance(value, bytes):
        return value
    if isinstance(value, (list, tuple, MultiValue)):
        value = "\\".join(str(item) for item in value)
    raw = str(value or "").encode("latin-1", "replace")
    return raw + (b" " if len(raw) % 2 else b"")


def deidentification_method(ds: Dataset) -> str:
    if hasattr(ds, "_dcm2niix_deidentification_method"):
        return ds._dcm2niix_deidentification_method
    value = ds.get("DeidentificationMethod", "")
    if isinstance(value, str):
        return value
    return "\\".join(value or ())


def clean_filename(text: str) -> str:
    """The pinned x64 filename routine uses signed char and an ISO-8859-1 table."""
    replacements = {
        199: "C",
        208: "D",
        209: "N",
        215: "x",
        216: "O",
        221: "Y",
        231: "c",
        240: "o",
        241: "n",
        248: "o",
        253: "y",
        255: "y",
    }
    for low, high, letter in (
        (192, 198, "A"),
        (200, 203, "E"),
        (204, 207, "I"),
        (210, 214, "O"),
        (217, 220, "O"),
        (224, 230, "a"),
        (232, 235, "e"),
        (236, 239, "i"),
        (242, 246, "o"),
        (249, 252, "u"),
    ):
        replacements.update(dict.fromkeys(range(low, high + 1), letter))
    return "".join(char if ord(char) < 128 else replacements.get(ord(char), "_") for char in text)


def json_string(value: str) -> str:
    escapes = {
        '"': r"\"",
        "\\": r"\\",
        "\b": r"\b",
        "\t": r"\9",
        "\n": r"\n",
        "\v": r"\\",
        "\f": r"\f",
        "\r": r"\r",
    }
    return '"' + "".join(escapes.get(c, c) for c in value if ord(c) > 7) + '"'
