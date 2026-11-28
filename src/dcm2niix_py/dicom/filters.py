"""readDICOMv and saveDcm2NiiCore derived/localizer selection.

Source console/nii_dicom.cpp and console/nii_dicom_batch.cpp, dcm2niix
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55, Chris Rorden, BSD-3-Clause.
"""

from typing import NamedTuple

from pydicom.dataset import Dataset

from ..mr.components import image_type_text


class StorageFlags(NamedTuple):
    raw: bool
    presentation: bool
    derived: bool


def media_storage_flags(ds: Dataset) -> StorageFlags:
    """readDICOMx uses (0002,0002), independently of the dataset's SOP Class UID."""
    media = str(getattr(ds, "file_meta", {}).get("MediaStorageSOPClassUID", ""))
    segmentation = "1.2.840.10008.5.1.4.1.1.66.4" in media
    raw = ("1.2.840.10008.5.1.4.1.1.66" in media and not segmentation) or any(
        uid in media for uid in (
            "1.3.46.670589.11.0.0.12.1",
            "1.3.46.670589.11.0.0.12.2",
            "1.3.46.670589.11.0.0.12.4",
        )
    )
    presentation = "1.2.840.10008.5.1.4.1.1.11.1" in media
    return StorageFlags(raw, presentation, segmentation or raw or presentation)


def is_derived(ds: Dataset) -> bool:
    text = image_type_text(ds)
    return (
        "DERIVED" in text
        and len(text) > 6
        or any(part in text for part in ("_ADC_", "_TRACEW_", "_TRACE_", "_FA_"))
        or ds.get("PhotometricInterpretation") == "PALETTE_COLOR"
        or media_storage_flags(ds).derived
    )


def ignore_reason(ds: Dataset) -> str:
    if is_derived(ds):
        return "derived image(s)"
    sequence = str(ds.get("SequenceName", ""))
    siemens = str(ds.get("Manufacturer", ""))[:2].upper() in ("SI", "CP")
    description = str(ds.get("SeriesDescription", ""))
    localizer = siemens and (
        "AAHScout" in description
        or "AAHScout" in str(ds.get("ProtocolName", ""))
        or "fl2d1" in sequence
    )
    if str(ds.get("Manufacturer", ""))[:2].upper() == "GE" and 0x00191017 in ds:
        from .numeric import int_value

        localizer = int_value(ds, 0x00191017) == 256
    if (localizer and "b1map" not in description) or sequence in {
        "_tfl2d1",
        "_fl3d1_ns",
        "_fl2d1",
        "*tfl2d1",
        "*fl3d1_ns",
        "*fl2d1",
    }:
        return f"localizer (sequence '{sequence}')"
    return ""
