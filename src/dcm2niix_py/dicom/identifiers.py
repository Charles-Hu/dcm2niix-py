"""Identifiers from nii_dicom.cpp::readDICOMx at 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.

Copyright 2014–2021 Chris Rorden, BSD-3-Clause. TDICOMdata.seriesNum is C long:
the official Windows target uses LLP64, Linux/macOS targets use LP64. The
instance/image number and coil CRC casts remain signed 32-bit C int branches.
"""

import re
import sys
from ctypes import c_int, c_long
from itertools import chain

from pydicom.dataset import Dataset

from .text import dcm_string, deidentification_method


def signed32(value: int) -> int:
    return value - 0x100000000 if value & 0x80000000 else value


def _philips_has_frame_indices(ds: Dataset) -> bool:
    frames = ds.get("PerFrameFunctionalGroupsSequence", [])
    if any(item.get("DimensionIndexValues") not in (None, [])
           for frame in frames for item in frame.get("FrameContentSequence", [])):
        return True
    count = int(ds.get("NumberOfFrames", 0) or 0)
    if count < 2:
        return False
    # readDICOMx:6222/7990 counts positions only after the first orientation.
    # Within each standard functional group 0020,9113 precedes 0020,9116.
    oriented = "ImageOrientationPatient" in ds
    positions = 0
    for group in chain(ds.get("SharedFunctionalGroupsSequence", []), frames):
        if oriented:
            positions += sum(
                "ImagePositionPatient" in item for item in group.get("PlanePositionSequence", [])
            )
        oriented = oriented or any(
            "ImageOrientationPatient" in item for item in group.get("PlaneOrientationSequence", [])
        )
    max_slice_2d = 65535 if sys.platform.startswith("linux") else 131070
    return count == min(positions, max_slice_2d)


def _philips_series_number(ds: Dataset) -> None:
    # readDICOMx applies the high-series correction before its CRC fallback.
    series = int(ds.get("SeriesNumber", 0) or 0)
    if series <= 99999 or 0x20051412 not in ds or _philips_has_frame_indices(ds):
        return
    value = ds.get_item(0x20051412).value
    raw = value if isinstance(value, bytes) else str(value).encode("ascii", "replace")
    match = re.match(rb"\s*([+-]?[0-9]+)", raw)
    number = c_int(int(match[1])).value if match else 0
    if number > 0:
        ds.SeriesNumber = c_long(series + c_int(number * 1000).value).value


def prepare_identifiers(ds: Dataset, warnings: list[str]) -> None:
    from .grouping import crc32_text

    vendor = str(ds.get("Manufacturer", "")).upper()
    if vendor.startswith("PH"):
        _philips_series_number(ds)
    image = ds.get("ImageType", "")
    raw = image if isinstance(image, str) else "\\".join(image or ())
    image_type = dcm_string(raw.encode("latin-1", "replace"), 66).replace("\\", "_")
    protocol = ds.get("ProtocolName") or ds.get("SeriesDescription") or ""
    if "_MOCO_" in image_type and len(protocol) > 1:
        ds._dcm2niix_protocol_name = str(protocol) + "_MoCo"

    method = deidentification_method(ds)
    dicomanon = len(method) >= 10 and "DICOMANON" in method
    if dicomanon:
        warnings.append("Matlab DICOMANON can scramble SeriesInstanceUID (0020,000e) and remove crucial data (see issue 383). ")

    if "InstanceNumber" not in ds:
        warnings.append(f"Instance number (0020,0013) not found: {ds.filename}")
        meta_uid = ds.file_meta.get("MediaStorageSOPInstanceUID", "")
        ds.InstanceNumber = abs(signed32(crc32_text(meta_uid))) % 2147483647 or 1
    elif ds.InstanceNumber in (None, ""):
        ds.InstanceNumber = 0
    if not ds.get("SeriesInstanceUID"):
        ds.SeriesInstanceUID = ""
    series = int(ds.get("SeriesNumber", -1) or 0)
    implementation = str(getattr(ds, "file_meta", {}).get("ImplementationVersionName", ""))
    if vendor.startswith(("SI", "CP")) and "fldyn3d1" in str(ds.get("SequenceName", "")):
        from .reader import protocol_name

        software = str(ds.get("SoftwareVersions", ""))
        xa_early = "XA10A" in implementation or any(
            marker in software for marker in ("XA10", "XA11", "XA20", "XA30", "XA31")
        )
        if xa_early:
            ds.InstanceNumber = int(ds.InstanceNumber) + 1000 * int(ds.get("AcquisitionNumber", 0) or 0)
        else:
            ds._dcm2niix_stackable = True
            ds.InstanceNumber = int(ds.InstanceNumber) + 1000 * series
            ds.SeriesInstanceUID = str(ds.get("StudyInstanceUID", ""))
            ds._dcm2niix_series_crc = crc32_text(protocol_name(ds)) or max(1, series)
    if dicomanon and len(implementation) > 5 and "MATLAB" in implementation:
        # readDICOMx:8335 runs after fldyn3d1 updates both the UID and its CRC.
        ds.SeriesInstanceUID = (str(ds.get("StudyDate", "")) + str(ds.get("StudyTime", "")))[:66]
        ds._dcm2niix_series_crc = crc32_text(ds.SeriesInstanceUID) or max(1, series)
    if series < 1:
        # readDICOMx:8435 assigns unsigned CRC32 to TDICOMdata.seriesNum (long).
        ds.SeriesNumber = c_long(crc32_text(ds.SeriesInstanceUID)).value
