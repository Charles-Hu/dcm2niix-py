"""Siemens XA20/XA30 enhanced volume callbacks, readDICOMx and sliceTimingXA.

Source: console/nii_dicom.cpp and console/nii_dicom_batch.cpp, dcm2niix
v1.0.20241211, 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014–2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

import re
from collections.abc import Sequence

import numpy as np
from pydicom.dataelem import DataElement
from pydicom.dataset import Dataset

from ..dicom.private_creators import creator_block
from ..dicom.text import dcm_string, private_text_bytes
from ..exceptions import UnsupportedInputError
from .ascii import parse_ascii

SHARED, FRAME = 0x002110FE, 0x002111FE
ASCII = 0x00211019
TIME, POLARITY, DWELL, BANDWIDTH = 0x00211104, 0x0021111C, 0x00211142, 0x00211153
COIL, IMAGE, ACQUISITION_MATRIX, FRAME_NUMBER = 0x0021114F, 0x00211175, 0x00211158, 0x0021118A
TOP = {0x0009108C, 0x00211201, 0x00211202}

# Named fields observed in the linked XA20 SDS/SDI item. The active switch
# branches are collected below. Remaining entries have no Siemens callback.
_SDS = {
    0x08, 0x43, 0x48, 0x55, 0x60, 0x61, 0x62,
    0x01, 0x04, 0x05, 0x06, 0x09, 0x0A, 0x0C, 0x0D, 0x0F, 0x10, 0x11, 0x12,
    0x13, 0x14, 0x16, 0x17, 0x18, 0x19, 0x1B, 0x1C, 0x1D, 0x22, 0x23, 0x25,
    0x26, 0x27, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F, 0x30, 0x31, 0x32, 0x33,
    0x34, 0x35, 0x36, 0x37, 0x38, 0x3B, 0x3D, 0x44, 0x45, 0x46, 0x47, 0x49,
    0x50, 0x51, 0x53, 0x5A, 0x5B, 0x5C, 0x5D, 0x5E, 0x5F,
}
_SDI = {
    0x4E, 0x65, 0x89, 0x8E,
    0x03, 0x04, 0x06, 0x1A, 0x1C, 0x24, 0x33, 0x41, 0x42, 0x45, 0x48, 0x49,
    0x4F, 0x51, 0x53, 0x56, 0x58, 0x59, 0x5B, 0x5E, 0x71, 0x75, 0x76, 0x77,
    0x78, 0x79, 0x88, 0x8A, 0x8B,
}


def supported_enhanced(ds: Dataset) -> bool:
    image = list(ds.get("ImageType", []))
    version = str(ds.get("SoftwareVersions", ""))
    if str(ds.get("Manufacturer", ""))[:2].upper() != "SI" or image[:2] != ["ORIGINAL", "PRIMARY"]:
        return False
    kind = image[2] if len(image) > 2 else ""
    acquisition = str(ds.get("MRAcquisitionType", ""))
    if "XA20" in version:
        return acquisition == "2D" and kind == "PERFUSION"
    if "XA30" not in version:
        return False
    pulse = str(ds.get("PulseSequenceName", "")).lower()
    return (
        acquisition == "2D" and kind in ("FMRI", "DIFFUSION", "ASL")
        or acquisition == "3D" and kind == "M" and "tfl3d" in pulse
        or acquisition == "2D" and kind in ("M", "P") and "fm2d" in pulse
    )


def declared(element: DataElement) -> bool:
    return (
        element.tag.group == 0x0021 and element.tag.is_private_creator
        and creator_block(0x0021, element.value) in (0x10, 0x11)
    )


def group_item(group: Dataset, tag: int) -> Dataset:
    if tag not in group or group[tag].VR != "SQ" or len(group[tag].value) != 1:
        raise UnsupportedInputError("Siemens XA20 requires one SDS/SDI item in each group")
    item = group[tag].value[0]
    base, allowed = (0x00211000, _SDS) if tag == SHARED else (0x00211100, _SDI)
    if any(not declared(el) and (int(el.tag) - base not in allowed or el.VR == "SQ") for el in item):
        raise UnsupportedInputError("unverified Siemens XA20 SDS/SDI attribute")
    return item


def prepare_shared(frame: Dataset, group: Dataset) -> None:
    item = group_item(group, SHARED)
    if "MRArterialSpinLabelingSequence" in group:
        frame.ASLPulseTrainDuration = asl_duration(group.MRArterialSpinLabelingSequence)
    frame._dcm2niix_xa_multiframe = True
    if ASCII in item:
        frame._dcm2niix_xa_ascii = parse_ascii(item[ASCII].value)
    for keyword, tag in (("ScanningSequence", 0x0021105A), ("SequenceVariant", 0x0021105B),
                         ("ScanOptions", 0x0021105C)):
        if tag in item and (keyword == "SequenceVariant" or not frame.get(keyword)):
            setattr(frame, keyword, item[tag].value)
    for tag in (0x00211005, 0x00211009):
        if tag in item:
            frame.add(item[tag])


def prepare_frame(frame: Dataset, group: Dataset) -> None:
    item = group_item(group, FRAME)
    if "MRArterialSpinLabelingSequence" in group:
        if "ASLPulseTrainDuration" in frame:
            raise UnsupportedInputError("overlapping Siemens XA ASL macros are unverified")
        frame.ASLPulseTrainDuration = asl_duration(group.MRArterialSpinLabelingSequence)
    for tag in (TIME, POLARITY, DWELL, BANDWIDTH, COIL, IMAGE, 0x00211176, FRAME_NUMBER):
        if tag in item:
            frame.add(item[tag])
    if 0x00211106 in item:
        frame._dcm2niix_xa_ice = dcm_string(private_text_bytes(item, 0x00211106), 66)
    if 0x0021118E in item:
        long_ice = str(item[0x0021118E].value).split("_")
        if len(long_ice) > 20 and long_ice[20].isdigit() and int(long_ice[20]) >= 2:
            frame._dcm2niix_xa_ice_slices = int(long_ice[20])
    if ACQUISITION_MATRIX in item and "I" in str(item[ACQUISITION_MATRIX].value):
        raise UnsupportedInputError("interpolated Siemens XA20 matrix is unverified")


def asl_duration(sequence: Sequence) -> int:
    if len(sequence) != 1:
        raise UnsupportedInputError("unverified Siemens XA ASL macro multiplicity")
    item = sequence[0]
    allowed = {"ASLTechniqueDescription", "ASLContext", "ASLCrusherFlag",
               "ASLBolusCutoffFlag", "ASLSlabSequence"}
    if any(el.keyword not in allowed for el in item):
        raise UnsupportedInputError("unverified Siemens XA ASL macro attribute")
    slabs = item.get("ASLSlabSequence", [])
    if not slabs:
        return 0
    allowed = {"ASLSlabNumber", "ASLSlabThickness", "ASLSlabOrientation",
               "ASLMidSlabPosition", "ASLPulseTrainDuration"}
    if len(slabs) != 1 or any(el.keyword not in allowed for el in slabs[0]):
        raise UnsupportedInputError("unverified Siemens XA ASL slab")
    return int(slabs[0].get("ASLPulseTrainDuration", 0))


def private_admitted(tag: int) -> bool:
    return tag in TOP or tag in (
        TIME, POLARITY, DWELL, BANDWIDTH, COIL, IMAGE, 0x00211176, FRAME_NUMBER, 0x00211005, 0x00211009,
    )


def phase_positive(ds: Dataset, fallback: int) -> int:
    if getattr(ds, "_dcm2niix_xa_multiframe", False) and POLARITY in ds:
        value = int(ds[POLARITY].value)
        return value if value in (0, 1) else fallback
    return fallback


def metadata(ds: Dataset) -> dict:
    values: dict = {}
    if int(ds.get("ASLPulseTrainDuration", 0)) > 0:
        values["PostLabelingDelay"] = float(np.float32(ds.ASLPulseTrainDuration)) / 1000.0
    contrast = str(ds.get("ArterialSpinLabelingContrast", ""))
    for text, label in (("PSEUDOCONTINUOUS", "PCASL"), ("CONTINUOUS", "CASL"), ("PULSED", "PASL")):
        if text in contrast:
            values["ArterialSpinLabelingType"] = label
            break
    if 0x00211005 in ds:
        x, y, z = (float(np.float32(v)) for v in ds[0x00211005].value)
        values["TablePosition"] = [x, y, -z]
    if getattr(ds, "_dcm2niix_xa_ascii", None) is None and COIL in ds and ds[COIL].value:
        values["ReceiveCoilActiveElements"] = str(ds[COIL].value)
    if DWELL in ds and int(ds[DWELL].value) > 0:
        values["DwellTime"] = int(ds[DWELL].value) * 1E-9
    return values


def ordered(frames: list[Dataset], shared: dict) -> tuple[list[Dataset], int]:
    # Siemens does not enter the Philips/Canon dimension-flush callback.
    # Without a shared orientation the first Position precedes the first
    # Orientation. nSliceMM != numberOfFrames, so the projection sort also
    # does not run. nii_loadImg uses the stored order of each 3D instance.
    # readDICOMx's descriptor lives across all frames of this physical file.
    echo = int(frames[0].get("EchoNumbers", 0) or 0)
    coil = None
    for frame in frames:
        ice = getattr(frame, "_dcm2niix_xa_ice", None)
        if ice is None or echo > 1:
            continue
        digits = re.sub(r"[^0-9]", " ", ice)
        first, separator, rest = digits.partition(" ")
        if not separator:
            raise UnsupportedInputError("XA ICE dimensions without a separator have an undefined source read")
        if first and int(first) > 0:
            coil = str(int(first))
        match = re.match(r"\s*([0-9]+)", rest)
        echo = int(match[1]) if match else 0
    for frame in frames:
        if coil is not None:
            frame.ReceiveCoilName = coil
        if echo or hasattr(frame, "_dcm2niix_xa_ice"):
            frame.EchoNumbers = echo
    if getattr(frames[0], "_dcm2niix_xa_ice_slices", len(frames)) != len(frames):
        raise UnsupportedInputError("Siemens XA enhanced partial volume (issue 742) is unverified")
    if "ImageOrientationPatient" in shared or not all(
        int(frame.get("InStackPositionNumber", 0)) == i + 1
        and frame.get("TemporalPositionIndex") == frames[0].get("TemporalPositionIndex")
        and frame.get("RescaleSlope") == frames[0].get("RescaleSlope")
        and frame.get("RescaleIntercept") == frames[0].get("RescaleIntercept")
        and frame.get("ASLPulseTrainDuration") == frames[0].get("ASLPulseTrainDuration")
        for i, frame in enumerate(frames)
    ):
        raise UnsupportedInputError("unverified Siemens XA20 multiframe ordering")
    orientation = np.asarray(frames[0].ImageOrientationPatient, dtype=np.float32)
    normal = np.cross(orientation[:3], orientation[3:])
    positions = np.asarray([f.ImagePositionPatient for f in frames], dtype=np.float32)
    steps = np.diff(positions @ normal)
    if not (np.all(steps > 0) or np.all(steps < 0)):
        raise UnsupportedInputError("nonsequential Siemens XA enhanced volume")
    # readDICOMx's final kFrameNumberInSeries replaces the instance number.
    if FRAME_NUMBER in frames[-1]:
        for frame in frames:
            frame.InstanceNumber = int(frames[-1][FRAME_NUMBER].value)
    frames[0]._dcm2niix_xa_sort_dimensions = tuple(
        int(value) for value in frames[-1].get("DimensionIndexValues", [])
    )
    return frames, len(frames)


def timing(slices: Sequence[Dataset], spatial: int, flip_z: bool) -> tuple[list[float], int, list[str]]:
    # sliceTimingXA takes the second physical volume if present (issue 875).
    # kTimeAfterStart is converted from string to float seconds, then to
    # float milliseconds. setMultiBandFactor subtracts its float minimum.
    if slices[0].get("MRAcquisitionType") == "3D":
        return [], 0, []
    if spatial < 2 or spatial >= 1023 or any(TIME not in ds for ds in slices):
        raise UnsupportedInputError("missing or excessive Siemens XA20 timing")
    start = spatial if len(slices) >= spatial * 2 else 0
    ms = [np.float32(float(np.float32(ds[TIME].value)) * 1000.0) for ds in slices[start:start + spatial]]
    relative = [np.float32(t - min(ms)) for t in ms]
    if flip_z:
        relative.reverse()
    simultaneous = sum(int(abs(float(v)) <= 0.0001) for v in relative)
    if simultaneous == spatial:
        return [], 0, []
    return [float(t) / 1000.0 for t in relative], simultaneous if simultaneous > 1 else 0, []
