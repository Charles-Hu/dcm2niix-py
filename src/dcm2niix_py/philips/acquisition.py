"""Philips MR header callbacks in readDICOMx and nii_SaveBIDSX.

Source: console/nii_dicom.cpp and console/nii_dicom_batch.cpp, dcm2niix
v1.0.20241211, 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

from collections.abc import Iterator

import numpy as np
from pydicom.dataelem import DataElement
from pydicom.dataset import Dataset

from ..dicom.numeric import element_bytes
from ..dicom.private_creators import creator_block, traversed_sequence
from ..dicom.private_stream import Record, records
from ..exceptions import UnsupportedInputError
from .asl import PHASE, perfusion_image

STACK = 0x2001105F
SHARED = 0x2005140E
FRAME = 0x2005140F
VOLUME = 0x20051596
SLICE = 0x2001100A
SCALE = 0x2005100E
_CREATORS = {
    (group, block): f"Philips {name} DD {block - 15:03d}"
    for group, name, last in ((0x2001, "Imaging", 0x11), (0x2005, "MR Imaging", 0x16))
    for block in range(0x10, last + 1)
}

# Public acquisition callbacks present in the Philips private group. Position,
# ImageType and component have dedicated sequence-depth guards in readDICOMx.
_PUBLIC = set("""
AcquisitionContrast PulseSequenceName EchoPlanarPulseSequence MagnetizationTransfer Spoiling
PartialFourierDirection PartialFourier MRAcquisitionFrequencyEncodingSteps
MRAcquisitionPhaseEncodingStepsInPlane MRAcquisitionPhaseEncodingStepsOutOfPlane
ParallelReductionFactorInPlane ParallelReductionFactorOutOfPlane
ParallelAcquisitionTechnique GradientEchoTrainLength RFEchoTrainLength
NumberOfPhaseEncodingSteps ScanningSequence SequenceVariant MRAcquisitionType
EchoTime ImagingFrequency EchoTrainLength AcquisitionMatrix AcquisitionNumber
""".split())

# These fields affect another source mode when populated differently.
_NEUTRAL = {
    0x2001101B: (0,),                 # prepulse delay
    0x2001101C: ("NO", ""),            # inversion prepulse
    0x20051063: (0, "0", ""),          # fMRI status
    0x2005106F: ("MS", ""),            # 2D multislice
    0x20051429: ("", None),           # ASL label/control
}


def private_admitted(element: DataElement, *, asl: bool = False, fieldmap_3d: bool = False) -> bool:
    """Recognize scoped Philips creator blocks and guard other active modes."""
    tag = int(element.tag)
    if element.VR == "SQ":
        if asl and tag == 0x20051083:
            return all(
                child.tag.group == 0x2005 and child.tag.element in {
                    0x0010, 0x104E, 0x104F, 0x1050, 0x1051, 0x1052, 0x1053,
                    0x1069, 0x106A, 0x106B, 0x106C, 0x106D,
                } and child.VR != "SQ"
                for item in element.value for child in item
            )
        return tag in (STACK, SHARED, FRAME) and len(element.value) == 1
    creator = _CREATORS.get((element.tag.group, element.tag.element >> 8))
    declared = element.private_creator or ""
    if not creator or (
        declared.upper() != creator.upper()
        and creator_block(element.tag.group, declared) != element.tag.element >> 8
    ):
        return False
    if tag == 0x20051404:
        return element.VR == "SS"
    if fieldmap_3d and tag == 0x2005106F:
        # The checked public and private acquisition types agree.
        return element.value == "3D"
    if asl and tag == 0x2005106F:
        return element.value in ("MS", "3D", "")
    if asl and tag == 0x20051429:
        return element.value in ("CONTROL", "LABEL", "")
    # Active top-level values are admitted by the MR validator. The frame
    # expansion has not verified active values nested in private sequences.
    if tag == 0x20051110 and "_AI" in str(element.value):
        return False
    return tag not in _NEUTRAL or element.value in _NEUTRAL[tag]


def is_tr_array(element: DataElement) -> bool:
    """Recognize TR even when its enclosing item is skipped by readDICOMx."""
    tag = element.tag
    return tag == 0x20051030 or (
        tag.group == 0x2005 and (tag.element & 0xFF) == 0x30
        and creator_block(tag.group, element.private_creator or "") == 0x10
    )


def callback_records(ds: Dataset, implicit: bool) -> Iterator[tuple[Dataset, Record]]:
    """Visit Philips header callbacks in physical order, including classic items."""
    events = getattr(ds, "_dcm2niix_private_events", None)
    for record in events if events is not None else records(ds):
        tag = int(record.tag)
        if tag == 0x7FE00010:
            break
        yield ds, record
        if traversed_sequence(record, implicit, philips=True):
            element = record if isinstance(record, DataElement) else ds[tag]
            if element.VR == "SQ":
                for item in element.value:
                    yield from callback_records(item, implicit)


def _multiple_tr(ds: Dataset, endian: str) -> bool:
    """kTRArray leaves the previous global count intact on a short array."""
    last = False
    for _, element in callback_records(ds, ds.original_encoding[0] is True):
        if element.tag != 0x20051030:
            continue
        raw = element_bytes(element, endian)
        count = min(4, len(raw) // 4)
        if count >= 2:
            values = np.frombuffer(raw, dtype=endian + "f4", count=count)
            last = sum(value > 0 for value in values) > 1
    return last


def multiple_tr(ds: Dataset) -> bool:
    if hasattr(ds, "_dcm2niix_enhanced_multiple_tr"):
        return ds._dcm2niix_enhanced_multiple_tr
    endian = ">" if str(getattr(ds, "file_meta", {}).get("TransferSyntaxUID", "")) == "1.2.840.10008.1.2.2" else "<"
    return _multiple_tr(ds, endian)


def enhanced_multiple_tr(ds: Dataset, endian: str) -> bool:
    """The last complete Philips TR array in the object controls every output."""
    return _multiple_tr(ds, endian)


def private_group(element: DataElement) -> Dataset:
    if element.VR != "SQ" or len(element.value) != 1:
        raise UnsupportedInputError("unverified Philips private acquisition sequence")
    return element.value[0]


def public_fields(group: Dataset) -> dict:
    return {el.keyword: el.value for el in group if el.keyword in _PUBLIC}


def prepare_classic(ds: Dataset) -> None:
    """Apply nested classic public callbacks while retaining raw diffusion order."""
    if FRAME in ds:
        for key, value in public_fields(private_group(ds[FRAME])).items():
            setattr(ds, key, value)
    if perfusion_image(ds) and PHASE in ds and int(ds[PHASE].value) > 0 and "TriggerTime" in ds:
        ds.TriggerTime = 0


def acquisition_metadata(ds: Dataset, recon: int, echo_train: int) -> dict:
    """nii_SaveBIDSX printed Philips scanner-derived values and float order."""
    metadata: dict[str, float | list[float]] = {}
    if STACK in ds:
        stack = private_group(ds[STACK])
        if 0x2005143C in stack:
            metadata["TablePosition"] = [0, 0, -float(np.float32(stack[0x2005143C].value))]
    if "AcquisitionDuration" in ds and float(ds.AcquisitionDuration) > 0:
        metadata["AcquisitionDuration"] = float(np.float32(ds.AcquisitionDuration))
    if int(ds.get("ASLPulseTrainDuration", 0)) > 0:
        metadata["PostLabelingDelay"] = float(np.float32(ds.ASLPulseTrainDuration)) / 1000.0
    if 0x20011022 in ds:
        shift = np.float32(ds[0x20011022].value)
        if shift != 0:
            metadata["WaterFatShift"] = float(shift)
            frequency = float(ds.get("ImagingFrequency", 0))
            if frequency > 0 and echo_train > 0 and recon > 1:
                actual = np.float32(float(shift) / (frequency * 3.4 * (echo_train + 1)))
                total = np.float32(actual * np.float32(echo_train))
                metadata["EstimatedEffectiveEchoSpacing"] = float(total / np.float32(recon - 1))
                metadata["EstimatedTotalReadoutTime"] = float(total)
    return metadata
