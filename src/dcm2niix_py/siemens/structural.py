"""Siemens MPRAGE/MP2RAGE/B1 BIDS branches from the pinned source.

Port of console/nii_dicom_batch.cpp::setBidsSiemens and
console/nii_dicom.cpp::isSameFloatGE at
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
Only labels are inferred here: stored T1/UNI values are never recomputed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pydicom.dataset import Dataset

from ..mr.components import image_type_text
from .ascii import read_ascii


@dataclass(frozen=True)
class StructuralLabels:
    modality: str
    reconstruction: str = ""
    inversion: int = 0


def sequence_details(ds: Dataset) -> str:
    state = read_ascii(ds)
    details = state.string("tSequenceFileName") if state is not None else ""
    sequence = str(ds.get("SequenceName", ""))
    if len(sequence) < 2:
        sequence = str(ds.get("PulseSequenceName", ""))
    return details if len(details) >= 2 else sequence


def is_structural(ds: Dataset) -> bool:
    """Admission boundary; source labeling itself also handles other layouts."""
    if (str(ds.get("Manufacturer", ""))[:2].upper() not in ("SI", "CP")
            or str(ds.get("Modality", "")) != "MR"
            or str(ds.get("SOPClassUID", "")) != "1.2.840.10008.5.1.4.1.1.4"
            or str(ds.get("MRAcquisitionType", "")).upper() != "3D"):
        return False
    details = sequence_details(ds)
    return ("b1map" not in details
            and any(part in details for part in ("tfl", "mp2rage", "wip925")))


def is_b1map(ds: Dataset) -> bool:
    """Admit scalar classic 3D B1 acquisitions, excluding localizer layouts."""
    return (str(ds.get("Manufacturer", ""))[:2].upper() in ("SI", "CP")
            and str(ds.get("Modality", "")) == "MR"
            and str(ds.get("SOPClassUID", "")) == "1.2.840.10008.5.1.4.1.1.4"
            and str(ds.get("MRAcquisitionType", "")).upper() == "3D"
            and "b1map" in sequence_details(ds))


def structural_labels(ds: Dataset) -> StructuralLabels:
    state = read_ascii(ds)
    first = second = float("nan")
    if state is not None:
        first = float(np.float32(state.number("alTI[0]", math.nan) / 1000.0))
        second = float(np.float32(state.number("alTI[1]", math.nan) / 1000.0))
        if state.integer("lInvContrasts") == 1:
            second = float("nan")
    dual = not math.isnan(first) and not math.isnan(second) and first > 0 and second > 0
    modality = "MP2RAGE" if dual else "T1w"
    image = image_type_text(ds)
    if "T1 MAP" in image:
        modality, dual = "T1map", False
    reconstruction = ""
    if "_UNI" in image:
        modality, dual = "UNIT1", False
        if "DENOISED IMAGE" in str(ds.get("ImageComments", "")):
            reconstruction = "denoise"
    inversion = 0
    if dual:
        difference = np.float32(np.float32(ds.get("InversionTime", 0)) - np.float32(second))
        inversion = 2 if abs(float(difference)) <= 0.0001 else 1
    return StructuralLabels(modality, reconstruction, inversion)
