"""GE direct fieldmap source flags and metadata, without voxel recalculation.

Ports console/nii_dicom.cpp::readDICOMv and
console/nii_dicom_batch.cpp::nii_SaveBIDSX/setBidsGE at
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
Only classic scalar MR and defined non-ZIP public/private location conflicts.
"""

from __future__ import annotations

import math

import numpy as np
from pydicom.dataset import Dataset

from .private import binary_value, decimal_value, locations_in_acquisition, text_value
from .protocol import internal_name, pulse_name


def is_ge_classic(ds: Dataset) -> bool:
    return (str(ds.get("Manufacturer", "")).upper().startswith("GE")
            and str(ds.get("Modality", "")) == "MR"
            and str(ds.get("SOPClassUID", "")) == "1.2.840.10008.5.1.4.1.1.4")


def component_override(ds: Dataset) -> bool | None:
    """Source issue501/777 first-location block is real Hz, subsequent is not."""
    if not is_ge_classic(ds):
        return None
    flagged = (0x0019109C in ds and "b0map" in text_value(ds, 0x0019109C)) or internal_name(ds) == "B0map"
    if not flagged:
        return None
    _, conflict = locations_in_acquisition(ds)
    if conflict <= 0:
        return None
    private = int(binary_value(ds, 0x0021104F, "H"))
    return int(ds.get("InstanceNumber", 0)) <= private


def is_fieldmap(ds: Dataset, phase_hz: bool) -> bool:
    return is_ge_classic(ds) and (phase_hz or "B0map" in (internal_name(ds) or pulse_name(ds))
                                  or "3db0map" in pulse_name(ds))


def metadata(ds: Dataset, phase_hz: bool) -> dict[str, str | float]:
    values: dict[str, str | float] = {}
    if not is_ge_classic(ds) or not phase_hz:
        return values
    values["Units"] = "Hz"
    te = float(np.float32(ds.get("EchoTime", 0)))
    scale = decimal_value(ds, 0x001910E2, 1)
    if te > 0 and scale < 0:
        values["GEEchoTime1"] = te / 1000.0
        values["GEEchoTime2"] = te / 1000.0 - 1.0 / (2.0 * math.pi * scale)
    return values
