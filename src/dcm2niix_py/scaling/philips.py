"""Philips classic-image scaling from the pinned upstream implementation.

Source: console/nii_dicom.cpp::readDICOMv (kSlope, kIntercept,
kPhilipsSlope, kRealWorldSlope, kRealWorldIntercept), dcmFloat,
dcmFloatDouble, isSameFloat; console/nii_dicom_batch.cpp::PhilipsPreciseVal,
PhilipsPrecise, nii_SaveBIDSX and intensityScaleVaries.
Commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt.

The constant classic-image branch is implemented. Enhanced/per-frame scaling,
multiple real-world mappings remain explicitly guarded.
All image arithmetic follows upstream float operations, including cancellation
in the difference between precise values at stored voxel values zero and one.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
from pydicom.dataelem import DataElement
from pydicom.dataset import Dataset

from ..dicom.private_creators import normalize_creators
from ..exceptions import UnsupportedInputError

F32 = np.float32
RESCALE_INTERCEPT = 0x00281052
RESCALE_SLOPE = 0x00281053
RWV_SEQUENCE = 0x00409096
RWV_INTERCEPT = 0x00409224
RWV_SLOPE = 0x00409225
PHILIPS_SCALE_SLOPE = 0x2005100E
SCALING_TAGS = {RESCALE_INTERCEPT, RESCALE_SLOPE, RWV_INTERCEPT, RWV_SLOPE, PHILIPS_SCALE_SLOPE}


def _same_float(left: float | np.float32, right: float | np.float32) -> bool:
    """isSameFloat: subtract as float, compare fabs result to FLT_EPSILON."""
    return abs(float(F32(left) - F32(right))) <= float(np.finfo(np.float32).eps)


def philips_precise_value(
    stored_value: float, rescale_slope: float, rescale_intercept: float, scale_slope: float
) -> np.float32:
    """PhilipsPreciseVal, preserving every float32 product/sum/division."""
    pv, rs, ri, ss = map(F32, (stored_value, rescale_slope, rescale_intercept, scale_slope))
    denominator = rs * ss
    if denominator == 0:
        return F32(0)
    return (pv * rs + ri) / denominator


@dataclass(frozen=True)
class ScalingState:
    """The upstream TDICOMdata scaling fields after parsing one classic slice."""

    rescale_slope: float = 1.0
    rescale_intercept: float = 0.0
    scale_slope: float = 0.0
    rwv_slope: float = 0.0
    rwv_intercept: float = 0.0
    is_philips: bool = False

    def nifti_parameters(self, precise: bool = True) -> tuple[float, float]:
        """PhilipsPrecise: return scl_slope/scl_inter; do not change raw voxels."""
        slope, intercept = F32(self.rescale_slope), F32(self.rescale_intercept)
        if not self.is_philips or self.scale_slope == 0:
            return float(slope), float(intercept)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            low = philips_precise_value(
                0, self.rescale_slope, self.rescale_intercept, self.scale_slope
            )
            high = philips_precise_value(
                1, self.rescale_slope, self.rescale_intercept, self.scale_slope
            )
        precise_slope, precise_intercept = slope, intercept
        if low != high:
            precise_intercept = low
            precise_slope = high - low
        if _same_float(intercept, precise_intercept) and _same_float(slope, precise_slope):
            return float(slope), float(intercept)
        if precise:
            if not math.isfinite(float(precise_slope)) or not math.isfinite(
                float(precise_intercept)
            ):
                raise UnsupportedInputError("nonfinite Philips precise scaling is not yet verified")
            return float(precise_slope), float(precise_intercept)
        return float(slope), float(intercept)

    def bids_fields(self, precise: bool = True) -> dict[str, float | int]:
        """nii_SaveBIDSX fields, in source order immediately after TriggerDelayTime."""
        fields: dict[str, float | int] = {}
        if self.rwv_slope != 0:
            fields["PhilipsRWVSlope"] = self.rwv_slope
            fields["PhilipsRWVIntercept"] = self.rwv_intercept
        if self.is_philips and self.scale_slope != 0:
            fields["PhilipsRescaleSlope"] = self.rescale_slope
            fields["PhilipsRescaleIntercept"] = self.rescale_intercept
            fields["PhilipsScaleSlope"] = self.scale_slope
            fields["UsePhilipsFloatNotDisplayScaling"] = int(precise)
        return fields

    def information(self) -> list[str]:
        """PhilipsPrecise's unconditional informational line (not a warning)."""
        if not self.is_philips or self.scale_slope == 0:
            return []
        slope, intercept = self.nifti_parameters(True)
        if _same_float(self.rescale_intercept, intercept) and _same_float(
            self.rescale_slope, slope
        ):
            return []
        return [
            "Philips Scaling Values RS:RI:SS = "
            f"{self.rescale_slope:g}:{self.rescale_intercept:g}:{self.scale_slope:g} "
            "(see PMC3998685)"
        ]


def _ordered_elements(ds: Dataset) -> list[DataElement]:
    if hasattr(ds, "_dcm2niix_private_events"):
        return ds._dcm2niix_private_events
    # pydicom iteration sorts by tag. Physical file order matters when RWV
    # precedes a standard rescale value. file_tell is populated by dcmread;
    # programmatically built Dataset instances follow the writer's sorted order.
    elements = list(ds)
    if elements and all(getattr(element, "file_tell", None) is not None for element in elements):
        elements.sort(key=lambda element: int(element.file_tell or 0))
    return elements


def _scaling_elements(ds: Dataset) -> Iterator[DataElement]:
    """Admit a single RWV item; reject other nested scaling rather than flattening."""
    rwv_locations = 0
    implicit = (
        str(getattr(ds, "file_meta", Dataset()).get("TransferSyntaxUID", "")) == "1.2.840.10008.1.2"
    )
    for element in _ordered_elements(ds):
        tag = int(element.tag)
        if element.VR == "SQ":
            # readDICOMv::isSQ's implicit-VR lookup omits (0040,9096).
            # Defined-length RWV sequences are skipped as opaque UN data;
            # undefined length still triggers generic sequence traversal.
            if tag == RWV_SEQUENCE and implicit and not element.is_undefined_length:
                continue
            nested_scaling = any(
                int(nested.tag) in SCALING_TAGS
                for item in element.value
                for nested in item.iterall()
            )
            if not nested_scaling:
                continue
            if tag != RWV_SEQUENCE or len(element.value) != 1:
                raise UnsupportedInputError(
                    "nested or multiple Philips scaling mappings are not yet implemented"
                )
            rwv_locations += 1
            if rwv_locations > 1:
                raise UnsupportedInputError(
                    "multiple Philips real-world mappings are not yet implemented"
                )
            for nested in _ordered_elements(element.value[0]):
                if int(nested.tag) in (RWV_SLOPE, RWV_INTERCEPT):
                    yield nested
                elif (
                    int(nested.tag) in SCALING_TAGS
                    or nested.VR == "SQ"
                    and any(
                        int(child.tag) in SCALING_TAGS
                        for item in nested.value
                        for child in item.iterall()
                    )
                ):
                    raise UnsupportedInputError("nested Philips scaling is not yet implemented")
        elif tag in SCALING_TAGS:
            yield element


def _binary_float(element: DataElement, width: int, little_endian: bool) -> float:
    """dcmFloat/dcmFloatDouble for admitted scalar FL/FD or raw UN values."""
    value = element.value
    if isinstance(value, bytes):
        if len(value) != width:
            raise UnsupportedInputError(
                f"unexpected byte length for Philips scaling tag {element.tag}"
            )
        return float(
            struct.unpack(("<" if little_endian else ">") + ("f" if width == 4 else "d"), value)[0]
        )
    if element.VR != ("FL" if width == 4 else "FD") or element.VM != 1:
        raise UnsupportedInputError(
            f"unsupported VR/multiplicity for Philips scaling tag {element.tag}"
        )
    return float(value)


def read_scaling(ds: Dataset) -> ScalingState:
    """Read classic-image fields in source order with Philips RWV precedence."""
    is_philips = str(ds.get("Manufacturer", ""))[:2].upper() == "PH"
    if not is_philips:
        return ScalingState(
            float(F32(ds.get("RescaleSlope", 1))), float(F32(ds.get("RescaleIntercept", 0)))
        )
    ds = normalize_creators(ds)
    little_endian = (
        str(getattr(ds, "file_meta", Dataset()).get("TransferSyntaxUID", ""))
        != "1.2.840.10008.1.2.2"
    )
    return update_scaling(ScalingState(is_philips=True), _scaling_elements(ds), little_endian)


def update_scaling(
    initial: ScalingState, elements: Iterable[DataElement], little_endian: bool
) -> ScalingState:
    """Apply a stream of DICOM scale tags to the current readDICOMx state."""
    slope, intercept, private, rwv_slope, rwv_intercept = map(
        F32,
        (
            initial.rescale_slope,
            initial.rescale_intercept,
            initial.scale_slope,
            initial.rwv_slope,
            initial.rwv_intercept,
        ),
    )
    seen: set[int] = set()
    for element in elements:
        tag = int(element.tag)
        if tag not in SCALING_TAGS or (
            not initial.is_philips and tag not in (RESCALE_SLOPE, RESCALE_INTERCEPT)
        ):
            continue
        if tag in seen and tag != PHILIPS_SCALE_SLOPE:
            raise UnsupportedInputError("multiple Philips scaling mappings are not yet implemented")
        seen.add(tag)
        if tag in (RESCALE_INTERCEPT, RESCALE_SLOPE):
            if element.VR != "DS" or element.VM != 1:
                raise UnsupportedInputError(
                    f"unsupported VR/multiplicity for rescale tag {element.tag}"
                )
            value = float(element.value)
        else:
            value = _binary_float(element, 4 if tag == PHILIPS_SCALE_SLOPE else 8, little_endian)
        if not math.isfinite(value):
            raise UnsupportedInputError("nonfinite Philips scaling metadata is not yet implemented")
        with np.errstate(over="ignore"):
            parsed = F32(value)
        if tag == RESCALE_SLOPE:
            slope = parsed
        elif tag == RESCALE_INTERCEPT:
            intercept = parsed
        elif tag == PHILIPS_SCALE_SLOPE:
            private = parsed
        elif tag == RWV_INTERCEPT:
            rwv_intercept = parsed
            if _same_float(0, intercept):
                intercept = rwv_intercept
        elif tag == RWV_SLOPE:
            rwv_slope = parsed
            if rwv_slope > 1.0e38:
                rwv_slope = F32(0)
            elif _same_float(1, slope):
                slope = rwv_slope
    values = (slope, intercept, private, rwv_slope, rwv_intercept)
    if not all(math.isfinite(float(value)) for value in values):
        raise UnsupportedInputError("nonfinite Philips scaling metadata is not yet implemented")
    return ScalingState(
        float(slope),
        float(intercept),
        float(private),
        float(rwv_slope),
        float(rwv_intercept),
        is_philips=initial.is_philips,
    )
