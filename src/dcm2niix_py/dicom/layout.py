"""Conventional classic 4D frame layout from the pinned dcm2niix pipeline.

Source: console/nii_dicom_batch.cpp::isSamePosition, saveDcm2NiiCore,
ensureSequentialSlicePositions, compareTFloatSort, swapDim3Dim4,
checkDateTimeOrder; console/nii_dicom.cpp::readDICOMv. Commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
Incomplete, private-phase and inconsistent-volume layouts remain explicit errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pydicom.dataset import Dataset

from ..exceptions import UnsupportedInputError
from .timing import acquisition_datetime

f32 = np.float32
EPSILON = np.finfo(np.float32).eps
TOLERANCE = f32(0.2)


@dataclass(frozen=True)
class VolumeLayout:
    spatial_slices: int
    volumes: int = 1

    @property
    def is_4d(self) -> bool:
        return self.volumes > 1


@dataclass
class VolumeTiming:
    repetition_seconds: float | None = None
    original_repetition_key: str | None = None
    original_repetition_seconds: float = 0
    onsets: list[float] | None = None


def _seconds(value: float) -> float:
    text = f"{value:+013.5f}"
    return int(text[:3]) * 3600 + int(text[3:5]) * 60 + float(text[5:])


def acquisition_difference(first: Dataset, second: Dataset) -> float:
    date0, time0 = acquisition_datetime(first)
    date1, time1 = acquisition_datetime(second)
    if date0 != date1:
        return -1
    start, end = _seconds(time0), _seconds(time1)
    return end - start if start >= 0 and end >= 0 else -1


def estimate_volume_timing(series: Any) -> VolumeTiming:
    """Default isForceOnsetTimes path, excluding GE and PET-specific fields."""
    from .reader import manufacturer

    timing = VolumeTiming()
    if not series.layout.is_4d or (manufacturer(series[0]) == "GE" and series[0].Modality != "PT"):
        return timing
    first = previous = series[0]
    count, span = 0, f32(-1)
    minimum, maximum = f32(1000000), f32(-1)
    for ds in series:
        if not same_position(first, ds):
            continue
        difference = f32(acquisition_difference(previous, ds))
        previous = ds
        count += 1
        if difference <= 0:
            continue
        minimum, maximum = min(minimum, difference), max(maximum, difference)
        span = max(span, f32(acquisition_difference(first, ds)))
    tolerance = f32(50.0 / 1000.0)
    original = f32(float(f32(first.get("RepetitionTime", 0))) / 1000.0)
    if count > 1 and span > 0:
        estimate = f32(float(span) / (count - 1.0))
        if abs(float(f32(estimate - original))) > float(tolerance):
            averages = f32(first.get("NumberOfAverages", 0))
            if averages > 1:
                estimate = f32(estimate / averages)
            if abs(float(f32(estimate - original))) > float(tolerance):
                if original > 0:
                    series.warnings.append(
                        f"Discrepancy between reported ({float(original):g}s) and estimated ({float(estimate):g}s) repetition time (issue 560)."
                    )
                is_ir = "IR" in str(first.get("ScanningSequence", "")) or str(
                    first.get("InversionRecovery", "")
                ).upper().startswith("Y")
                timing.original_repetition_key = (
                    "RepetitionTimeInversion"
                    if is_ir and manufacturer(first) != "Philips"
                    else "RepetitionTimeExcitation"
                )
                timing.original_repetition_seconds = float(original)
                timing.repetition_seconds = float(estimate)
                first.RepetitionTime = float(f32(float(estimate) * 1000.0))
    if f32(maximum - minimum) > tolerance:
        series.warnings.append("Seconds between volumes varies")
        onsets = [
            float(f32(acquisition_difference(first, ds)))
            for ds in series
            if same_position(first, ds)
        ]
        if any(value < 0 for value in onsets):
            from ..philips.asl import label_type

            if manufacturer(first) != "Philips" or not label_type(first):
                raise UnsupportedInputError("cross-date/negative volume onset serialization is not yet implemented")
        timing.onsets = onsets
        if first.Modality == "PT":
            timing.repetition_seconds = 0
    return timing


def apply_timing_metadata(values: dict, timing: VolumeTiming) -> dict:
    """Insert source timing keys at their nii_SaveBIDSX print positions."""
    from ..bids.ct import RepeatedFields

    result: list[tuple[str, object]] = []
    preceding = {
        "ExposureTime",
        "XRayTubeCurrent",
        "XRayExposure",
        "SliceThickness",
        "SpacingBetweenSlices",
        "SAR",
        "NumberOfAverages",
        "EchoNumber",
        "EchoTime",
        "RepetitionTime",
    }
    inserted = timing.onsets is None
    for key, value in (values.source_items() if isinstance(values, RepeatedFields) else values.items()):
        if not inserted and key in preceding:
            result.append(("FrameTimesStart", timing.onsets))
            inserted = True
        result.append((key, value))
        if (
            key == "RepetitionTime"
            and timing.original_repetition_key
            and timing.original_repetition_seconds > 0
        ):
            result.append((timing.original_repetition_key, timing.original_repetition_seconds))
    if not inserted:
        raise UnsupportedInputError("volume onset metadata insertion position is unverified")
    return RepeatedFields(result) if isinstance(values, RepeatedFields) else dict(result)


def same_position(first: Dataset, second: Dataset) -> bool:
    return all(
        abs(float(f32(f32(a) - f32(b)))) <= EPSILON
        for a, b in zip(first.ImagePositionPatient, second.ImagePositionPatient)
    )


def infer_layout(series: Any) -> VolumeLayout:
    """saveDcm2NiiCore infers volume count from first-position repetitions."""
    from .reader import manufacturer

    count = len(series)
    if count < 2:
        return VolumeLayout(count)
    repeats = sum(same_position(series[0], ds) for ds in series)
    locations = int(series[0].get("NumberOfSlices", 0) or 0)
    if manufacturer(series[0]) == "Philips" and 0x20011018 in series[0]:
        from .numeric import int_value

        locations = int_value(series[0], 0x20011018)
    acquisitions = 1
    if manufacturer(series[0]) == "GE":
        from ..ge.private import locations_in_acquisition

        locations, conflict = locations_in_acquisition(series[0])
        if conflict > 0 and count % conflict == 0:
            acquisitions = repeats
            if acquisitions == count // conflict:
                series.messages.append("Resolved discrepancy between tags (0020,1002; 0021,104F; 0054,0081)")
                locations = conflict
    if acquisitions == 1 and locations > 0:
        if count % locations == 0:
            acquisitions = count // locations
        else:
            series.messages.append(
                f"DICOM images may be missing, expected {locations} spatial locations per volume, but found {count} slices."
            )
    if repeats == 0 and getattr(series[0], "_dcm2niix_missing_position", False) and (
        acquisitions == 1 or series[0].Modality == "PT" and locations > 1 and
        all(getattr(ds, "_dcm2niix_missing_position", False) and float(ds.get("FrameReferenceTime", -1)) >= 0
            for ds in series)
    ):
        from .filters import is_derived

        if not is_derived(series[0]):
            series.warnings.append(f"Expected {acquisitions} volumes but found spatial position repeats 0 times.")
        return VolumeLayout(count // acquisitions, acquisitions)
    if acquisitions < 2 and repeats > 0:
        acquisitions = repeats
    if acquisitions != repeats:
        raise UnsupportedInputError(
            "declared locations conflict with repeated positions; incomplete 4D inference is unverified"
        )
    if repeats < 2:
        return VolumeLayout(count)
    if count % repeats:
        raise UnsupportedInputError("incomplete repeated-position volumes are not yet implemented")
    spatial = count // repeats
    if spatial > 32767 or repeats > 32767:
        raise UnsupportedInputError("4D dimensions exceed NIfTI-1 limits")
    for ds in series:
        if sum(same_position(ds, other) for other in series) != repeats:
            raise UnsupportedInputError("unequal repeated-position counts are not yet implemented")
    return VolumeLayout(spatial, repeats)


def order_volumes(series: Any) -> None:
    """Source sequential check, public temporal repair and GE/Philips swizzle."""
    from .grouping import interslice_distance_signed
    from .reader import interslice_distance, manufacturer

    spatial, volumes = series.layout.spatial_slices, series.layout.volumes
    if volumes < 2:
        return
    if spatial == 1:
        series.warnings.append(
            "All images appear to be a single slice - please check slice/vector orientation"
        )
    else:
        initial = f32(interslice_distance(series[0], series[1]))
        sequential = True
        early_pet = (
            series[0].Modality == "PT" and float(f32(series[0].get("FrameReferenceTime", -1))) >= 0
        )
        if (
            abs(float(initial)) > EPSILON or manufacturer(series[0]) == "Philips" or early_pet
        ) and spatial >= 3:
            for volume in range(volumes):
                start = volume * spatial
                distance = interslice_distance_signed(series[start], series[start + 1])
                for index in range(start + 1, start + spatial):
                    current = interslice_distance_signed(series[index - 1], series[index])
                    if not abs(float(f32(distance - current))) <= float(TOLERANCE):
                        sequential = False
        if not sequential:
            series.warnings.append("Instance Number (0020,0013) order is not spatial.")
            temporal = [int(ds.get("TemporalPositionIdentifier", 0) or 0) for ds in series]
            mixed_phase = False
            if manufacturer(series[0]) == "Philips":
                from ..philips.asl import classic_indices, label_type, repeat_number
                from ..philips.diffusion import volume_indices

                if label_type(series[0]):
                    temporal = classic_indices(series)
                elif any(tag in series[0] for tag in (0x20051412, 0x20051413, 0x20051596)):
                    temporal, mixed_phase = volume_indices(series)
                elif any(0x20051063 in ds for ds in series):
                    temporal = [repeat_number(ds) for ds in series]
            instances = [int(ds.InstanceNumber) for ds in series]
            use_frame_time = float(f32(series[0].get("FrameReferenceTime", -1))) >= 0
            use_instance = (
                not use_frame_time
                and min(temporal) == max(temporal)
                and min(instances) < max(instances)
            )
            if use_instance:
                raise UnsupportedInputError(
                    "4D spatial repair without varying volume identifiers has unverified source error/order behavior"
                )
            if use_frame_time:
                indices = [int(f32(ds.get("FrameReferenceTime", -1))) for ds in series]
                series.warnings.append(
                    "Reordering volumes based on FrameReferenceTime (0054,1300; issue 577)"
                )
            else:
                indices = temporal
                if not mixed_phase and max(indices) - min(indices) + 1 != volumes:
                    raise UnsupportedInputError(
                        "4D temporal index range does not match inferred volume count"
                    )
            first = series[0]
            ordering = [
                (indices[index], float(interslice_distance_signed(first, ds)), index, ds)
                for index, ds in enumerate(series)
            ]
            ordering.sort(key=lambda item: item[:3])
            series[:] = [item[3] for item in ordering]
            initial = f32(interslice_distance(series[0], series[1]))
        varies = any(
            abs(float(f32(initial - f32(interslice_distance(series[i - 1], series[i])))))
            > float(TOLERANCE)
            for i in range(1, len(series))
        )
        if initial == 0 and varies and manufacturer(series[0]) in ("", "GE", "Philips"):
            original = list(series)
            series[:] = [
                original[z * volumes + volume] for volume in range(volumes) for z in range(spatial)
            ]
        elif initial == 0 and varies and manufacturer(series[0]) == "UIH":
            from ..uih import ordered_interleaved_dwi

            corrected = ordered_interleaved_dwi(series, spatial, volumes)
            if corrected is not None:
                series[:] = corrected
    # Missing PET coordinates cannot compare equal even to themselves. Check
    # the declared per-volume slice count against the independent frame times.
    if series[0].Modality == "PT" and all(getattr(ds, "_dcm2niix_missing_position", False) for ds in series):
        times = [int(f32(ds.get("FrameReferenceTime", -1))) for ds in series]
        if len(set(times)) == volumes and all(len(set(times[i:i+spatial])) == 1 for i in range(0, len(times), spatial)):
            return
    # Refuse a semantically inconsistent grid rather than silently assigning time.
    for volume in range(1, volumes):
        for z in range(spatial):
            if not same_position(series[z], series[volume * spatial + z]):
                raise UnsupportedInputError(
                    "4D volume positions do not form the same ordered spatial grid"
                )


def check_time_order(series: Any) -> None:
    """checkDateTimeOrder runs after temporal estimation and spatial repair."""
    first, last = series[0], series[-1]
    date0, time0 = acquisition_datetime(first)
    date1, time1 = acquisition_datetime(last)
    if date0 < date1 or time0 <= time1:
        return
    if int(first.InstanceNumber) > int(last.InstanceNumber):
        series.warnings.append("Images not sorted in ascending instance number (0020,0013)")
    else:
        series.warnings.append(
            f"Images sorted by instance number [0020,0013]({int(first.InstanceNumber)}..{int(last.InstanceNumber)}), but AcquisitionTime [0008,0032] suggests a different order ({time0:g}..{time1:g}) "
        )


def ct_timing_warnings(series: Any) -> None:
    """checkSliceTiming's Siemens classic CT Issue797 diagnostic branch."""
    from .reader import manufacturer

    spatial = series.layout.spatial_slices
    first = series[0]
    if first.Modality != "CT" or manufacturer(first) != "Siemens" or not 1 < spatial < 1024:
        return
    tr = f32(first.get("RepetitionTime", 0))
    if tr < 0:
        return
    seconds = [f32(_seconds(float(f32(acquisition_datetime(ds)[1])))) for ds in series[:spatial]]
    minimum = min(seconds)
    relative = [f32(value - minimum) for value in seconds]
    low, high = min(relative), max(relative)
    duration = f32(high - low)
    if duration > tr:
        series.warnings.append(
            f"Issue797: Check slice timing range {float(low):g}..{float(high):g}, TA= {float(duration):g}, TR={float(tr):g} ms)"
        )
