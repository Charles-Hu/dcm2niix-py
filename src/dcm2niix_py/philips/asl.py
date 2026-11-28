"""Philips private ASL paths in readDICOMx and ensureSequentialSlicePositions.

Source: console/nii_dicom.cpp and console/nii_dicom_batch.cpp, v1.0.20241211,
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. Copyright (c) 2014-2021
Chris Rorden. BSD-3-Clause; see NOTICE.
"""

from collections.abc import Sequence

import numpy as np
from pydicom.dataset import Dataset

from ..dicom.numeric import int_value
from ..exceptions import UnsupportedInputError

LABEL = 0x20051429
PHASE = 0x20011008
DYNAMIC_TIME = 0x200510A0


def label_type(ds: Dataset) -> str:
    if LABEL not in ds:
        return ""
    text = ds[LABEL].value
    if isinstance(text, bytes):
        text = text.decode("ascii", errors="replace")
    return {"C": "CONTROL", "L": "LABEL"}.get(str(text)[:1].upper(), "")


def perfusion_image(ds: Dataset) -> bool:
    """Acquired label/control or a Philips PERFUSION image carrying an empty label field."""
    return str(ds.get("Manufacturer", ""))[:2].upper() == "PH" and (
        bool(label_type(ds)) or (LABEL in ds and "PERFUSION" in str(ds.get("ImageType", "")))
    )


def repeat_number(ds: Dataset) -> int:
    """Use a temporal or private fMRI volume index. TRArray contains times."""
    repeat = int(ds.get("TemporalPositionIdentifier", -1) or 0)
    if repeat <= 0 and 0x20051063 in ds:
        candidate = int_value(ds, 0x20051063)
        if candidate > 0:
            repeat = candidate
    return repeat


def repeat_phase(ds: Dataset) -> tuple[int, int]:
    repeat = repeat_number(ds)
    phase = int(ds[PHASE].value) if PHASE in ds else -1
    return repeat, phase


def classic_indices(frames: Sequence[Dataset]) -> list[int]:
    pairs = [repeat_phase(frame) for frame in frames]
    max_phase = max(1, max(phase for _, phase in pairs))
    if any(repeat < 1 or not label_type(frame) for frame, (repeat, _) in zip(frames, pairs, strict=True)):
        raise UnsupportedInputError("incomplete Philips classic ASL volume metadata")
    return [
        max(1, phase) + (max_phase if label_type(frame) == "LABEL" else 0) + (repeat - 1) * (2 * max_phase)
        for frame, (repeat, phase) in zip(frames, pairs, strict=True)
    ]


def enhanced_indices(frames: Sequence[Dataset]) -> list[tuple[int, ...]]:
    volumes = []
    for frame in frames:
        repeat, phase = repeat_phase(frame)
        label = label_type(frame)
        if repeat < 1 or not label or int(frame.get("InStackPositionNumber", 0)) < 1:
            raise UnsupportedInputError("incomplete Philips enhanced ASL volume metadata")
        volumes.append((repeat, label == "LABEL", max(0, phase)))
    # readDICOMx overwrites the four dimensions before compareTDCMdim.
    # Represent the three ordered volume fields by their ordinal for the
    # normal rectangular-grid checks in _ordered_frames.
    numbers = {key: i + 1 for i, key in enumerate(sorted(set(volumes)))}
    return [(int(frame.InStackPositionNumber), numbers[key]) for frame, key in zip(frames, volumes, strict=True)]


def enhanced_header(frames: Sequence[Dataset], spatial: int, last_on_disk: Dataset) -> list[str]:
    warnings = []
    first = frames[0]
    count = len(frames) // spatial
    if count > 1 and first.get("MRAcquisitionType") == "3D" and int(first.get("EchoTrainLength", 0)) > 1:
        times = [np.float32(frame[DYNAMIC_TIME].value) for frame in frames if DYNAMIC_TIME in frame]
        if times and max(times) > min(times):
            delta = (max(times) - min(times)) / np.float32(count - 1)
            tr = np.float32(1000.0 * float(delta))
            current = np.float32(first.RepetitionTime)
            if abs(float(tr - current)) > 0.001:
                warnings.append(f"Assuming TR = {float(tr):g}ms, not 0018,0080 = {float(current):g}ms (see issue 369)")
                for frame in frames:
                    frame.RepetitionTime = float(tr)
    warnings.append("Guessing temporal order for Philips enhanced DICOM ASL (issue 532).")
    triggers = [float(frame.get("TriggerTime", 0)) for frame in frames[::spatial]]
    if any(time != float(last_on_disk.get("TriggerTime", 0)) for time in triggers):
        # saveDcm2Nii enters its subgroup wrapper. Its ASL branch explicitly
        # ignores the difference in trigger times for grouping these frames.
        warnings.append("Philips enhanced DICOMs (hint: export as classic DICOM)")
        # saveDcm2Nii selects TE/TR/trigger and component flags for the
        # first subgroup, explicitly clearing isHasMagnitude.
        first._dcm2niix_subgroup_no_magnitude = True
    elif PHASE in last_on_disk and int(last_on_disk[PHASE].value) > 0 and "TriggerTime" in first:
        # Without subgroup selection the final readDICOMx phase reset
        # remains in effect. A subgroup instead reinstates its trigger.
        first.TriggerTime = 0
    return warnings
