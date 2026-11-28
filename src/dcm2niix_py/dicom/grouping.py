"""Classic scalar grouping, duplicate removal and slice-order repair ports.

Source: console/nii_dicom_batch.cpp (nii_loadDir, isSameSet, fillTDCMsort,
compareTDCMsort, removeDuplicates, siemensCtKludge, intersliceDistanceSigned,
ensureSequentialSlicePositions), with readDICOMv sort-key initialization from
console/nii_dicom.cpp. Upstream commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.

Windows subgroup and duplicate order use the attributed UCRT scalar port.
The qualified Darwin build uses its own exchange order. The normal glibc merge
sort preserves input order for equal keys.
"""

from __future__ import annotations

import math
import platform
import sys
import zlib
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from pydicom.dataset import Dataset

from ..exceptions import UnsupportedInputError
from .darwin_sort import QUALIFIED_DARWIN_SORT, darwin_sort
from .layout import VolumeLayout, VolumeTiming
from .reader import manufacturer, protocol_name
from .timing import atof_text

f32 = np.float32
KNOWN_TIE_ORDER = QUALIFIED_DARWIN_SORT or sys.platform == "win32" or (
    sys.platform == "linux" and platform.libc_ver()[0] == "glibc"
)
FLOAT_EPSILON = np.finfo(np.float32).eps
SLICE_TOLERANCE = f32(0.2)


class CTSeries(list[Dataset]):
    """A list-compatible series carrying source messages and discarded inputs."""

    def __init__(self, datasets: Iterable[Dataset] = ()) -> None:
        super().__init__(datasets)
        self.warnings: list[str] = []
        self.messages: list[str] = []
        self.discarded_files: list[Path] = []
        self.slice_distances: list[float] | None = None
        self.tilt_failed = False
        self.layout = VolumeLayout(len(self))
        self.timing = VolumeTiming()


def crc32_text(value: object) -> int:
    """mz_crc32X's standard CRC32 result, independently tested with known vectors."""
    return zlib.crc32(str(value).encode("latin-1")) & 0xFFFFFFFF


def is_xray(ds: Dataset) -> bool:
    """readDICOMv sets isXRay on (0018,1152) when the parsed TE is zero."""
    return "Exposure" in ds and float(f32(ds.get("EchoTime", 0) or 0)) == 0


def series_crc(ds: Dataset) -> int:
    """readDICOMv: SeriesInstanceUID CRC, falling back if it is zero."""
    override = getattr(ds, "_dcm2niix_series_crc", None)
    if override is not None:
        return int(override)
    crc = crc32_text(ds.get("SeriesInstanceUID", ""))
    if crc == 0:
        crc = max(1, int(ds.get("SeriesNumber", -1))) & 0xFFFFFFFF
    return crc


def study_datetime(ds: Dataset) -> float:
    """readDICOMv: C double date*1000000 + time (including rounding at that size)."""
    return atof_text(ds.get("StudyDate", 0)) * 1000000.0 + atof_text(ds.get("StudyTime", 0))


def nominal_slice_spacing(ds: Dataset) -> np.float32:
    """readDICOMv's initialized thickness, positive spacing override and fallback."""
    thickness = f32(ds.get("SliceThickness", 1) or 0)
    spacing = f32(ds.get("SpacingBetweenSlices", 0) or 0)
    if spacing > 0:
        thickness = spacing
    if not math.isfinite(float(thickness)):
        raise UnsupportedInputError("nonfinite nominal slice thickness is not yet implemented")
    return f32(1) if thickness < FLOAT_EPSILON else thickness


def same_ct_set(first: Dataset, second: Dataset, messages: list[str], emitted: set[str],
                changes: set[str] | None = None, *, merge: int = 2, merge_dynamic: bool = True,
                warnings: list[str] | None = None, verbosity: int = 0) -> bool:
    """isSameSet default auto-merge CT branch, following the upstream check order.

    The caller must first partition on series CRC, as the active non-myBubbleSort
    nii_loadDir branch does. Study UID variation alone does not split CT slices.
    """
    from .filters import is_derived

    def report_once(key: str, message: str) -> None:
        if key not in emitted:
            emitted.add(key)
            messages.append(message)

    different_vendor = manufacturer(first) != manufacturer(second)
    different_modality = first.Modality != second.Modality
    different_derived = is_derived(first) != is_derived(second)
    if verbosity and int(first.SeriesNumber) == int(second.SeriesNumber):
        for differs, field in ((different_vendor, "manufacturer"), (different_modality, "modality"),
                               (different_derived, "derived")):
            if differs:
                report_once(field + "Varies", f"Volumes not stacked: {field} varies.")
    if different_vendor or different_modality or different_derived:
        return False
    dynamic = (merge_dynamic and getattr(first, "_dcm2niix_stackable", False)
               and getattr(second, "_dcm2niix_stackable", False)
               and int(first.SeriesNumber) != int(second.SeriesNumber))
    early_dti = (manufacturer(first) == "Siemens" and protocol_name(first) == protocol_name(second)
                 and "_ep_b" in str(first.get("SequenceName", "")) and "_ep_b" in str(second.get("SequenceName", ""))
                 and any(version in str(first.get("SoftwareVersions", "")) for version in ("VB12", "VB13"))
                 and len(str(first.get("SoftwareVersions", ""))) > 4)
    if dynamic:
        report_once("forceStackSeries", "Volumes stacked despite varying series number (use '-m o' to turn off merging).")
    if early_dti:
        report_once("forceStackSeries", "Diffusion images stacked despite varying series number (early Siemens DTI).")
    if int(first.SeriesNumber) != int(second.SeriesNumber) and not (dynamic or early_dti):
        return False
    same_uid = len(str(first.get("StudyInstanceUID", ""))) > 1 and str(
        first.get("StudyInstanceUID", "")
    ) == str(second.get("StudyInstanceUID", ""))
    time1, time2 = study_datetime(first), study_datetime(second)
    same_time = abs(time1 - time2) <= 0.0001

    if not same_uid and not same_time:
        if merge_dynamic:
            report_once("studyUidVaries",
                        "Slices stacked despite Study Date/Time (0008,0020;0008,0030) "
                        f"and Study UID (0020,000E) variation {time1:12.12f} ~= {time2:12.12f}")
        else:
            report_once("studyUidVaries",
                        "Slices not stacked: Study Date/Time (0008,0020;0008,0030) "
                        f"and Study UID (0020,000E) varies {time1:12.12f} ~= {time2:12.12f}")
            return False
    if (int(first.Columns), int(first.Rows), int(first.get("NumberOfFrames", 1))) != (
        int(second.Columns),
        int(second.Rows),
        int(second.get("NumberOfFrames", 1)),
    ):
        report_once("dimensionVaries", "Slices not stacked: dimensions vary across slices")
        return False
    if not same_time:
        report_once(
            "dateTimeVaries",
            "Slices not stacked: Study Date/Time (0008,0020;0008,0030) "
            f"varies {time1:12.12f} ~= {time2:12.12f}",
        )
        return False
    # Upstream's comment calls this "CT auto merge", but its actual predicate
    # is d.isXRay. readDICOMv sets that only while reading Exposure with TE == 0.
    # Merely having Modality == CT is insufficient (regression grouping-01).
    xray = is_xray(first)
    if merge == 1 or (merge == 2 and xray):
        return True

    from ..mr.components import component_flags, echo_number

    flags1, flags2 = component_flags(first), component_flags(second)
    if ((flags1.imaginary, flags1.phase, flags1.real)
            != (flags2.imaginary, flags2.phase, flags2.real)):
        report_once("phaseVaries", "Slices not stacked: some are phase/real/imaginary/phase maps, others are not. "
                    f"Instances {int(first.InstanceNumber)} {int(second.InstanceNumber)}")
        if changes is not None:
            changes.add("component")
        return False

    def fvalue(ds: Dataset, name: str) -> np.float32:
        return f32(ds.get(name, 0) or 0)

    def same_float(a: np.float32, b: np.float32) -> bool:
        return bool(abs(float(f32(a - b))) <= FLOAT_EPSILON)

    tr1, tr2 = fvalue(first, "RepetitionTime"), fvalue(second, "RepetitionTime")
    if manufacturer(first) == "GE":
        from ..ge.protocol import repetition_time

        tr1, tr2 = f32(repetition_time(first)), f32(repetition_time(second))
    if not same_float(tr1, tr2):
        if manufacturer(first) == "Philips":
            from ..philips.acquisition import multiple_tr

            if multiple_tr(first):
                return False
        if changes is not None:
            changes.add("multi_echo")
        report_once(
            "echoVaries",
            f"Slices not stacked: TR varies ({tr1:g}, {tr2:g}, issue 641). "
            "Use 'merge 2D slices' option to force stacking",
        )
        return False
    if not same_float(fvalue(first, "FlipAngle"), fvalue(second, "FlipAngle")):
        if changes is not None:
            changes.add("multi_echo")
        # Preserve upstream's TR values in this flip-angle message.
        report_once(
            "echoVaries", f"Slices not stacked: flip angle varies ({tr1:g}, {tr2:g}, issue 646)."
        )
        return False
    te1, te2 = fvalue(first, "EchoTime"), fvalue(second, "EchoTime")
    if xray:
        te1 = fvalue(first, "Exposure")
    if te2 == 0 and "Exposure" in second:
        te2 = fvalue(second, "Exposure")
    echo1, echo2 = echo_number(first), echo_number(second)
    if not same_float(te1, te2) or echo1 != echo2:
        if changes is not None:
            changes.add("multi_echo")
        detail = (f"X-Ray Exposure varies (exposure {te1:g}, {te2:g}; number {echo1}, {echo2}). "
                  if xray else f"echo varies (TE {te1:g}, {te2:g}; echo {echo1}, {echo2}). ")
        report_once("echoVaries", "Slices not stacked: " + detail + "Use 'merge 2D slices' option to force stacking")
        return False
    if manufacturer(first) == "Philips" and float(first.get("TriggerTime", 0) or 0) != float(
        second.get("TriggerTime", 0) or 0
    ):
        from ..philips.asl import label_type

        if not label_type(first):
            report_once("triggerVaries", "Slices not stacked: trigger time varies")
            return False
    coil1, coil2 = str(first.get("ReceiveCoilName", "")), str(second.get("ReceiveCoilName", ""))
    if manufacturer(first) == "Siemens":
        from ..siemens.private import coil_name

        coil1, coil2 = coil_name(first), coil_name(second)
    if crc32_text(coil1) != crc32_text(coil2):
        if changes is not None:
            changes.add("coil")
        if merge_dynamic:
            report_once("coilVaries", f"Slices stacked despite coil variation '{coil1}' vs '{coil2}' (use '-m o' to turn off merging)")
        else:
            report_once("coilVaries", f"Slices not stacked: coil varies '{coil1}' vs '{coil2}'")
            return False
    name1, name2 = protocol_name(first), protocol_name(second)
    if name1 != name2:
        report_once(
            "nameVaries", f"Slices not stacked: protocol name varies '{name1}' != '{name2}'"
        )
        return False
    if not name1 and not name2 and "nameEmpty" not in emitted:
        emitted.add("nameEmpty")
        if warnings is not None:
            warnings.append("Empty protocol name(s) (0018,1030)")
    orientation1 = [f32(v) for v in first.ImageOrientationPatient]
    orientation2 = [f32(v) for v in second.ImageOrientationPatient]
    if any(abs(float(f32(a - b))) > 0.0001 for a, b in zip(orientation1, orientation2)):
        if changes is not None:
            changes.add("orientation")
        report_once(
            "orientVaries",
            "Slices not stacked: orientation varies (vNav or localizer?) ["
            + " ".join(format(v, "g") for v in orientation1)
            + "] != ["
            + " ".join(format(v, "g") for v in orientation2)
            + "]",
        )
        return False
    if verbosity and first.get("AcquisitionNumber", 0) != second.get("AcquisitionNumber", 0):
        report_once("acqNumVaries", "Slices stacked despite varying acquisition numbers "
                    "(if this is not desired recompile with 'mySegmentByAcq')")
    return True


def acquisition_milliseconds(ds: Dataset) -> int:
    """fillTDCMsort fallback: C truncation, round-half-away and uint32 wrapping."""
    time = float(ds.get("AcquisitionTime", 0) or 0)
    hour = math.trunc(time / 10000.0) & 0xFFFFFFFF
    remainder = time - hour * 10000.0
    minute = math.trunc(remainder / 100.0) & 0xFFFFFFFF
    remainder -= minute * 100.0
    milliseconds = (
        math.floor(remainder * 1000.0 + 0.5)
        if remainder >= 0
        else math.ceil(remainder * 1000.0 - 0.5)
    )
    return (milliseconds + hour * 3600000 + minute * 60000) & 0xFFFFFFFF


def sort_key(ds: Dataset) -> tuple[int, ...]:
    """readDICOMv dimension-tail injection followed by fillTDCMsort.

    Standard classic CTs have no DimensionIndexValues. Classic images carrying
    enhanced/private volume dimensions are deferred until their parser is ported.
    The instance UID here is the file-meta MediaStorageSOPInstanceUID, as upstream
    reads (0002,0003), rather than assuming it equals dataset SOPInstanceUID.
    """
    if ds.get("DimensionIndexValues") and not getattr(ds, "_dcm2niix_xa_multiframe", False):
        raise UnsupportedInputError("classic CT DimensionIndexValues sorting is not yet verified")
    for tag in (0x001910A2, 0x20051063, 0x20051413):
        if tag in ds:
            if tag == 0x001910A2 and manufacturer(ds) == "GE":
                continue
            # The Philips assignments follow the source dimension-tail
            # injection. Spatial repair consults them after the initial sort.
            if manufacturer(ds) == "Philips" and tag in (0x20051063, 0x20051413):
                from ..philips.asl import perfusion_image
                from ..philips.diffusion import is_classic_philips_dwi

                if tag == 0x20051063 or is_classic_philips_dwi(ds) or perfusion_image(ds):
                    continue
            raise UnsupportedInputError("private volume-number sorting is not yet implemented")
    dimensions = [0] * 8
    xa_dimensions = getattr(ds, "_dcm2niix_xa_sort_dimensions", ())
    if len(xa_dimensions) > 4:
        raise UnsupportedInputError("Siemens XA20 additional sort dimensions are unverified")
    dimensions[:len(xa_dimensions)] = xa_dimensions
    if manufacturer(ds) == "GE" and 0x001910A2 in ds:
        from ..ge.private import binary_value

        raw_run = int(binary_value(ds, 0x001910A2, "i", -1))
        if raw_run > 0:
            dimensions[4] = raw_run & 0xFFFFFFFF
    dimensions[5] = crc32_text(
        getattr(ds, "file_meta", Dataset()).get("MediaStorageSOPInstanceUID", "")
    )
    dimensions[6] = int(ds.get("EchoNumbers", 0) or 0) & 0xFFFFFFFF
    dimensions[7] = crc32_text(ds.get("SeriesInstanceUID", ""))
    if dimensions[7] == 0:
        dimensions[7] = acquisition_milliseconds(ds)
    image = ((int(ds.SeriesNumber) << 32) + int(ds.InstanceNumber)) & 0xFFFFFFFFFFFFFFFF
    return (image, *dimensions)


def remove_duplicates(series: CTSeries, verbosity: int = 0) -> None:
    """removeDuplicates for byte-identical inputs, preserving its exact message."""
    if len(series) < 2:
        return
    kept = [series[0]]
    previous_key = sort_key(series[0])
    removed = 0
    for previous, ds in zip(series, series[1:]):
        key = sort_key(ds)
        if key == previous_key:
            previous_path, path = Path(str(kept[-1].filename)), Path(str(ds.filename))
            if not KNOWN_TIE_ORDER and previous_path.read_bytes() != path.read_bytes():
                raise UnsupportedInputError(
                    "different DICOM bytes share the same upstream duplicate key; qsort tie selection is unverified"
                )
            removed += 1
            series.discarded_files.append(path)
            if verbosity:
                series.messages.append(f"\t{previous.filename}\t=\t{ds.filename}")
        else:
            kept.append(ds)
        previous_key = key
    series[:] = kept
    if removed:
        suffix = "Duplicates removed." if verbosity else "DUPLICATES REMOVED."
        series.messages.append(f"{removed} images have identical time, series, acquisition and instance values. {suffix}")


def interslice_distance_signed(first: Dataset, second: Dataset) -> np.float32:
    """intersliceDistanceSigned for zero tilt: scalar float products and sums."""
    delta = [
        f32(f32(b) - f32(a))
        for a, b in zip(first.ImagePositionPatient, second.ImagePositionPatient)
    ]
    squared = f32(f32(delta[0] * delta[0] + delta[1] * delta[1]) + delta[2] * delta[2])
    length = f32(math.sqrt(float(squared)))
    if abs(float(length)) <= FLOAT_EPSILON:
        return length
    from ..geometry.tilt import gantry_tilt

    angle = gantry_tilt(first)
    if angle != 0:
        length = f32(float(length) * math.cos(float(angle) * math.pi / 180))
    u = [f32(x) for x in first.ImageOrientationPatient[:3]]
    v = [f32(x) for x in first.ImageOrientationPatient[3:]]
    normal = [
        f32(u[1] * v[2] - v[1] * u[2]),
        f32(-u[0] * v[2] + v[0] * u[2]),
        f32(u[0] * v[1] - v[0] * u[1]),
    ]
    dot = f32(f32(normal[0] * delta[0] + delta[1] * normal[1]) + delta[2] * normal[2])
    return f32(-length) if dot < 0 else length


def siemens_ct_kludge(series: CTSeries) -> None:
    """siemensCtKludge: truncate appended out-of-order Siemens/TR=0 images."""
    from .reader import interslice_distance

    if len(series) < 2 or manufacturer(series[0]) != "Siemens":
        return
    if abs(float(f32(series[0].get("RepetitionTime", 0)))) > FLOAT_EPSILON:
        return
    previous = f32(0)
    for index in range(1, len(series)):
        distance = f32(interslice_distance(series[0], series[index]))
        if abs(float(distance)) > FLOAT_EPSILON and distance < previous:
            series.messages.append(
                "Slices skipped: image position not sequential, admonish your vendor (Siemens OOG?)"
            )
            series.discarded_files.extend(Path(str(ds.filename)) for ds in series[index:])
            del series[index:]
            return
        previous = distance


def ensure_sequential_slice_positions(series: CTSeries, *, early: bool = False) -> None:
    """ensureSequentialSlicePositions's single-volume, ordinary-CT branch.

    Already consistent ascending *or descending* order is preserved. Repairs
    sort signed distance from the initial slice, with source index tie breaking.
    Repeated spatial positions and temporal/private volume cases remain rejected.
    """
    if len(series) < 3:
        return
    distance = interslice_distance_signed(series[0], series[1])
    if not early and abs(float(distance)) <= FLOAT_EPSILON:
        return  # saveDcm2Nii does not call this routine when its initial dx is 0.
    sequential = True
    for index in range(1, len(series)):
        current = interslice_distance_signed(series[index - 1], series[index])
        if not abs(float(f32(distance - current))) <= float(SLICE_TOLERANCE):
            sequential = False
    if sequential:
        return
    # At this point 4D interpretation would require the preceding repeated-position
    # dimension inference. Do not masquerade that branch as a 3D reordering.
    positions = [tuple(float(f32(v)) for v in ds.ImagePositionPatient) for ds in series]
    if len(set(positions)) != len(positions):
        raise UnsupportedInputError("repeated slice positions / 4D CT is not yet implemented")
    series.warnings.append("Instance Number (0020,0013) order is not spatial.")
    first = series[0]
    use_frame_time = float(f32(first.get("FrameReferenceTime", -1))) >= 0
    if use_frame_time:
        series.warnings.append("Reordering volumes based on FrameReferenceTime (0054,1300; issue 577)")
    ordering = [
        (int(f32(ds.get("FrameReferenceTime", -1))) if use_frame_time else 0,
         float(interslice_distance_signed(first, ds)), index, ds) for index, ds in enumerate(series)
    ]
    if any(math.isnan(item[1]) for item in ordering):
        # compareTFloatSort falls through to its index comparison when either
        # position is NaN. A tuple key does not provide this ordering.
        from functools import cmp_to_key

        def compare(left, right):
            if left[0] != right[0]:
                return left[0] - right[0]
            if left[1] < right[1]:
                return -1
            if left[1] > right[1]:
                return 1
            return left[2] - right[2]

        _sort_datasets(ordering, cmp_to_key(compare))
    else:
        ordering.sort(key=lambda item: item[:3])
    series[:] = [item[3] for item in ordering]


def thickness_messages(datasets: Iterable[Dataset]) -> list[str]:
    """nii_dicom2nii's per-input nominal slice-thickness diagnostic."""
    messages = []
    for ds in datasets:
        thickness = f32(ds.get("SliceThickness", 1) or 0)
        spacing = f32(ds.get("SpacingBetweenSlices", 0) or 0)
        if spacing > 0:
            thickness = spacing
        if thickness < FLOAT_EPSILON:
            messages.append("Unable to determine slice thickness: please check voxel size")
    return messages


def detect_nonuniform_spacing(series: CTSeries) -> None:
    """saveDcm2Nii's ordinary 3D spacing detection after ordering repair."""
    from .reader import interslice_distance

    if len(series) < 3 or series[0].Modality != "CT" or series.layout.is_4d:
        return
    distance = f32(interslice_distance(series[0], series[1]))
    varies = any(
        abs(float(f32(distance - f32(interslice_distance(series[index - 1], series[index])))))
        > float(SLICE_TOLERANCE)
        for index in range(1, len(series))
    )
    if not varies:
        return
    series.slice_distances = [0.0] + [interslice_distance(series[0], ds) for ds in series[1:]]
    series.warnings.append(
        "Interslice distance varies in this volume (incompatible with NIfTI format)."
    )
    first_number = int(series[0].InstanceNumber)
    last_number = int(series[-1].InstanceNumber)
    number_range = 1 + abs(last_number - first_number)
    if number_range > 1 and number_range != len(series):
        series.warnings.append(
            f"Missing images? Expected {len(series)} images, but instance number (0020,0013) ranges from {first_number} to {last_number}"
        )


T = TypeVar("T")


def _sort_datasets(datasets: list[T], key: Callable[[T], Any]) -> None:
    if sys.platform == "win32":
        from .ucrt_sort import ucrt_sort

        ucrt_sort(datasets, key)
    elif QUALIFIED_DARWIN_SORT:
        darwin_sort(datasets, key)
    else:
        datasets.sort(key=key)


def group_classic_ct(datasets: list[Dataset], *, merge: int = 2, merge_dynamic: bool = True,
                     verbosity: int = 0) -> list[CTSeries]:
    """nii_loadDir's active CRC-partitioned default CT grouping path."""
    ordered = list(datasets)
    _sort_datasets(ordered, series_crc)
    converted = [False] * len(ordered)
    groups: list[CTSeries] = []
    emitted: set[str] = set()
    for index, first in enumerate(ordered):
        if converted[index]:
            continue
        group = CTSeries()
        crc = series_crc(first)
        matching_crc_count = 0
        subgroup_changes: set[str] = set()
        last_index = index
        for other_index in range(index, len(ordered)):
            other = ordered[other_index]
            if series_crc(other) != crc:
                break
            matching_crc_count += 1
            last_index = other_index
            changes: set[str] = set()
            if same_ct_set(first, other, group.messages, emitted, changes, merge=merge,
                           merge_dynamic=merge_dynamic, warnings=group.warnings, verbosity=verbosity):
                converted[other_index] = True
                group.append(other)
            subgroup_changes.update(changes)
        if len(group) != matching_crc_count and not KNOWN_TIE_ORDER:
            raise UnsupportedInputError(
                "same SeriesInstanceUID splits into acquisition groups; platform qsort tie-dependent output order is unverified"
            )
        for remaining in ordered[index:last_index + 1]:
            if "multi_echo" in subgroup_changes:
                remaining._dcm2niix_multi_echo = True
            if "coil" in subgroup_changes:
                remaining._dcm2niix_coil_varies = True
            if "orientation" in subgroup_changes:
                remaining._dcm2niix_nonparallel = True
        group.messages.extend(thickness_messages(group))
        _sort_datasets(group, sort_key)
        remove_duplicates(group, verbosity)
        from ..geometry.tilt import prepare_tilt

        if not prepare_tilt(group, verbosity):
            group.tilt_failed = True
            groups.append(group)
            continue
        siemens_ct_kludge(group)
        if group[0].Modality == "MR":
            from ..siemens.csa import read_csa

            if getattr(group[0], "_dcm2niix_xa_multiframe", False) or getattr(group[0], "_dcm2niix_uih_grid", 0):
                group.layout = VolumeLayout(1, len(group))
                groups.append(group)
                continue
            csa = read_csa(group[0])
            if csa is not None and csa.mosaic_slices > 1:
                # Source hdr0.dim[3] already describes a mosaic volume. Its
                # nConvert files populate dim4 without classic slice inference.
                group.layout = VolumeLayout(1, len(group))
                groups.append(group)
                continue
        from .layout import (
            check_time_order,
            ct_timing_warnings,
            estimate_volume_timing,
            infer_layout,
            order_volumes,
        )

        group.layout = infer_layout(group)
        if group.layout.is_4d:
            early_repair = manufacturer(group[0]) == "Philips" or (
                group[0].Modality == "PT" and float(f32(group[0].get("FrameReferenceTime", -1))) >= 0
            )
            if early_repair:
                order_volumes(group)
            group.timing = estimate_volume_timing(group)
            if (not early_repair or group[0].Modality == "PT" and group.layout.spatial_slices >= 3
                    and any(getattr(ds, "_dcm2niix_missing_position", False) for ds in group)):
                order_volumes(group)
            check_time_order(group)
            ct_timing_warnings(group)
        else:
            if group[0].Modality == "PT" and float(f32(group[0].get("FrameReferenceTime", -1))) >= 0:
                ensure_sequential_slice_positions(group, early=True)
            ensure_sequential_slice_positions(group)
        detect_nonuniform_spacing(group)
        groups.append(group)
    return groups
