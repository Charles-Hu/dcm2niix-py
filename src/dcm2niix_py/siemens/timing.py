"""Siemens CSA checkSliceTiming first/second image repair from pinned source.

Source console/nii_dicom_batch.cpp::checkSliceTiming and
console/nii_dicom.cpp::headerDcm2Nii2 at
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

from collections.abc import Sequence
from copy import deepcopy

import numpy as np
from pydicom.dataset import Dataset

from .csa import CSAState, read_csa

F32 = np.float32


def corrected_csa(slices: Sequence[Dataset], spatial: int | None = None) -> tuple[CSAState | None, list[str]]:
    first = read_csa(slices[0])
    if first is None:
        return None, []
    state = deepcopy(first)
    second = read_csa(slices[1] if len(slices) > 1 else slices[0]) or CSAState()
    if state.slice_order == 0:
        state.slice_order = second.slice_order
    warnings = state.warnings.copy()
    times = list(state.slice_times)
    if len(times) < 2:
        return state, warnings
    if state.negative_slice_times:
        warnings.append("Adjusting for negative MosaicRefAcqTimes (issue 271).")
    minimum, maximum = min(times), max(times)
    alternate = list(second.slice_times) + [-1.0] * max(0, len(times) - len(second.slice_times))
    other_min, other_max = min(alternate[:len(times)]), max(alternate[:len(times)])
    tr = float(F32(slices[0].get("RepetitionTime", 0)))
    issue870 = abs(float(F32(F32(maximum - minimum) - F32(other_max - other_min)))) > 0.0001
    if other_min < 0 and other_max < 0:
        if F32(maximum - minimum) > tr:
            warnings.append(f"Issue797: Check slice timing range {minimum:g}..{maximum:g}, TA= {float(F32(maximum-minimum)):g}, TR={tr:g} ms)")
        issue870 = False
    if minimum != maximum and maximum <= tr and not issue870:
        return state, warnings
    if minimum == maximum and (slices[0].get("MRAcquisitionType") == "3D" or state.multiband == state.mosaic_slices):
        return state, warnings
    if "SBRef" in str(slices[0].get("SeriesDescription", "")):
        return state, warnings
    count = spatial if spatial is not None else state.mosaic_slices
    if count and len(slices) == count * (len(slices) // count) and 0 < F32(maximum - minimum) <= tr:
        # This source condition applies to classic spatial slices, not normal
        # mosaics (whose file count is the number of volumes).
        if state.mosaic_slices < 2:
            return state, warnings
    if issue870:
        warnings.extend([
            f"Issue870: Slice timing range of first volume: range {minimum:g}..{maximum:g}, TA= {float(F32(maximum-minimum)):g}, TR={tr:g} ms)",
            f"Issue870: Slice timing range of 2nd volume: range {other_min:g}..{other_max:g}, TA= {float(F32(other_max-other_min)):g}, TR={tr:g} ms)",
        ])
    multiband = 0
    if other_min < other_max and other_min > 0 and F32(other_max - other_min) <= tr:
        alternate = [float(F32(F32(v) - F32(other_min))) for v in alternate[:len(times)]]
        multiband = sum(abs(v) <= 0.0001 for v in alternate)
        other_max = float(F32(F32(other_max) - F32(other_min)))
        other_min = 0
    if other_min < 0:
        warnings.append(f"Siemens MoCo? Bogus slice timing (range {other_min:g}..{other_max:g}, TR={tr:g} seconds)")
        return state, warnings
    if other_min == other_max or other_max >= tr:
        warnings.append(f"Slice timing appears corrupted (range {other_min:g}..{other_max:g}, TR={tr:g} ms)")
        return state, warnings
    state.slice_times = tuple(alternate[:len(second.slice_times)])
    if multiband > 1 and multiband > second.multiband:
        warnings.append(f"Issue870 ParallelReductionFactorOutOfPlane estimated as {multiband} but DICOM reports {second.multiband}")
        second.multiband = multiband
    state.multiband = second.multiband
    return state, warnings
