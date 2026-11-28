"""Classic per-slice intensity scaling, preserving upstream execution order.

Ports console/nii_dicom_batch.cpp::intensityScaleVaries/saveDcm2NiiCore and
console/nii_dicom.cpp::nii_iVaries/nii_loadImgXL at
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.

Enhanced per-frame arrays remain excluded. Classic private Philips scale-slope
variation alone does not trigger float conversion in the source. The first
slice's PhilipsPrecise pass follows any per-slice display-value conversion.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydicom.dataset import Dataset

from ..decoding.floating import FLOAT_WIDTHS, pixel_keyword
from ..exceptions import UnsupportedInputError
from .philips import ScalingState, _same_float, read_scaling


@dataclass(frozen=True)
class ScalingPlan:
    """Ordered per-file state plus the source's intensityScaleVaries decision."""

    states: tuple[ScalingState, ...]
    varies: bool
    header_state: ScalingState | None = None
    native_float: bool = False

    @property
    def first(self) -> ScalingState:
        return self.header_state or self.states[0]

    def nifti_parameters(self, precise: bool = True) -> tuple[float, float]:
        """nii_iVaries resets header scaling, then PhilipsPrecise may replace it."""
        if not self.varies or self.native_float:
            return self.first.nifti_parameters(precise)
        if precise and self.first.is_philips and self.first.scale_slope != 0:
            slope, intercept = self.first.nifti_parameters(True)
            if not (
                _same_float(slope, self.first.rescale_slope)
                and _same_float(intercept, self.first.rescale_intercept)
            ):
                return slope, intercept
        return 1.0, 0.0

    def apply(self, voxels: NDArray[Any]) -> NDArray[Any]:
        """nii_iVaries classic branch, before slice flips and integer masking.

        The caller supplies the raw source datatype from headerDcm2Nii. Each
        sample is first assigned to float32, then multiplied and offset with
        distinct float32 operations. No algebraic simplification is permitted.
        """
        # nii_loadImgXL skips nii_iVaries for both floating image tags. The
        # later information line still tests the original iVaries flag.
        if not self.varies or self.native_float:
            return voxels
        if voxels.ndim != 3 or voxels.shape[2] != len(self.states):
            raise ValueError("per-slice scaling requires matching XYZ voxel data")
        if voxels.dtype.kind not in "iu" or voxels.dtype.itemsize not in (1, 2, 4):
            raise UnsupportedInputError("varying scaling requires admitted integer source pixels")
        result = np.empty(voxels.shape, dtype=np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            for z, state in enumerate(self.states):
                slope, intercept = (
                    np.float32(state.rescale_slope),
                    np.float32(state.rescale_intercept),
                )
                for y in range(voxels.shape[1]):
                    for x in range(voxels.shape[0]):
                        result[x, y, z] = np.float32(voxels[x, y, z])
                        result[x, y, z] = (result[x, y, z] * slope) + intercept
        if not np.isfinite(result).all():
            raise UnsupportedInputError("nonfinite scaled voxel values are not yet verified")
        return result

    def information(self) -> list[str]:
        """saveDcm2NiiCore's classic scaling informational lines; no warnings."""
        messages = self.first.information()
        if self.varies:
            messages.append("Saving as 32-bit float (slope, intercept or bits allocated varies).")
        return messages


def scaling_plan(slices: Sequence[Dataset]) -> ScalingPlan:
    """intensityScaleVaries; private scale and RWV-only metadata are not triggers."""
    if not slices:
        raise ValueError("at least one DICOM slice is required")
    states = tuple(read_scaling(ds) for ds in slices)
    first = states[0]
    bits = int(slices[0].BitsAllocated)
    if any(int(ds.BitsAllocated) != bits for ds in slices[1:]):
        raise UnsupportedInputError("varying allocated bit widths are not yet implemented")
    varies = any(
        not _same_float(state.rescale_slope, first.rescale_slope)
        or not _same_float(state.rescale_intercept, first.rescale_intercept)
        for state in states[1:]
    )
    return ScalingPlan(states, varies, native_float=pixel_keyword(slices[0]) in FLOAT_WIDTHS)
