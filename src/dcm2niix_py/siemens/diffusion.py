"""Siemens classic mosaic diffusion sidecar source branches.

Ports console/nii_dicom_batch.cpp::nii_saveDTI, siemensPhilipsCorrectBvecs;
console/nifti1_io_core.cpp::crossProduct, dotProduct, nifti_vect33_norm at
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt. Only Siemens CSA vectors, default unsorted
volume order, standard NIfTI output; no B-matrix/ADC removal/vendor substitution.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydicom.dataset import Dataset

from ..diffusion import EPSILON, F32, DiffusionOutput, gradient_sidecars
from ..geometry.core import mat33_determ
from .csa import read_csa


def diffusion_sidecars(
    slices: Sequence[Dataset], *, flip_y: bool = True, bids: bool = True
) -> DiffusionOutput:
    """Return extension->native-newline bytes plus source diagnostics.

    Call after JSON generation, only when not BIDS-only. `slices` contains one
    Siemens mosaic per output volume, in source order.
    """
    result = DiffusionOutput()
    states = [read_csa(ds) for ds in slices]
    if not states or states[0] is None:
        return result
    first = slices[0]
    is_diffusion = ("_DIFFUSION_" in "_".join(str(v) for v in first.get("ImageType", []))
                    or "DIFFUSION" in str(first.get("AcquisitionContrast", "")))
    if states[0].b_value is None and (
        not is_diffusion or any(state is not None and abs(float(state.b_value or 0)) > EPSILON for state in states)
    ):
        return result
    # The source's single-volume allB0 path examines dti4D->S[0] (zero default),
    # not the positive CSA B_value. This apparently surprising branch is exact.
    all_b0 = is_diffusion
    if len(slices) > 1:
        for state in states:
            if state is not None and abs(float(F32(state.b_value or 0))) > EPSILON:
                all_b0 = False
    vectors = [
        [F32(state.b_value or 0), *(F32(v) for v in state.diffusion_vector)]
        if state is not None
        else [F32(0)] * 4
        for state in states
    ]
    if states[0].b_value is None:
        vectors = [[F32(0)] * 4 for _ in vectors]
    state0 = states[0]
    assert state0 is not None
    matrix = np.array(
        [first.ImageOrientationPatient[:3], first.ImageOrientationPatient[3:], state0.slice_normal],
        dtype=np.float32,
    ).T
    # sliceTimingCore overrides the mosaic determinant direction with -1 for
    # reversed ProtocolSliceNumber, and nii_flipZ then changes that to +1.
    negative_determinant = bool(mat33_determ(matrix) < 0 and state0.protocol_slice_number <= 1)
    return gradient_sidecars(
        first,
        vectors,
        all_b0=all_b0,
        zero_epsilon=0.0001,
        threshold=50.0,
        negative_determinant=negative_determinant,
        flip_y=flip_y,
        bids=bids,
    )
