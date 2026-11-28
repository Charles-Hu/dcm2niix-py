"""Classic non-mosaic Siemens CSA MR/DWI branches from pinned dcm2niix.

Source console/nii_dicom.cpp::readDICOMv, readCSAImageHeader and
console/nii_dicom_batch.cpp::nii_saveDTI, sliceTimingSiemens2D at
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

from collections.abc import Sequence

from pydicom.dataset import Dataset

from ..dicom.layout import same_position
from ..diffusion import EPSILON, F32, DiffusionOutput, gradient_sidecars
from ..exceptions import UnsupportedInputError
from .csa import CSAState, read_csa


def is_classic_csa(ds: Dataset) -> bool:
    if (str(ds.get("SOPClassUID", "")) != "1.2.840.10008.5.1.4.1.1.4"
            or str(ds.get("Manufacturer", ""))[:2].upper() not in ("SI", "CP")):
        return False
    state = read_csa(ds)
    return state is not None and state.mosaic_slices < 2


def validate_classic_csa(ds: Dataset, state: CSAState) -> None:
    from .ascii import read_ascii
    from .structural import is_b1map, is_structural

    sequence = (str(ds.get("SequenceName", "")) + " " + str(ds.get("PulseSequenceName", ""))).lower()
    if is_structural(ds):
        sequence = sequence.replace("mp2rage", "").replace("wip925", "")
    if is_b1map(ds):
        sequence = sequence.replace("b1map", "")
    ascii_state = read_ascii(ds)
    if ascii_state is not None and "gre_field_mapping" in ascii_state.string("tSequenceFileName"):
        sequence = sequence.replace("fm2d", "")
    if ascii_state is not None:
        from .asl import sequence as asl_sequence

        asl = asl_sequence(ascii_state)
        if asl:
            sequence = sequence.replace(asl.lower(), "")
    if any(part in sequence for part in ("asl", "trufi", "fl2d1", "haste", "fm2d", "b1map", "b0map", "mp2rage", "wip925", "tof", "scout")):
        raise UnsupportedInputError("advanced classic Siemens CSA sequence is not yet implemented")
    if state.phase_positive not in (-1, 0, 1):
        raise UnsupportedInputError("invalid Siemens classic phase-encoding polarity")
    if state.warnings:
        raise UnsupportedInputError("classic CSA per-file parser warnings are not yet verified")
    if state.slice_times and max(state.slice_times) > float(F32(ds.get("RepetitionTime", 0))):
        raise UnsupportedInputError("classic CSA timing beyond TR requires unported rescue logic")


def classic_diffusion_sidecars(slices: Sequence[Dataset], spatial: int, *,
                               flip_y: bool = True, bids: bool = True) -> DiffusionOutput:
    states = [read_csa(ds) for ds in slices]
    if not states or states[0] is None:
        return DiffusionOutput()
    first = slices[0]
    flagged = ("_DIFFUSION_" in "_".join(str(v) for v in first.get("ImageType", []))
               or "DIFFUSION" in str(first.get("AcquisitionContrast", "")))
    if states[0].b_value is None and (
        not flagged or any(state is not None and abs(float(state.b_value or 0)) > EPSILON for state in states)
    ):
        return DiffusionOutput()
    vectors = []
    for ds, state in zip(slices, states, strict=True):
        if not same_position(first, ds):
            continue
        if state is None:
            raise UnsupportedInputError("mixed missing/present Siemens classic CSA diffusion")
        value = [F32(state.b_value or 0), *(F32(v) for v in state.diffusion_vector)]
        vectors.append(value)
    if not vectors or len(vectors) * spatial != len(slices):
        raise UnsupportedInputError("Siemens classic diffusion does not match the spatial volume layout")
    if states[0].b_value is None:
        vectors = [[F32(0)] * 4 for _ in vectors]
    all_b0 = flagged and (len(slices) == 1 or all(
        state is None or abs(float(state.b_value or 0)) <= EPSILON for state in states
    ))
    return gradient_sidecars(first, vectors, all_b0=all_b0, threshold=50,
                             negative_determinant=False, flip_y=flip_y, bids=bids,
                             allow_single_vector=len(slices) > 1, zero_epsilon=0.0001)
