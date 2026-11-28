"""Philips classic diffusion from readDICOMx, _update_tvd and nii_saveDTI.

Source: console/nii_dicom.cpp and console/nii_dicom_batch.cpp, upstream
v1.0.20241211, commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

import sys
from collections.abc import Sequence

import numpy as np
from pydicom.dataset import Dataset

from ..dicom.classic_diffusion import collect
from ..dicom.layout import same_position
from ..diffusion import EPSILON, DiffusionOutput, gradient_sidecars
from ..exceptions import UnsupportedInputError
from .asl import perfusion_image, repeat_number

_PRIVATE_B = 0x20011003
_PRIVATE_AXES = (0x200510B0, 0x200510B1, 0x200510B2)
_ORIENTATION = 0x2001100B
PRIVATE_TAGS = {_PRIVATE_B, _ORIENTATION, 0x20011004, *_PRIVATE_AXES}
PEPOLAR_WARNING = (
    "Unable to estimate BIDS `_dir` for fmap epi as Philips DICOMs do not report phase encoding polarity"
)
_PUBLIC_B = 0x00189087
_DIFFUSION_GROUP = 0x00189117


def flagged_diffusion(ds: Dataset) -> bool:
    image_type = "_".join(str(i) for i in ds.get("ImageType", []))
    contrast = str(ds.get("AcquisitionContrast", ""))
    return "_DIFFUSION_" in image_type or "DIFFUSION" in contrast


def is_classic_philips_dwi(ds: Dataset) -> bool:
    return (
        str(ds.get("SOPClassUID", "")) == "1.2.840.10008.5.1.4.1.1.4"
        and str(ds.get("Manufacturer", ""))[:2].upper() == "PH"
        and not perfusion_image(ds)
        and (flagged_diffusion(ds) or any(tag in ds for tag in (_PRIVATE_B, _PUBLIC_B, _DIFFUSION_GROUP)))
    )


def pepolar_guess(ds: Dataset, spatial: int) -> bool:
    """setBidsPhilips branch immediately following diffusion and perfusion."""
    return (
        is_classic_philips_dwi(ds) and spatial >= 4 and not flagged_diffusion(ds)
        and "SEEPI" in str(ds.get("PulseSequenceName", ""))
        and "SK" in str(ds.get("SequenceVariant", ""))
        and "SE" in str(ds.get("ScanningSequence", ""))
    )


def gradient(ds: Dataset) -> tuple[bool, list[np.float32]]:
    """Preserve public/private callbacks in physical tag order."""
    records = collect(ds, vendor="Philips")
    return bool(records.last_b >= 0), records.gradient


def validate_philips_dwi(ds: Dataset) -> None:
    if ds.get("MRAcquisitionType", "") != "2D":
        raise UnsupportedInputError("Philips classic diffusion requires verified 2D imaging")
    gradient(ds)


def volume_indices(slices: Sequence[Dataset]) -> tuple[list[int], bool]:
    """readDICOMx rawDataRunNumber/phase and classic spatial repair (issue 546)."""
    # kMaxDTI4D is kMaxSlice2D; Linux has a smaller compiled constant.
    limit = 65535 if sys.platform.startswith("linux") else 131070
    runs, phases = [], []
    for ds in slices:
        run = repeat_number(ds)
        direction = int(ds[0x20051413].value) if 0x20051413 in ds else -1
        phase = max(
            (int(ds[tag].value) for tag in (0x20011008, 0x20051412) if tag in ds),
            default=-1,
        )
        if 0x20051596 in ds and int(ds[0x20051596].value) > 0:
            runs.append(int(ds[0x20051596].value))
            phases.append(0)
            continue
        _, vector = gradient(ds)
        if abs(float(vector[0])) > EPSILON and all(abs(float(v)) <= EPSILON for v in vector[1:]):
            direction = limit + 1
        runs.append(max(run, direction))
        phases.append(phase)
    maximum = max(runs)
    phase_varies = max(phases) > 1
    mixed = min(runs) < maximum and phase_varies
    indices = []
    for run, phase in zip(runs, phases, strict=True):
        if mixed:
            run += max(1, phase) * maximum
        elif phase_varies:
            run = max(1, phase)
        indices.append(maximum + 1 if run > limit else run)
    return indices, mixed


def philips_diffusion_sidecars(
    slices: Sequence[Dataset], spatial: int, *, flip_y: bool = True, bids: bool = True,
) -> DiffusionOutput:
    first = slices[0]
    samples = [gradient(ds) for ds in slices]
    vectors = [sample[1] for ds, sample in zip(slices, samples, strict=True) if same_position(first, ds)]
    if not vectors or len(vectors) * spatial != len(slices):
        raise UnsupportedInputError("Philips classic diffusion positions differ from the volume layout")
    all_b0 = flagged_diffusion(first) and (len(slices) == 1 or all(abs(s[1][0]) < EPSILON for s in samples))
    records = collect(first, vendor="Philips")
    # After Philips' R3.2.2 correction numDti is one. dti4D still
    # contains the first vector that was copied on the second completion.
    if len(records.vectors) > 1 and records.vectors[0][0] > 6:
        all_b0 = False
    if not samples[0][0]:
        if not all_b0:
            return DiffusionOutput()
        vectors = [[np.float32(0)] * 4 for _ in vectors]
    return gradient_sidecars(
        first, vectors, all_b0=all_b0, threshold=6.0, negative_determinant=False,
        flip_y=flip_y, bids=bids, allow_single_vector=len(slices) > 1,
        zero_epsilon=0.0001, warn_philips_orientation=_ORIENTATION not in first,
        adc_mode="philips",
    )
