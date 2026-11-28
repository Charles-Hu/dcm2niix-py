"""Classic public MR diffusion and Bruker B-matrix callbacks from readDICOMx, set_bMatrix and _update_tvd.

Sources console/nii_dicom.cpp and console/nii_dicom_batch.cpp::nii_saveDTI,
siemensPhilipsCorrectBvecs, 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014–2021 Chris Rorden. BSD-3-Clause, see NOTICE.
"""

from collections.abc import Sequence

import numpy as np
from pydicom.dataset import Dataset

from ..diffusion import EPSILON, DiffusionOutput, gradient_sidecars
from ..exceptions import UnsupportedInputError
from .classic_diffusion import collect
from .layout import same_position
from .reader import manufacturer


def classic_diffusion(ds: Dataset) -> bool:
    if str(ds.get("SOPClassUID", "")) != "1.2.840.10008.5.1.4.1.1.4":
        return False
    vendor = manufacturer(ds)
    if vendor not in ("Bruker", "Hitachi", "Mediso", "Siemens"):
        return False
    if vendor == "Siemens" and 0x00291010 in ds:
        return False
    return any(tag in ds for tag in ("DiffusionBValue", "MRDiffusionSequence")) or (
        vendor == "Siemens" and 0x0019100C in ds
    )


def gradient(ds: Dataset) -> tuple[list[np.float32], bool]:
    """Decode one classic image, retaining the source's explicit gradient precedence."""
    if str(ds.MRAcquisitionType) != "2D":
        raise UnsupportedInputError("classic diffusion requires individual 2D images")
    records = collect(ds, vendor=manufacturer(ds))
    if records.last_b < 0:
        raise UnsupportedInputError("classic diffusion requires a nonnegative b value")
    return records.gradient, records.missing_vector


def sidecars(slices: Sequence[Dataset], spatial: int, flip_y: bool, bids: bool) -> DiffusionOutput:
    samples = [gradient(ds)[0] for ds in slices]
    first = slices[0]
    vectors = [sample for ds, sample in zip(slices, samples, strict=True) if same_position(first, ds)]
    if not vectors or len(vectors) * spatial != len(slices):
        raise UnsupportedInputError("classic diffusion does not match the spatial volume layout")
    embedded = collect(first, vendor=manufacturer(first)).vectors
    if len(embedded) > 1:
        vectors = embedded
    image = "_".join(str(v) for v in first.get("ImageType", []))
    flagged = "_DIFFUSION_" in image or "DIFFUSION" in str(first.get("AcquisitionContrast", ""))
    result = gradient_sidecars(first, vectors, all_b0=flagged and len(embedded) <= 1 and (
        len(slices) == 1 or all(abs(float(v[0])) <= EPSILON for v in samples)
    ), threshold=50 if manufacturer(first) == "Siemens" else 6, negative_determinant=False, flip_y=flip_y, bids=bids,
        allow_single_vector=len(slices) > 1, zero_epsilon=0.0001)
    if manufacturer(first) == "Bruker" and ".bval" in result.files and result.files != result.initial_zero_files:
        result.warnings.append("Bruker DTI support experimental (issue 265).")
    return result
