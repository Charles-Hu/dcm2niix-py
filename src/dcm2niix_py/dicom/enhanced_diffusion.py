"""Public linear diffusion encoding in Philips, Canon and Siemens XA Enhanced MR.

Source: console/nii_dicom.cpp::readDICOMx, set_orientation0018_9089 and
console/nii_dicom_batch.cpp::nii_saveDTI, siemensPhilipsCorrectBvecs.
Upstream commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

import math

import numpy as np
from pydicom.dataset import Dataset

from ..diffusion import DiffusionOutput, gradient_sidecars
from ..exceptions import UnsupportedInputError
from .classic_diffusion import collect
from .numeric import multi_doubles

Gradient = tuple[float, float, float, float]
_DIFFUSION_FIELDS = {
    "DiffusionDirectionality",
    "DiffusionBValue",
    "DiffusionGradientDirectionSequence",
    "DiffusionBMatrixSequence",
}


def _gradient(frame: Dataset) -> Gradient:
    macros = frame.get("MRDiffusionSequence", [])
    if len(macros) != 1 or any(el.keyword not in _DIFFUSION_FIELDS for el in macros[0]):
        raise UnsupportedInputError("unverified Enhanced MR diffusion functional group")
    diffusion = macros[0]
    philips = str(frame.get("Manufacturer", ""))[:2].upper() == "PH"
    directionality = diffusion.get("DiffusionDirectionality")
    isotropic = philips and directionality == "ISOTROPIC"
    # readDICOMx's Bruker-specific matrix callbacks do not alter the indexed
    # per-frame public vector for the admitted Philips, Canon and Siemens paths.
    # Indexed non-XA volumes take vRL/AP/FH directly from the public vector.
    # set_directionality0018_9075 affects the separate TVolumeDiffusion
    # collector; only the exact Philips ISOTROPIC marker overrides these fields.
    if "DiffusionBValue" not in diffusion:
        raise UnsupportedInputError(
            "Enhanced MR requires explicit b-values and linear diffusion encoding"
        )
    endian = ">" if str(getattr(frame, "file_meta", {}).get("TransferSyntaxUID", "")) == "1.2.840.10008.1.2.2" else "<"
    b = float(multi_doubles(diffusion, 0x00189087, 1, endian=endian)[0])
    directions = diffusion.get("DiffusionGradientDirectionSequence", [])
    if not math.isfinite(b) or b < 0 or len(directions) > 1:
        raise UnsupportedInputError("invalid Enhanced MR gradient or b-value")
    if directions and (
        len(directions[0]) != 1 or "DiffusionGradientOrientation" not in directions[0]
    ):
        raise UnsupportedInputError("unverified Enhanced MR direction item")
    vector = multi_doubles(directions[0], 0x00189089, 3, endian=endian) if directions else []
    if isotropic:
        # readDICOMx sets B0Philips and all three private components at the
        # end of this functional group, including when its reported b is 0.
        return (2000.0, 0.0, 0.0, 0.0)
    if b == 0 or not vector:
        # readDICOMx resets vRL/AP/FH to zero after each indexed frame.
        return (b, 0.0, 0.0, 0.0)
    if len(vector) != 3 or not all(math.isfinite(float(v)) for v in vector):
        raise UnsupportedInputError("Enhanced MR requires a three-component gradient direction")
    x, y, z = (float(np.float32(v)) for v in vector)
    return (b, x, y, z)


def read_gradients(frames: list[Dataset], spatial: int, *, xa_source: Dataset | None = None) -> tuple[Gradient, ...]:
    """Read the first sorted frame at each volume, as in readDICOMx."""
    if not any("MRDiffusionSequence" in f for f in frames):
        return ()
    first = frames[0]
    if (
        (str(first.get("Manufacturer", ""))[:2].upper() not in ("PH", "CA")
         and not getattr(first, "_dcm2niix_xa_multiframe", False))
        or first.get("MRAcquisitionType") != "2D"
    ):
        raise UnsupportedInputError(
            "Enhanced MR diffusion is verified for 2D Philips and Canon series"
        )
    marked = (
        "DIFFUSION" in first.get("ImageType", []) or first.get("AcquisitionContrast") == "DIFFUSION"
    )
    if not marked:
        raise UnsupportedInputError("unverified Enhanced MR diffusion identification")
    if xa_source is not None:
        # XA stores one volume in each object. The first patient position can
        # arm an unfinished record that the next frame's direction completes.
        b, x, y, z = collect(xa_source, vendor="Siemens", xa_frames=True).gradient
        return ((float(b), float(x), float(y), float(z)),)
    return tuple(_gradient(frame) for frame in frames[::spatial])


def write_gradients(
    first: Dataset, gradients: tuple[Gradient, ...], flip_y: bool, bids: bool
) -> DiffusionOutput:
    """Return output files and diagnostics after the source's BIDS-only gate."""
    vectors = [[np.float32(value) for value in direction] for direction in gradients]
    philips = str(first.Manufacturer)[:2].upper() == "PH"
    return gradient_sidecars(
        first,
        vectors,
        all_b0=getattr(first, "_dcm2niix_subgroup_all_b0", len(gradients) == 1),
        threshold=6.0,
        negative_determinant=False,
        flip_y=flip_y,
        bids=bids,
        warn_philips_orientation=philips and 0x2001100B not in first,
        adc_mode="philips" if philips else None,
    )
