"""Siemens classic mosaic tile and geometry source ports.

Sources console/nii_dicom.cpp::nii_demosaic, set_nii_header_x,
headerDcm2Nii/headerDcm2Nii2; console/nifti1_io_core.cpp::nifti_mat44_mul,
commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt. Only admitted Siemens grayscale mosaics;
no interpolation or generic image canonicalization.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import nibabel as nib
import numpy as np
from numpy.typing import NDArray
from pydicom.dataset import Dataset

from ..exceptions import UnsupportedInputError
from ..geometry.core import dicom2mat, flip_affine, mat33_determ, mat44_to_quatern
from ..nifti.header import build_ct_header
from .csa import CSAState


def validate_mosaic(ds: Dataset, state: CSAState) -> None:
    if str(ds.MRAcquisitionType) != "2D":
        raise UnsupportedInputError("3D-acquired Siemens mosaics are not yet implemented")
    if state.mosaic_slices < 2 or state.mosaic_slices > 1023:
        raise UnsupportedInputError("Siemens mosaic requires 2..1023 slices")
    grid = math.ceil(math.sqrt(state.mosaic_slices))
    if int(ds.Rows) % grid or int(ds.Columns) % grid:
        raise UnsupportedInputError("Siemens mosaic tile dimensions must divide the image grid")
    if state.slice_times and len(state.slice_times) != state.mosaic_slices:
        raise UnsupportedInputError("Siemens CSA slice-time count does not match mosaic count")
    if state.phase_positive not in (-1, 0, 1):
        raise UnsupportedInputError("invalid Siemens phase-encoding polarity")
    if any(element.tag.group in range(0x6000, 0x6020, 2) for element in ds):
        raise UnsupportedInputError("overlays on Siemens mosaics are not yet implemented")


def split_mosaic(voxels: NDArray[Any], slices: int, *, rectangular: bool = False) -> NDArray[Any]:
    """nii_demosaic row/column extraction from one native XY tile grid."""
    if voxels.ndim != 3:
        raise UnsupportedInputError("mosaic extraction requires native XY-file data")
    grid = math.ceil(math.sqrt(slices))
    grid_rows = math.ceil(slices / grid) if rectangular else grid
    columns, rows = voxels.shape[0] // grid, voxels.shape[1] // grid_rows
    volumes = voxels.shape[2]
    result = np.empty((columns, rows, slices, volumes), dtype=voxels.dtype, order="F")
    for volume in range(volumes):
        column = row = 0
        for z in range(slices):
            for y in range(rows):
                for x in range(columns):
                    result[x, y, z, volume] = voxels[column * columns + x, row * rows + y, volume]
            column += 1
            if column >= grid:
                row += 1
                column = 0
    return result if volumes > 1 else result[:, :, :, 0]


def validate_mosaic_series(slices: Sequence[Dataset]) -> list[CSAState]:
    from .csa import read_csa

    states: list[CSAState] = []
    for ds in slices:
        state = read_csa(ds)
        if state is None:
            raise UnsupportedInputError("mosaic series contains an image without CSA metadata")
        validate_mosaic(ds, state)
        if states:
            for key in ("mosaic_slices", "slice_normal", "protocol_slice_number",
                        "phase_positive", "bandwidth_per_pixel_phase"):
                if getattr(state, key) != getattr(states[0], key):
                    raise UnsupportedInputError(f"varying Siemens mosaic {key} is not yet implemented")
        states.append(state)
    return states


def build_mosaic_header(ds: Dataset, state: CSAState, dtype: Any,
                       slope: float | None = None, intercept: float | None = None,
                       flip_y: bool = True, volumes: int = 1) -> tuple[nib.Nifti1Header, bool]:
    grid = math.ceil(math.sqrt(state.mosaic_slices))
    shape = (int(ds.Columns) // grid, int(ds.Rows) // grid, state.mosaic_slices)
    spacing_z = float(np.float32(ds.get("SpacingBetweenSlices", ds.get("SliceThickness", 1))))
    # Reuse attributed common header fields; replace the singleton transform
    # with the source mosaic branch below, which has a distinct origin formula.
    header, _ = build_ct_header(ds, ds, (shape[0], shape[1], 1), spacing_z, dtype,
                                slope=slope, intercept=intercept, flip_y=False)
    header["dim"][0], header["dim"][3] = 3, shape[2]
    if volumes > 1:
        header["dim"][0], header["dim"][4] = 4, volumes
    header["slice_code"] = state.slice_order
    description = bytes(header["descrip"]).rstrip(b"\0").decode("ascii")
    if state.phase_positive >= 0:
        description += f";phase={state.phase_positive}"
    if state.multiband > 1:
        description += f";mb={state.multiband}"
    header["descrip"] = description.encode("ascii")[:79]
    affine = dicom2mat(ds.ImageOrientationPatient, ds.ImagePositionPatient,
                       [float(ds.PixelSpacing[1]), float(ds.PixelSpacing[0]), spacing_z])
    factor_x = (int(ds.Columns) - int(ds.Columns) / float(grid)) / 2.0
    factor_y = (int(ds.Rows) - int(ds.Rows) / float(grid)) / 2.0
    for i in range(3):
        affine[i, 3] = np.float32(float(affine[i, 0]) * factor_x
                                 + float(affine[i, 1]) * factor_y + float(affine[i, 3]))
    for i in range(2):
        for j in range(4):
            affine[i, j] = -affine[i, j]
    normal_matrix = np.array([[ds.ImageOrientationPatient[i], ds.ImageOrientationPatient[i + 3],
                               state.slice_normal[i]] for i in range(3)], dtype=np.float32)
    if mat33_determ(normal_matrix) < 0:
        reflection = np.eye(4, dtype=np.float32)
        reflection[2, 2] = -1
        transformed = np.empty((4, 4), dtype=np.float32)
        for i in range(4):
            for j in range(4):
                products = [np.float32(affine[i, k] * reflection[k, j]) for k in range(4)]
                transformed[i, j] = np.float32(np.float32(np.float32(products[0] + products[1])
                                                         + products[2]) + products[3])
        affine = transformed
    flip_z = state.protocol_slice_number > 1
    if flip_z:
        affine = flip_affine(affine, 2, shape[2])
    if flip_y:
        affine = flip_affine(affine, 1, shape[1])
    for i, key in enumerate(("srow_x", "srow_y", "srow_z")):
        header[key] = affine[i, :]
    quaternion = mat44_to_quatern(affine)
    for name, value in zip(("quatern_b", "quatern_c", "quatern_d", "qoffset_x", "qoffset_y", "qoffset_z"),
                           quaternion[:6], strict=True):
        header[name] = value
    header["pixdim"][0] = quaternion[-1]
    return header, flip_z
