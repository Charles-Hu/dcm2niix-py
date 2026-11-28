"""Restricted CT ports of headerDcm2Nii, headerDcm2Nii2, setQSForm and nii_saveNII.

Source: console/nii_dicom.cpp and console/nii_dicom_batch.cpp at upstream
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Raw word swapping follows the public-domain console/nifti1_io_core.cpp.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; retained license in
third_party_licenses. Internal gzip uses the scalar miniz 1.15 port.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from numpy.typing import NDArray
from pydicom.dataset import Dataset

from dcm2niix_py.dicom.grouping import is_xray, nominal_slice_spacing
from dcm2niix_py.dicom.reader import manufacturer
from dcm2niix_py.dicom.timing import acquisition_datetime
from dcm2niix_py.geometry.core import dicom_affine, flip_affine, mat44_to_quatern
from dcm2niix_py.nifti.miniz import gzip_nifti


def build_ct_header(
    first_dataset: Dataset,
    last_dataset: Dataset,
    shape: tuple[int, int, int],
    slice_spacing: float,
    dtype: Any,
    slope: float | None = None,
    intercept: float | None = None,
    flip_y: bool = True,
    acquisition_times: Sequence[float] | None = None,
) -> tuple[nib.Nifti1Header, bool]:
    """Build final classic CT header; return header and required Z data flip.

    Caller must use InstanceNumber ordering and reject unsupported image types.
    The header includes final Z and Y spatial flips; apply matching voxel flips
    before calling write_nifti. ``shape`` follows NIfTI XYZ indexing.
    """
    first = first_dataset
    spacing = [
        np.float32(first.PixelSpacing[1]),
        np.float32(first.PixelSpacing[0]),
        np.float32(slice_spacing),
    ]
    # saveDcm2Nii updates xyzMM[3] unconditionally, but updates header.pixdim[3]
    # only outside isSameFloatGE's 0.0001 threshold. Preserve that distinction.
    nominal_spacing = nominal_slice_spacing(first)
    header_spacing = nominal_spacing
    if spacing[2] > 0 and abs(spacing[2] - nominal_spacing) > 0.0001:
        header_spacing = spacing[2]
    # Start at exactly zero (nibabel's constructor defaults differ from upstream).
    header = nib.Nifti1Header(binaryblock=bytes(348), endianness="<", check=False)
    header["sizeof_hdr"] = 348
    header["regular"] = b"r"
    header["dim"] = [3, *shape, 1, 1, 1, 1]
    tr = float(np.float32(getattr(first, "RepetitionTime", 0)))
    if manufacturer(first) == "GE":
        from dcm2niix_py.ge.protocol import repetition_time

        tr = repetition_time(first)
    header["pixdim"] = [
        1,
        spacing[0],
        spacing[1],
        header_spacing,
        tr / 1000.0,
        0,
        0,
        0,
    ]
    header.set_data_dtype(dtype)
    header["vox_offset"] = 352
    header["scl_slope"] = float(getattr(first, "RescaleSlope", 1)) if slope is None else slope
    header["scl_inter"] = (
        float(getattr(first, "RescaleIntercept", 0)) if intercept is None else intercept
    )
    header["xyzt_units"] = 10
    header["magic"] = b"n+1\0"
    description = f"Time={acquisition_datetime(first)[1]:.3f}"
    classic_csa = None
    if manufacturer(first) == "Siemens":
        from dcm2niix_py.siemens.csa import read_csa

        parsed_csa = read_csa(first)
        if parsed_csa is not None and parsed_csa.mosaic_slices < 2:
            classic_csa = parsed_csa
            header["slice_code"] = classic_csa.slice_order
    if first.get("Modality") == "MR":
        te = first.get("Exposure" if is_xray(first) else "EchoTime", 0)
        description = f"TE={float(np.float32(te)):.2g};" + description
    if classic_csa is not None and classic_csa.phase_positive >= 0:
        description += f";phase={classic_csa.phase_positive}"
    if getattr(first, "_dcm2niix_xa_multiframe", False):
        from dcm2niix_py.siemens.xa import phase_positive

        polarity = phase_positive(first, -1)
        if polarity >= 0:
            description += f";phase={polarity}"
    if manufacturer(first) == "GE":
        from dcm2niix_py.ge.private import multiband, phase_polarity

        polarity = phase_polarity(first)
        if polarity >= 0:
            description += f";phase={1 if polarity == 0 else 0}"
        if multiband(first) > 1:
            description += f";mb={multiband(first)}"
    if manufacturer(first) == "UIH":
        from dcm2niix_py.uih import polarity as uih_polarity

        if uih_polarity(first) >= 0:
            description += f";phase={uih_polarity(first)}"
    # sliceTimingSiemens2D applies to CT as well as MRI. It compares its f32
    # CSA timing entries, including the first entry, to infer the count.
    simultaneous = classic_csa.multiband if classic_csa is not None else 0
    simultaneous = max(simultaneous, getattr(first, "_dcm2niix_xa_multiband", 0))
    if (
        str(getattr(first, "Manufacturer", ""))[:2].upper() in ("SI", "CP")
        and first.get("MRAcquisitionType") != "3D"
        and 1 < shape[2] < 1024
        and acquisition_times is not None
        and int(getattr(first, "_dcm2niix_frame_count", 1)) == 1
        and (classic_csa is None or not classic_csa.slice_times)
    ):
        first_time = np.float32(acquisition_times[0])
        simultaneous = max(simultaneous, sum(np.float32(value) == first_time for value in acquisition_times))
    if simultaneous > 1:
        description += f";mb={simultaneous}"
    header["descrip"] = description.encode("ascii")[:79]
    comments = str(getattr(first, "ImageComments", ""))
    if comments != "\t":
        header["aux_file"] = comments.encode("latin-1")[:23]
    phase_direction = str(getattr(first, "InPlanePhaseEncodingDirection", ""))[:1].upper()
    if phase_direction == "R":
        header["dim_info"] = 54
    elif phase_direction == "C":
        header["dim_info"] = 57
    from dcm2niix_py.dicom.radiography import missing_position_affine, projection_affine

    fallback_affine = missing_position_affine(first)
    missing_position = fallback_affine is not None
    projection = projection_affine(first, spacing)
    if projection is not None:
        affine, slice_dir = projection
    elif fallback_affine is None or not getattr(first, "_dcm2niix_projection", False):
        origin = getattr(first, "_dcm2niix_enhanced_origin", first.ImagePositionPatient)
        end = getattr(last_dataset, "_dcm2niix_enhanced_end", last_dataset.ImagePositionPatient)
        fallback = None
        if not getattr(first, "_dcm2niix_report_orientation", True) and not getattr(first, "_dcm2niix_projection", False):
            # Missing orientation makes headerDcm2NiiSForm assume axial. Test
            # the first object's last position, stack centre and scan location
            # in the order used by verify_slice_dir.
            points = getattr(getattr(first, "_dcm2niix_diffusion_records", None), "positions", [])
            fallback = float("nan")
            if len(points) > 1 and abs(points[-1][2] - np.float32(origin[2])) > np.finfo(np.float32).eps:
                fallback = points[-1][2]
            if np.isnan(fallback) and 0x20051079 in first:
                from ..dicom.numeric import binary_bytes
                raw, endian = binary_bytes(first, 0x20051079)
                fallback = float(np.frombuffer(raw[:4], dtype=endian + "f4")[0]) if len(raw) >= 4 else 0
            if np.isnan(fallback) and 0x0019101B in first:
                from ..dicom.numeric import decimal_prefix
                from ..dicom.text import private_text_bytes
                fallback = decimal_prefix(private_text_bytes(first, 0x0019101B))
            if (shape[2] > 1 and np.isnan(fallback) and
                    (np.isnan(float(end[2])) or abs(np.float32(end[2]) - np.float32(origin[2])) <= np.finfo(np.float32).eps)):
                first._dcm2niix_guessed_direction = True
        affine, slice_dir = dicom_affine(
            [float(v) for v in first.ImageOrientationPatient],
            [float(v) for v in origin],
            [float(v) for v in end],
            [float(v) for v in spacing],
            shape[2],
            fallback_position=fallback,
        )
        if fallback_affine is not None:
            affine = fallback_affine
        if slice_dir and fallback is None and np.isnan(float(end[abs(slice_dir) - 1])):
            first._dcm2niix_guessed_direction = True
    else:
        affine, slice_dir = fallback_affine, 0
    if missing_position:
        header["session_error"] = 1
    flip_z = slice_dir < 0 or (classic_csa is not None and classic_csa.protocol_slice_number > 1 and shape[2] > 1)
    if flip_z:
        affine = flip_affine(affine, 2, shape[2])
    if flip_y:
        affine = flip_affine(affine, 1, shape[1])
    header["srow_x"] = affine[0]
    header["srow_y"] = affine[1]
    header["srow_z"] = affine[2]
    quaternion = mat44_to_quatern(affine)
    for name, value in zip(
        ("quatern_b", "quatern_c", "quatern_d", "qoffset_x", "qoffset_y", "qoffset_z"),
        quaternion[:6],
        strict=True,
    ):
        header[name] = value
    header["pixdim"][0] = quaternion[-1]
    header["qform_code"] = 0 if missing_position else 1
    header["sform_code"] = 0 if missing_position else 1
    return header, flip_z


def _output_header(header: nib.Nifti1Header, voxels: NDArray[Any], byte_order: str) -> nib.Nifti1Header:
    if tuple(voxels.shape) != tuple(header.get_data_shape()):
        raise ValueError("Voxel shape does not match NIfTI header")
    if float(header["vox_offset"]) != 352.0:
        raise ValueError("Only NIfTI-1 without extensions is implemented")
    order = sys.byteorder if byte_order == "native" else byte_order
    return header.as_byteswapped({"little": "<", "big": ">"}[order])


def swap_words(storage, width: int, count: int) -> None:
    """nifti_swap_{2,4,8}bytes from nifti1_io_core.cpp, in place on a byte buffer."""
    if width not in (2, 4, 8) or count < 0:
        raise ValueError("Expected 2-, 4- or 8-byte words and a nonnegative count")
    words = np.frombuffer(storage, dtype=f"u{width}", count=count)
    words.byteswap(inplace=True)


def nifti_payload(header: nib.Nifti1Header, voxels: NDArray[Any], byte_order: str) -> bytes:
    target_header = _output_header(header, voxels, byte_order)
    dtype = target_header.get_data_dtype()
    if not dtype.isnative and dtype.kind in "uif" and dtype.itemsize in (2, 4, 8):
        data = voxels.astype(dtype.newbyteorder("="), order="F", copy=True)
        swap_words(data.ravel(order="F"), dtype.itemsize, data.size)
    else:
        data = voxels.astype(dtype, copy=False)
    return target_header.binaryblock + bytes(4) + data.tobytes(order="F")


_MAX_PIGZ = 4294967264
_MAX_INTERNAL_GZIP = _MAX_PIGZ if sys.maxsize > 2**32 else 2147483647


def _gzip_size_warnings(image_bytes: int, offset: float) -> list[str]:
    # nii_saveNIIxEx adds a size_t to a float and compares the float to a uint64_t.
    total = np.float32(image_bytes) + np.float32(offset)
    if total < np.float32(_MAX_INTERNAL_GZIP):
        return []
    warnings = ["Saving uncompressed data: internal compressor unable to process such large files."]
    if total < np.float32(_MAX_PIGZ):
        warnings.append(" Hint: using external compressor (pigz) should help.")
    return warnings


def write_nifti(
    path: str | Path,
    header: nib.Nifti1Header,
    voxels: NDArray[Any],
    compress: bool = False,
    level: int = 6,
    byte_order: str = "native",
    *,
    warnings: list[str] | None = None,
    piped_gzip: bool = False,
) -> Path:
    """nii_saveNII layout: 348 header bytes, extension flag, XYZ-fastest data.

    Gzip uses zero timestamp and no filename for reproducibility; upstream
    compressor equivalence is assessed separately from uncompressed content.
    """
    target = Path(path)
    if compress:
        size = voxels.size * header.get_data_dtype().itemsize
        messages = _gzip_size_warnings(size, float(header["vox_offset"]))
        if messages:
            if piped_gzip and sys.platform == "win32":
                messages.append("The 'optimal' piped gz is only available for Unix")
            if warnings is not None:
                warnings.extend(messages)
            if target.suffix == ".gz":
                target = target.with_suffix("")
            target_header = _output_header(header, voxels, byte_order)
            # The fallback must be able to write an image larger than the gzip limit.
            # Write in NIfTI storage order without allocating another full-image buffer.
            chunks = np.nditer(voxels, flags=["external_loop", "buffered"], order="F",
                               op_dtypes=[target_header.get_data_dtype()], casting="unsafe",
                               buffersize=65536)
            with target.open("wb") as stream:
                stream.write(target_header.binaryblock + bytes(4))
                for chunk in chunks:
                    stream.write(np.asarray(chunk).tobytes())
            return target
    payload = nifti_payload(header, voxels, byte_order)
    target.write_bytes(gzip_nifti(payload, level, header_size=352) if compress else payload)
    return target
