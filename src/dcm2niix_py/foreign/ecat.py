"""Independent ECAT7 readEcat7/convert_foreign port from the pinned source.

Source: console/nii_foreign.cpp; commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2017 Chris Rorden. BSD-3-Clause; see NOTICE.
The original's spatial estimate is preserved; stored ECAT matrices are warned
about and ignored. BIDS timing uses uninitialized upstream fields: deterministic
known metadata is emitted with a compatibility warning, without a parity claim.
"""

from __future__ import annotations

import io
import platform
import struct
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from pydicom.dataset import Dataset

from .._platform import MACOS_ARM64
from ..bids.ct import ct_metadata, write_metadata
from ..conversion.naming import filename, resolve_collision
from ..dicom.paths import directory_spelling
from ..exceptions import ConversionError, UnsupportedInputError
from ..geometry.core import mat44_to_quatern
from ..nifti import write_nifti
from ..nifti.header import nifti_payload
from ..options import ConversionOptions
from .output import write_foreign

f32 = np.float32


class EcatSeries(list[Dataset]):
    def __init__(
        self,
        ds: Dataset,
        path: Path,
        header: nib.Nifti1Header,
        voxels: np.ndarray,
        warnings: list[str],
    ):
        super().__init__([ds])
        self.source_path, self.header, self.voxels = path, header, voxels
        self.warnings = warnings


def _text(payload: bytes, offset: int, size: int) -> str:
    result = []
    for value in payload[offset : offset + size]:
        if value < 32 or value in (127, 255):
            break
        if value >= 128:
            if platform.machine().lower() in ("amd64", "x86_64", "i386", "i686") or MACOS_ARM64:
                break  # The pinned desktop targets use signed plain char.
            raise UnsupportedInputError("ECAT extended text needs a qualified plain-char signedness on this target")
        character = chr(value)
        result.append("_" if character in " ,^/\\%*" else character)
    return "".join(result)


def read_ecat(path: Path) -> EcatSeries:
    payload = path.read_bytes()
    if len(payload) < 528 or not payload.startswith(b"MATRIX"):
        raise UnsupportedInputError("input is not an uncompressed ECAT7 MATRIX file")
    endian = ">" if struct.unpack_from("<H", payload, 50)[0] > 255 else "<"

    def value(offset: int, kind: str) -> Any:
        if offset < 0 or offset + struct.calcsize(kind) > len(payload):
            raise ConversionError("truncated ECAT7 structure")
        return struct.unpack_from(endian + kind, payload, offset)[0]

    file_type = value(50, "H")
    if not 1 <= file_type <= 14:
        raise UnsupportedInputError(f"unsupported ECAT file type {file_type}")
    calibration = f32(value(144, "f"))
    block = 2
    visited = set()
    frames: list[dict[str, Any]] = []
    first = None
    while True:
        if block in visited or block < 2:
            raise UnsupportedInputError("cyclic or invalid ECAT matrix list")
        visited.add(block)
        offset = (block - 1) * 512
        free, next_block, _, used = (value(offset + i * 4, "i") for i in range(4))
        if free + used != 31 or not 0 < used <= 31:
            raise UnsupportedInputError("invalid or empty ECAT matrix list")
        for index in range(used):
            image_block = value(offset + 16 + index * 16 + 4, "i")
            at = (image_block - 1) * 512
            if image_block < 3 or at + 512 > len(payload):
                raise ConversionError("ECAT image subheader is outside file")
            frame = {
                "block": image_block,
                "dtype": value(at, "h"),
                "shape": tuple(value(at + i, "h") for i in (4, 6, 8)),
                "scale": f32(value(at + 26, "f")),
                "spacing": tuple(f32(value(at + i, "f")) for i in (34, 38, 42)),
                "duration": value(at + 46, "i"),
                "onset": value(at + 50, "i"),
                "matrix": tuple(value(at + 162 + i * 4, "f") for i in range(9)),
            }
            if frame["dtype"] not in (1, 6, 7):
                raise UnsupportedInputError(
                    f"ECAT data type {frame['dtype']} is not implemented by upstream"
                )
            if any(size < 1 for size in frame["shape"]):
                raise UnsupportedInputError("invalid ECAT image dimensions")
            if first is None:
                first = frame
            elif frame["shape"] != first["shape"] or frame["dtype"] != first["dtype"]:
                raise UnsupportedInputError(
                    "ECAT volumes have varying image dimensions or data types"
                )
            if not np.isfinite(frame["scale"]):
                raise UnsupportedInputError("nonfinite ECAT scale factor is unverified")
            frames.append(frame)
        if free > 0:
            break
        block = next_block
        if len(frames) >= 16000:
            raise UnsupportedInputError("ECAT volume count reaches upstream limit")
    assert first is not None
    if not np.isfinite(calibration) or any(not np.isfinite(s) or s <= 0 for s in first["spacing"]):
        raise UnsupportedInputError("nonfinite calibration or invalid ECAT spacing")
    varies = any(frame["scale"] != first["scale"] for frame in frames)
    if varies and first["dtype"] != 6:
        raise UnsupportedInputError("ECAT varying volume scaling requires 16-bit source pixels")
    word = {1: "u1", 6: "i2", 7: "i4"}[first["dtype"]]
    input_dtype = np.dtype(endian + word)
    native_dtype = np.dtype("f4" if varies else word)
    shape, volumes = first["shape"], len(frames)
    voxel_count = math_product(shape)
    data = np.empty((*shape, volumes), dtype=native_dtype, order="F")
    for time, frame in enumerate(frames):
        offset, length = frame["block"] * 512, voxel_count * input_dtype.itemsize
        if offset + length > len(payload):
            raise ConversionError("truncated ECAT voxel payload")
        stored = np.frombuffer(payload, dtype=input_dtype, count=voxel_count, offset=offset)
        if varies:
            scale = f32(frame["scale"] * calibration)
            converted = np.empty(voxel_count, dtype=np.float32)
            for index, sample in enumerate(stored):
                converted[index] = f32(f32(sample) * scale)
            stored = converted
        data[..., time] = stored.reshape(shape, order="F")
    if volumes == 1:
        data = data[..., 0]
    spacing = [f32(float(size) * 10.0) for size in first["spacing"]]
    tr = f32(first["duration"])
    if volumes > 1:
        difference = frames[-1]["onset"] - first["onset"]
        if not -2147483648 <= difference <= 2147483647:
            raise UnsupportedInputError("ECAT int32 onset difference overflows upstream")
        tr = f32(f32(difference) / f32(volumes - 1))
    header = nib.Nifti1Header(binaryblock=bytes(348), endianness="<", check=False)
    header["sizeof_hdr"], header["regular"], header["magic"] = 348, b"r", b"n+1\0"
    header["dim"] = [4 if volumes > 1 else 3, *shape, volumes, 1, 1, 1]
    header["pixdim"] = [1, *spacing, float(tr) / 1000.0, 0, 0, 0]
    header.set_data_dtype(native_dtype)
    header["scl_slope"] = 1 if varies else f32(first["scale"] * calibration)
    header["scl_inter"], header["xyzt_units"], header["vox_offset"] = 0, 10, 352
    affine = np.eye(4, dtype=np.float32)
    for axis in range(3):
        affine[axis, axis] = -spacing[axis]
        affine[axis, 3] = f32(((float(f32(shape[axis])) - 2.0) / 2.0) * float(spacing[axis]))
    header["srow_x"], header["srow_y"], header["srow_z"] = affine[:3]
    q = mat44_to_quatern(affine)
    for name, component in zip(
        ("quatern_b", "quatern_c", "quatern_d", "qoffset_x", "qoffset_y", "qoffset_z"), q[:6]
    ):
        header[name] = component
    header["pixdim"][0] = q[-1]
    header["qform_code"], header["sform_code"] = 1, 1
    ds = Dataset()
    ds.filename = str(path)
    ds.__dict__["_dcm2niix_image_basename"] = ""
    ds.Modality, ds.Manufacturer, ds.ManufacturerModelName = "OT", "SIEMENS", str(value(48, "H"))
    ds.SeriesInstanceUID, ds.SeriesNumber, ds.InstanceNumber = "", 1, 1
    # clear_dicom_data supplies this legacy filename timestamp; ECAT scan_start_time
    # is never copied into its DICOM acquisition/study fields in this source.
    ds.StudyDate, ds.StudyTime = "19770703", "150928"
    ds.RepetitionTime = float(tr)
    ds.ImageOrientationPatient = [0.0] * 6
    for keyword, offset, size in (
        ("PatientName", 198, 32),
        ("PatientID", 166, 16),
        ("AccessionNumber", 182, 16),
        ("SeriesDescription", 312, 32),
        ("ProtocolName", 154, 12),
        ("ImageComments", 66, 8),
        ("PerformedProcedureStepDescription", 78, 32),
    ):
        setattr(ds, keyword, _text(payload, offset, size))
    ds.__dict__["_ecat_half_life"] = f32(value(74, "f"))
    ds.__dict__["_ecat_dosage"] = f32(value(474, "f"))
    warnings = ["ECAT support VERY experimental (Spatial transforms unknown)"]
    if any(component != 0 for component in first["matrix"]):
        warnings.append(
            "ECAT volume appears to store spatial transformation matrix (please check for updates)"
        )
    # readEcat7 does not swap this main-header field, preserving source behavior.
    tilt = struct.unpack_from("<f", payload, 110)[0]
    if tilt != 0:
        warnings.append(f"ECAT gantry tilt not supported {tilt:g}")
    return EcatSeries(ds, path, header, data, warnings)


def math_product(values: tuple[int, ...]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def save_ecat(
    series: EcatSeries,
    item: Any,
    folder: Path,
    destination: Path,
    options: ConversionOptions,
    in_memory: bool,
) -> None:
    """Source foreign save path: no DICOM row flip or integer range pass."""
    ds = series[0]
    from ..conversion.bids_name import BidsName

    bids_name = BidsName(destination, options.bids_subject, options.bids_session, [], item.messages)
    name = filename(ds, options.filename, directory_spelling(options.input_spelling), item.warnings,
                    terse=options.terse, bids_name=bids_name)
    item.generated_files.extend(bids_name.generated)
    base = resolve_collision(
        bids_name.root / name,
        options.conflict,
        item.warnings,
    )
    if base is None:
        raise UnsupportedInputError(
            "ECAT skip-collision diagnostics read an uninitialized upstream filename buffer"
        )
    base.parent.mkdir(parents=True, exist_ok=True)
    if options.bids:
        values = ct_metadata(ds, options.anonymize, image_comments=options.image_comments)
        values.pop("Modality", None)
        values.pop("BidsGuess", None)
        extra = {}
        for name, value in (
            ("IsotopeHalfLife", ds.__dict__["_ecat_half_life"]),
            ("Dosage", ds.__dict__["_ecat_dosage"]),
        ):
            if value > 0 and np.isfinite(value):
                extra[name] = float(value)
        ordered = {}
        for key, value in values.items():
            if key in ("RepetitionTime", "ImageOrientationPatientDICOM") and extra:
                ordered.update(extra)
                extra.clear()
            ordered[key] = value
        item.metadata = ordered
        item.warnings.append(
            "ECAT BIDS timing reads uninitialized upstream fields; deterministic parsed metadata emitted without a byte-equivalence claim"
        )
        path = Path(str(base) + ".json")
        write_metadata(path, ordered)
        item.generated_files.append(path)
    if not options.bids_only:
        if options.output_format == "nifti":
            path = Path(str(base) + (".nii.gz" if options.compress else ".nii"))
            path = write_nifti(path, series.header, series.voxels, options.compress,
                               options.compression_level, options.byte_order,
                               warnings=item.warnings, piped_gzip=options.piped_gzip)
            item.generated_files.append(path)
        else:
            # nii_saveNIIx passes clear_dicom_data(), not the ECAT patient record.
            item.generated_files.extend(write_foreign(base, series.header, series.voxels, Dataset(), options, item.warnings))
        if in_memory:
            payload = nifti_payload(series.header, series.voxels, options.byte_order)
            item.image = nib.Nifti1Image.from_file_map(
                {"image": nib.FileHolder(fileobj=io.BytesIO(payload))}
            )
