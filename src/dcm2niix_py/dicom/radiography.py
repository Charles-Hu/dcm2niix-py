"""Native projection/ultrasound admission, ordinary frames and missing geometry.

Source: console/nii_dicom.cpp::clear_dicom_data/readDICOMv/noNaN/setQSForm/
verify_slice_dir/headerDcm2NiiSForm/nii_loadImgJPEGC3 and
console/nifti1_io_core.cpp::nifti_dicom2mat, pinned dcm2niix commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. Chris Rorden, BSD-3-Clause;
NIfTI core Robert W. Cox/NIH public domain. See NOTICE/third_party_licenses.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset

from ..decoding.charls_openjpeg import JPEG_LS
from ..decoding.description import prepare_native_read
from ..decoding.encapsulation import sof3_stack_frames
from ..decoding.jpeg_lossless import JPEG_LOSSLESS
from ..exceptions import UnsupportedInputError
from ..geometry.core import dicom2mat
from .layout import VolumeLayout, VolumeTiming

PROJECTION_SOPS = {
    "1.2.840.10008.5.1.4.1.1.1": "CR",
    "1.2.840.10008.5.1.4.1.1.1.1": "DX",
    "1.2.840.10008.5.1.4.1.1.1.1.1": "DX",
    "1.2.840.10008.5.1.4.1.1.1.2": "MG",
    "1.2.840.10008.5.1.4.1.1.1.2.1": "MG",
    "1.2.840.10008.5.1.4.1.1.1.3": "IO",
    "1.2.840.10008.5.1.4.1.1.1.3.1": "IO",
    "1.2.840.10008.5.1.4.1.1.7": "OT",
    "1.2.840.10008.5.1.4.1.1.12.1": "XA",
    "1.2.840.10008.5.1.4.1.1.12.2": "RF",
    "1.2.840.10008.5.1.4.1.1.6.1": "US",
    "1.2.840.10008.5.1.4.1.1.3.1": "US",
}


def is_projection(ds: Dataset) -> bool:
    return str(ds.get("SOPClassUID", "")) in PROJECTION_SOPS


def prepare_projection(ds: Dataset, *, allow_multiframe: bool = False) -> None:
    """Preserve source defaults, retaining whether coordinates were actually read.

    Internal finite placeholders permit common validation. The header hook below
    replaces their affine with noNaN's source fallback and unknown form codes;
    the placeholders are never represented as measured patient coordinates.
    """
    if getattr(ds, "_dcm2niix_projection", False):
        return
    if str(ds.get("Modality", "")) != PROJECTION_SOPS[str(ds.SOPClassUID)]:
        raise UnsupportedInputError("projection Modality and Image Storage SOP class do not match")
    if int(ds.get("NumberOfFrames", 1)) != 1 and not allow_multiframe:
        raise UnsupportedInputError("multiframe projection/ultrasound images are not yet verified")
    syntax = str(ds.file_meta.TransferSyntaxUID)
    if (
        syntax
        not in (
            "1.2.840.10008.1.2",
            "1.2.840.10008.1.2.1",
            "1.2.840.10008.1.2.2",
        )
        and not (
            syntax in ("1.2.840.10008.1.2.5", "1.2.840.10008.1.2.4.50", *JPEG_LS, *JPEG_LOSSLESS)
            and int(ds.get("NumberOfFrames", 1)) == 1
        )
        and not (
            syntax in JPEG_LOSSLESS
            and int(ds.get("SamplesPerPixel", 1)) == 1
            and int(ds.get("BitsAllocated", 0)) in (8, 16)
        )
    ):
        raise UnsupportedInputError("projection/ultrasound compressed pixels are not yet verified")
    if int(ds.get("SamplesPerPixel", 1)) not in (1, 3):
        raise UnsupportedInputError(
            "projection/ultrasound requires scalar or three-channel samples"
        )
    if any(element.tag.is_private for element in ds.iterall()):
        raise UnsupportedInputError("projection/ultrasound private metadata is not yet verified")
    if any(
        name in ds
        for name in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence")
    ):
        raise UnsupportedInputError(
            "enhanced projection/ultrasound functional groups are not yet verified"
        )
    ds._dcm2niix_projection = True
    ds._dcm2niix_missing_position = "ImagePositionPatient" not in ds
    orientation = ds.get("ImageOrientationPatient", [0] * 6)
    ds._dcm2niix_report_orientation = any(abs(float(np.float32(v))) > 0.0001 for v in orientation)
    if not any(float(v) != 0 for v in orientation):
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    if ds._dcm2niix_missing_position:
        ds.ImagePositionPatient = [0, 0, 0]
    if "PixelSpacing" not in ds:
        # The source ignores ImagerPixelSpacing and US physical-delta tags.
        ds.PixelSpacing = [1, 1]
    if (
        str(ds.get("PhotometricInterpretation", "")) == "YBR_FULL_422"
        and syntax not in ("1.2.840.10008.1.2.4.50", *JPEG_LS, *JPEG_LOSSLESS)
    ):
        prepare_packed_ybr(ds)


def missing_orientation_message(ds: Dataset) -> str:
    is_siemens_rgb = (
        str(ds.get("Manufacturer", ""))[:2].upper() in ("SI", "CP")
        and int(ds.get("SamplesPerPixel", 1)) == 3
    )
    detail = (
        "probably not a problem: derived image"
        if is_siemens_rgb
        else "Type 1 attribute: not a valid DICOM"
    )
    series = "" if is_siemens_rgb else f" Series {int(ds.SeriesNumber)}"
    return f"Unable to determine spatial orientation: 0020,0037 missing ({detail}){series}"


def prepare_packed_ybr(ds: Dataset) -> None:
    """nii_loadImgCore reads RGB-sized bytes from the file, without 4:2:2 unpacking.

    Preserve the defined file-bound check and any available trailing bytes. No
    read extends beyond the file, and a source load failure emits no image/JSON.
    """
    if str(ds.file_meta.TransferSyntaxUID) not in (
        "1.2.840.10008.1.2",
        "1.2.840.10008.1.2.1",
        "1.2.840.10008.1.2.2",
    ):
        raise UnsupportedInputError("compressed YBR_FULL_422 requires a verified color decoder")
    if (int(ds.get("BitsAllocated", 0)), int(ds.get("SamplesPerPixel", 0))) != (8, 3):
        raise UnsupportedInputError("native packed YBR requires three 8-bit samples")
    frames = int(ds.get("NumberOfFrames", 1))
    expected = int(ds.Rows) * int(ds.Columns) * frames * 3
    note = missing_orientation_message(ds) if frames > 1 and not ds._dcm2niix_report_orientation else None
    prepare_native_read(ds, expected, note)


def missing_position_affine(ds: Dataset) -> np.ndarray | None:
    """noNaN replaces the complete transform, independently of pixel spacing."""
    if not getattr(ds, "_dcm2niix_missing_position", False):
        return None
    matrix = np.eye(4, dtype=np.float32)
    matrix[1, 1] = -1
    return matrix


class ProjectionSeries(list[Dataset]):
    """One physical ordinary multiframe input, expanded for source pixel assembly."""

    def __init__(self, frames: list[Dataset], original: Dataset):
        super().__init__(frames)
        self.source_path = Path(str(original.filename))
        self.layout = VolumeLayout(len(frames))
        self.timing = VolumeTiming()
        self.warnings: list[str] = []
        self.messages: list[str] = []
        self.discarded_files: list[Path] = []
        self.slice_distances = None
        if not getattr(original, "_dcm2niix_report_orientation", False):
            self.messages = [missing_orientation_message(original)] * 3
        self.post_header_warnings = [
            "Unable to determine slice direction: please check whether slices are flipped"
        ]
        if getattr(original, "_dcm2niix_missing_position", False):
            self.post_header_warnings.append(
                "Bogus spatial matrix (perhaps non-spatial image): inspect spatial orientation"
            )


def expand_projection(ds: Dataset) -> ProjectionSeries:
    """readDICOMv NumberOfFrames -> header dim3; preserve original on-disk frame order."""
    count = int(ds.get("NumberOfFrames", 1))
    if (
        str(ds.SOPClassUID)
        not in (
            "1.2.840.10008.5.1.4.1.1.12.1",
            "1.2.840.10008.5.1.4.1.1.12.2",
            "1.2.840.10008.5.1.4.1.1.3.1",
        )
        or not 2 <= count <= 32767
    ):
        raise UnsupportedInputError(
            "ordinary multiframe projection requires admitted XA/RF/US storage and frame count"
        )
    if "SliceLocation" in ds:
        raise UnsupportedInputError(
            "multiframe projection SliceLocation direction fallback is not yet verified"
        )
    if "PixelData" not in ds or int(ds.get("BitsAllocated", 0)) not in (8, 16, 32):
        raise UnsupportedInputError(
            "multiframe projection requires admitted 8/16/32-bit integer samples"
        )
    prepare_projection(ds, allow_multiframe=True)
    if getattr(ds, "_dcm2niix_load_failure", None) is not None:
        frame = copy.deepcopy(ds)
        frame.NumberOfFrames = 1
        frame._dcm2niix_frame_count = count
        result = ProjectionSeries([frame], ds)
        result.messages = []
        return result
    frame_bytes = (
        int(ds.Rows)
        * int(ds.Columns)
        * int(ds.BitsAllocated)
        * int(ds.get("SamplesPerPixel", 1))
        // 8
    )
    sof3 = str(ds.file_meta.TransferSyntaxUID) in JPEG_LOSSLESS
    if sof3:
        pixel_frames = sof3_stack_frames(bytes(ds.PixelData), count)
    else:
        expected = count * frame_bytes
        if len(ds.PixelData) not in (expected, expected + expected % 2):
            raise UnsupportedInputError(
                "ordinary multiframe projection pixel length does not match dimensions"
            )
        pixel_frames = [
            ds.PixelData[index * frame_bytes : (index + 1) * frame_bytes] for index in range(count)
        ]
    from ..foreign.jnifti import pixel_offset

    source_offset = pixel_offset(ds)
    frames = []
    for index in range(count):
        frame = copy.deepcopy(ds)
        frame.NumberOfFrames = 1
        frame.PixelData = pixel_frames[index]
        frame._dcm2niix_pixel_offset = source_offset
        frame._dcm2niix_frame_count = count
        frames.append(frame)
    result = ProjectionSeries(frames, ds)
    if sof3:
        result.warnings.append(
            f"Compressed image stored as {count} fragments: if conversion fails decompress "
            f"with gdcmconv, Osirix, dcmdjpeg or dcmjp2k {ds.filename}"
        )
    return result


def projection_affine(ds: Dataset, spacing: list[np.float32]) -> tuple[np.ndarray, int] | None:
    """verify_slice_dir's missing final-position branch for an ordinary multiframe file."""
    if int(getattr(ds, "_dcm2niix_frame_count", 1)) < 2:
        return None
    fallback = missing_position_affine(ds)
    matrix = dicom2mat(
        ds.ImageOrientationPatient, ds.ImagePositionPatient, [float(v) for v in spacing]
    )
    row, col = (
        [np.float32(v) for v in ds.ImageOrientationPatient[:3]],
        [np.float32(v) for v in ds.ImageOrientationPatient[3:]],
    )
    normal = [
        row[1] * col[2] - col[1] * row[2],
        -row[0] * col[2] + col[0] * row[2],
        row[0] * col[1] - col[0] * row[1],
    ]
    flip = np.float32(np.float32(normal[0] + normal[1]) + normal[2]) < 0
    if fallback is not None:
        return fallback, -1 if flip else 1
    if flip:
        matrix[:, 2] = -matrix[:, 2]
    for column in range(4):
        for axis in range(2):
            matrix[axis, column] = -matrix[axis, column]
    return matrix, -1 if flip else 1
