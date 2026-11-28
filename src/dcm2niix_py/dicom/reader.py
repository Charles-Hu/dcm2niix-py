"""Input dispatch from nii_loadDir and classic CT subset of readDICOMv, isSameSet and compareTDCMsort.

Source: console/nii_dicom.cpp and console/nii_dicom_batch.cpp,
commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
Pydicom replaces structural tag parsing only. General parser equivalence is pending.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError

from ..decoding.charls_openjpeg import JPEG_2000, JPEG_LS
from ..decoding.description import prepare_classic_pixel_description
from ..decoding.floating import DOUBLE_WARNING, FLOAT_WIDTHS, pixel_keyword
from ..decoding.jpeg_baseline import JPEG_BASELINE
from ..decoding.rle import PMSCT_RLE1
from ..exceptions import ConversionError, UnsupportedInputError
from .enhanced import (
    ENHANCED_CT_SOPS,
    ENHANCED_MR_SOPS,
    PARAMETRIC_MAP,
    EnhancedSeries,
    InvalidEnhancedImage,
    expand_enhanced_ct,
    expand_enhanced_mr,
    expand_parametric_map,
    stack_xa_volumes,
)
from .filters import ignore_reason
from .identifiers import prepare_identifiers
from .input import InputScan, detect_file, read_candidate, read_file_list
from .numeric import prepare_empty_numbers
from .paths import directory_spelling, entries, extension, is_dicomdir
from .pet import CLASSIC_PET, prepare_pet, validate_classic_pet
from .spacing import repair_pixel_spacing
from .text import TEXT_TAGS, prepare_text


def manufacturer(ds: Dataset) -> str:
    """Port dcmStrManufacturer's two-character dispatch."""
    if str(ds.get("Manufacturer", ""))[:2].upper() in ("CA", "TO"):
        from ..canon.diffusion import effective_manufacturer

        rescued = effective_manufacturer(ds)
        if rescued is not None:
            return rescued
    return {
        "SI": "Siemens",
        "CP": "Siemens",
        "GE": "GE",
        "HI": "Hitachi",
        "ME": "Mediso",
        "PH": "Philips",
        "TO": "Toshiba",
        "CA": "Canon",
        "UI": "UIH",
        "BR": "Bruker",
        "MR": "MRSolutions",
        "HY": "Hyperfine",
    }.get(str(ds.get("Manufacturer", ""))[:2].upper(), "")


def protocol_name(ds: Dataset) -> str:
    if hasattr(ds, "_dcm2niix_protocol_name"):
        return ds._dcm2niix_protocol_name
    value = str(ds.get("ProtocolName", ""))
    if not value and len(str(ds.get("SeriesDescription", ""))) > 1:
        value = str(ds.SeriesDescription)
    if not value and manufacturer(ds) != "Siemens" and len(str(ds.get("SequenceName", ""))) > 1:
        value = str(ds.SequenceName)
    return value or getattr(ds, "_dcm2niix_rescued_protocol_name", "")


def input_directory(input_path: str | Path) -> Path:
    """dropFilenameFromPath: preserve the supplied directory spelling."""
    return Path(directory_spelling(input_path))


def discover(input_path: Path, depth: int, single_file: bool = False) -> list[Path]:
    """searchDirForDICOM traversal: native directory order and DICOMDIR omission.

    Native ordering matters only for otherwise tied upstream grouping sort keys.
    """
    if input_path.is_file():
        suffix = extension(input_path)
        if suffix in (".v", ".par", ".rec"):
            return [input_path]
        if single_file:
            if suffix == ".txt":
                return read_file_list(input_path)
            return [input_path]
        input_path = input_path.parent
    if not input_path.is_dir():
        raise ConversionError(f"Input folder invalid: {input_path}")
    found: list[Path] = []

    def visit(folder: Path, level: int) -> None:
        for path, is_directory in entries(folder):
            if path.name.startswith("."):
                continue
            if is_directory:
                if level < depth:
                    visit(path, level + 1)
            elif not is_dicomdir(path.name):
                found.append(path)

    visit(input_path, 0)
    return found


def read_series(input_path: Path, depth: int, single_file: bool = False,
                scan: InputScan | None = None, *, ignore_trigger_times: bool = False, ignore_derived: bool = False,
                search_only: str = "n", merge: int = 2, merge_dynamic: bool = True,
                ignore_series_uid: bool = False, progress=None, verbosity: int = 0) -> list[list[Dataset]]:
    from ..foreign.ecat import read_ecat
    from .grouping import CTSeries, group_classic_ct, series_crc, thickness_messages
    from .radiography import ProjectionSeries, expand_projection, is_projection, prepare_projection

    # nii_loadDir dispatches an explicit .v before both -s and directory discovery.
    if extension(input_path) == ".v" and input_path.is_file():
        return [read_ecat(input_path)]

    datasets: list[Dataset] = []
    enhanced: list[list[Dataset]] = []
    foreign: list[list[Dataset]] = []
    projection_jobs: dict[int, ProjectionSeries] = {}
    xa_jobs: dict[int, EnhancedSeries] = {}
    scan = scan if scan is not None else InputScan()
    scan.from_list = single_file and input_path.is_file() and extension(input_path) == ".txt"
    paths = discover(input_path, depth, single_file)
    compression_reported = False
    if scan.from_list and paths and progress is None:
        scan.messages.append(f"Found {len(paths)} files in '{input_path}'")
    for path in (paths if progress is None else progress.headers(paths, input_path if scan.from_list else None, search_only)):
        if not (single_file and input_path.is_file()) and extension(path) != ".par":
            try:
                prefix = b""
                if path.stat().st_size > 2048:
                    with path.open("rb") as stream:
                        prefix = stream.read(256)
            except OSError:
                continue
            is_ecat = prefix.startswith(b"MATRIX") and detect_file(prefix) == 0
            if is_ecat:
                foreign.append(read_ecat(path))
                continue
        direct_pair = input_path.is_file() and extension(input_path) in (".rec", ".par")
        par_text = False
        if not direct_pair and extension(path) == ".par":
            try:
                with path.open("rb") as stream:
                    par_text = not detect_file(stream.read(256))
            except OSError:
                continue
        if direct_pair or par_text:
            from ..foreign.parrec import read_parrec

            scan.candidates += 1
            scan.files.append(path)
            enhanced.extend(read_parrec(path).output_groups())
            continue
        try:
            ds = read_candidate(path, scan)
        except InvalidDicomError:
            continue
        except (OSError, ValueError) as exc:
            raise ConversionError(f"Unable to read DICOM {path}: {exc}") from exc
        if ds is None:
            continue
        if verbosity == 2:
            from .verbose_tags import verbose_tags

            scan.verbose_messages.extend(verbose_tags(path))
        if (pixel_key := pixel_keyword(ds)) is None:
            continue
        if pixel_key == "DoubleFloatPixelData":
            scan.warnings.append(DOUBLE_WARNING)
        direct_image = single_file and input_path.is_file() and not scan.from_list
        if not direct_image and (int(ds.get("Rows", 1) or 0) < 2 or int(ds.get("Columns", 1) or 0) < 2):
            continue
        prepare_text(ds)
        prepare_empty_numbers(ds)
        repair_pixel_spacing(ds, scan.messages)
        if verbosity:
            from .verbose_summary import verbose_summary

            scan.verbose_messages.extend(verbose_summary(ds, path))
        syntax = ds.file_meta.TransferSyntaxUID
        if (
            syntax == JPEG_BASELINE
            and pixel_key == "PixelData"
            and ds.PixelData.startswith(b"\xff\xd8\xff")
        ):
            scan.warnings.append(
                "DICOM violation (contact vendor): compressed image without image fragments, "
                f"assuming image offset defined by 0x7FE0,x0010: {path}"
            )
        if not direct_image and not compression_reported and (syntax == PMSCT_RLE1 or syntax.is_compressed):
            scan.verbose_messages.append("Image Decompression is new: please validate conversions")
            compression_reported = True
        prepare_identifiers(ds, scan.warnings)
        if ignore_series_uid and not (input_path.is_file() and single_file and not scan.from_list):
            ds._dcm2niix_series_crc = int(ds.SeriesNumber) & 0xFFFFFFFF
        if ignore_trigger_times:
            ds._dcm2niix_ignore_trigger_times = True
            if "TriggerTime" in ds:
                del ds.TriggerTime
        sop = str(ds.get("SOPClassUID", ""))
        if sop in ENHANCED_CT_SOPS or sop in ENHANCED_MR_SOPS or sop == PARAMETRIC_MAP:
            try:
                if sop == PARAMETRIC_MAP:
                    frames = expand_parametric_map(ds)
                else:
                    frames = expand_enhanced_ct(ds) if sop in ENHANCED_CT_SOPS else expand_enhanced_mr(ds)
            except InvalidEnhancedImage as exc:
                scan.errors.append(str(exc))
                scan.warnings.extend(exc.warnings)
                continue
            for frame in frames:
                validate_slice(frame)
            if getattr(frames[0], "_dcm2niix_xa_multiframe", False):
                if search_only == "n" or direct_image:
                    xa_jobs[id(frames[0])] = frames
                    datasets.append(frames[0])
            else:
                enhanced.extend(frames.output_groups())
            continue
        if search_only != "n" and not (single_file and input_path.is_file() and not scan.from_list):
            continue
        if is_projection(ds) and int(ds.get("NumberOfFrames", 1)) > 1:
            projection_frames = expand_projection(ds)
            for frame in projection_frames:
                validate_slice(frame)
            projection_jobs[id(projection_frames[0])] = projection_frames
            datasets.append(projection_frames[0])
            continue
        diffusion_vendor = manufacturer(ds)
        if diffusion_vendor in ("Philips", "Bruker", "GE", "Canon", "Toshiba", "Mediso", "Hitachi", "Siemens") and str(ds.SOPClassUID) == "1.2.840.10008.5.1.4.1.1.4":
            from ..canon.diffusion import is_classic_canon_dwi
            from ..dicom import public_diffusion
            from ..ge.diffusion import is_diffusion as is_ge_dwi
            from ..philips.diffusion import is_classic_philips_dwi
            from .classic_diffusion import collect

            if (public_diffusion.classic_diffusion(ds) or is_classic_philips_dwi(ds) or is_classic_canon_dwi(ds)
                    or diffusion_vendor == "GE" and is_ge_dwi(ds)):
                is_bruker = diffusion_vendor == "Bruker"
                records = collect(ds, vendor=diffusion_vendor)
                ds._dcm2niix_diffusion_records = records
                if len(records.positions) > 1:
                    ds.ImagePositionPatient = [float(v) for v in records.positions[0]]
                    if diffusion_vendor == "Philips":
                        scan.messages.append("Please check slice thicknesses: Philips R3.2.2 bug can disrupt "
                                             f"estimation ({len(records.positions)} positions reported for 1 slices)")
                if is_bruker and records.missing_vector:
                    scan.warnings.append("Underspecified BMatrix without BVector (issue 265)")
                if diffusion_vendor in ("Bruker", "Canon", "Toshiba", "Mediso", "Hitachi", "Siemens") and len(records.vectors) > 1:
                    validate_slice(ds)
                    job = CTSeries([ds])
                    job.messages.extend(thickness_messages(job))
                    enhanced.append(job)
                    continue
        if not (ignore_derived and ignore_reason(ds)):
            validate_slice(ds)
        elif is_projection(ds):
            # Source readDICOMv defaults are available to grouping even when
            # the later save stage ignores derived projection pixels.
            prepare_projection(ds)
        if str(ds.SOPClassUID) == CLASSIC_PET:
            prepare_pet(ds)
        datasets.append(ds)
    if scan.from_list:
        scan.candidates = len(paths)
        scan.files = paths
    if foreign and (datasets or enhanced):
        # The source can convert foreign files twice during its directory scan.
        raise UnsupportedInputError("mixed ECAT and DICOM/PAR scan passes are not yet verified")
    if not datasets:
        if foreign:
            scan.candidates = len(foreign)
        return [*foreign, *enhanced]
    if single_file and input_path.is_file() and not scan.from_list:
        if len(datasets) == 1 and id(datasets[0]) in xa_jobs:
            return [stack_xa_volumes([xa_jobs[id(datasets[0])]])]
        if len(datasets) == 1 and id(datasets[0]) in projection_jobs:
            return [projection_jobs[id(datasets[0])]]
        series = CTSeries(datasets)
        series.messages.extend(thickness_messages(datasets))
        return [series]
    # nii_loadDirCore converts indexed enhanced instances during its initial
    # discovery loop, before sorting/grouping classic instances. Even identical
    # enhanced files are separate conversion jobs. Converted descriptors remain
    # in the later CRC sort: a classic/enhanced CRC tie can change isSameSet's
    # diagnostic order through the platform's unspecified equal-key qsort order.
    enhanced_crcs = {
        series_crc(group[0]) for group in enhanced
        if str(group[0].get("SOPClassUID", "")) in (*ENHANCED_CT_SOPS, *ENHANCED_MR_SOPS, PARAMETRIC_MAP)
    }
    if any(series_crc(ds) in enhanced_crcs for ds in datasets):
        raise UnsupportedInputError(
            "classic and enhanced instances sharing a series CRC require "
            "unverified platform-dependent grouping"
        )
    projection_crcs = {series_crc(job[0]) for job in projection_jobs.values()}
    for crc in projection_crcs:
        if sum(series_crc(ds) == crc for ds in datasets) > 1:
            raise UnsupportedInputError("multiple ordinary multiframe projection inputs sharing a series CRC are not yet verified")
    xa_crcs = {series_crc(volume[0]) for volume in xa_jobs.values()}
    if any(series_crc(ds) in xa_crcs and id(ds) not in xa_jobs for ds in datasets):
        raise UnsupportedInputError("mixed classic and Siemens XA20 images sharing a CRC are unverified")
    groups: list[list[Dataset]] = []
    for group in group_classic_ct(datasets, merge=merge, merge_dynamic=merge_dynamic, verbosity=verbosity):
        if id(group[0]) in xa_jobs:
            stacked = stack_xa_volumes([xa_jobs[id(ds)] for ds in group])
            stacked.warnings.extend(group.warnings)
            stacked.messages.extend(group.messages)
            groups.append(stacked)
        else:
            groups.append(projection_jobs.get(id(group[0]), group))
    return [*enhanced, *groups]


def validate_slice(ds: Dataset) -> None:
    from .radiography import is_projection, prepare_projection

    # Check the declared RGB description before classic header defaults are applied.
    stored = ds.get("BitsStored")
    jpegls_rgb = (
        stored in range(2, 9) and ds.get("HighBit") == stored - 1
        and ds.get("PhotometricInterpretation") == "RGB"
        and (stored == 8 or ds.get("PlanarConfiguration", 0) == 0)
        and ds.get("SamplesPerPixel") == 3 and ds.get("BitsAllocated") == 8
        and ds.file_meta.TransferSyntaxUID in JPEG_LS
    )
    if jpegls_rgb and "PixelRepresentation" not in ds:
        ds.PixelRepresentation = 0  # clear_dicom_data initializes isSigned before reading tags.
    classic = str(ds.get("SOPClassUID", "")) in ("1.2.840.10008.5.1.4.1.1.2", "1.2.840.10008.5.1.4.1.1.4")
    if classic and int(ds.get("NumberOfFrames", 1) or 1) == 1:
        if not ds.get("Modality"):
            ds.Modality = ""
            ds._dcm2niix_missing_modality = True
        if "PixelSpacing" not in ds:
            ds.PixelSpacing = [1.0, 1.0]
        for key in ("Rows", "Columns"):
            if key not in ds:
                setattr(ds, key, 1)  # clear_dicom_data initializes every xyzDim to one.
                ds._dcm2niix_default_dimensions = True
        if "ImageOrientationPatient" not in ds:
            ds.ImageOrientationPatient = [0.0] * 6
        if not any(float(v) for v in (ds.get("ImageOrientationPatient") or [])):
            ds._dcm2niix_report_orientation = False
    unknown_modality = getattr(ds, "_dcm2niix_missing_modality", False)
    projection = is_projection(ds)
    classic_integer = classic and pixel_keyword(ds) == "PixelData"
    if classic_integer:
        prepare_classic_pixel_description(ds)
        if (getattr(ds, "_dcm2niix_short_dimensions", None) and
                not ds.file_meta.TransferSyntaxUID.is_compressed):
            from ..decoding.description import prepare_native_read

            samples = int(ds.get("SamplesPerPixel", 1))
            bits = int(ds.Rows) * int(ds.Columns) * samples * int(ds.BitsAllocated)
            prepare_native_read(ds, (bits + 7) // 8)
    if ds.get("Modality") == "MR" and manufacturer(ds) == "UIH":
        from ..uih import prepare_grid

        prepare_grid(ds)
    if projection:
        prepare_projection(ds)
    elif ((classic or str(ds.get("SOPClassUID", "")) == CLASSIC_PET)
          and int(ds.get("NumberOfFrames", 1)) == 1 and not getattr(ds, "_dcm2niix_missing_position", False)):
        if "ImagePositionPatient" not in ds:
            ds.ImagePositionPatient = [float("nan")] * 3  # clear_dicom_data's three position sentinels.
        position = ds.get("ImagePositionPatient")
        if position is not None and getattr(ds["ImagePositionPatient"], "VM", 0) == 3:
            ds._dcm2niix_missing_position = any(math.isnan(float(v)) for v in position)
            if ds._dcm2niix_missing_position:
                # dcmMultiFloat only commits a field after a decimal digit.
                # A textual NaN therefore consumes the following numeric token.
                parsed = []
                pending = []
                for value in position:
                    pending.append(float(value))
                    if not math.isnan(float(value)):
                        parsed.append(pending[0])
                        pending.clear()
                ds.ImagePositionPatient = parsed + [float("nan")] * (3 - len(parsed))
    float_width = FLOAT_WIDTHS.get(pixel_keyword(ds) or "")
    required: tuple[str, ...] = (
        "Modality",
        "SOPClassUID",
        "SeriesNumber",
        "InstanceNumber",
        "Rows",
        "Columns",
        "ImageOrientationPatient",
        "ImagePositionPatient",
        "PixelSpacing",
        "BitsAllocated",
    )
    if float_width is None:
        required += ("BitsStored", "HighBit", "PixelRepresentation")
    for name in required:
        if name == "Modality" and unknown_modality:
            continue
        if name not in ds or ds.get(name) is None or ds.get(name) == "":
            raise UnsupportedInputError(f"missing required classic CT attribute {name}")
    pm = str(ds.SOPClassUID) == PARAMETRIC_MAP
    if ((ds.Modality == "MR" or unknown_modality and str(ds.SOPClassUID) == "1.2.840.10008.5.1.4.1.1.4")
            and str(ds.SOPClassUID) in ("1.2.840.10008.5.1.4.1.1.4", *ENHANCED_MR_SOPS, PARAMETRIC_MAP)):
        from ..bids.mr import validate_classic_mr

        validate_classic_mr(ds)
    elif str(ds.Modality) == "PT" and str(ds.SOPClassUID) == CLASSIC_PET:
        validate_classic_pet(ds)
    elif not projection and not unknown_modality and not (pm and ds.Modality in ("CT", "OT")) and (
        ds.Modality != "CT" or str(ds.SOPClassUID) not in ("1.2.840.10008.5.1.4.1.1.2", *ENHANCED_CT_SOPS)
    ):
        raise UnsupportedInputError(
            "only classic CT or MR with matching Image Storage SOP class is implemented"
        )
    ts = str(getattr(ds, "file_meta", Dataset()).get("TransferSyntaxUID", ""))
    allocated, stored = int(ds.BitsAllocated), int(ds.get("BitsStored", 0))
    # An unknown stored precision permits full-width native and codec reads.
    # The original zero stays available for header datatype and range selection.
    checked_width = allocated if classic_integer and stored == 0 else stored
    if ts in JPEG_2000 and (
        int(ds.get("SamplesPerPixel", 1)) != 1
        or str(ds.get("PhotometricInterpretation", "")) not in ("MONOCHROME1", "MONOCHROME2")
    ):
        raise UnsupportedInputError("JPEG 2000 requires verified monochrome pixels")
    if ts == "1.2.840.10008.1.2.4.50" and (allocated, checked_width) != (8, 8):
        raise UnsupportedInputError("baseline JPEG requires 8-bit scalar pixels")
    compressed_syntaxes = (
        "1.2.840.10008.1.2.5",
        "1.2.840.10008.1.2.4.57",
        "1.2.840.10008.1.2.4.70",
        *JPEG_LS,
        *JPEG_2000,
    )
    if ts in compressed_syntaxes and int(ds.BitsAllocated) not in (8, 16):
        raise UnsupportedInputError("compressed monochrome images require 8/16 allocated bits")
    if ts not in (
        "1.2.840.10008.1.2",
        "1.2.840.10008.1.2.1",
        "1.2.840.10008.1.2.2",
        "1.2.840.10008.1.2.4.50",
        PMSCT_RLE1,
        *compressed_syntaxes,
    ):
        raise UnsupportedInputError(f"transfer syntax not yet implemented: {ts}")
    if int(ds.get("NumberOfFrames", 1)) != 1:
        raise UnsupportedInputError("multi-frame CT is not yet implemented")
    if float_width is not None:
        if (
            allocated != float_width or int(ds.get("SamplesPerPixel", 1)) != 1
            or str(ds.get("PhotometricInterpretation", "")) != "MONOCHROME2"
            or ts not in ("1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2")
        ):
            raise UnsupportedInputError("floating pixel data requires matching native scalar words")
    else:
        if allocated not in (1, 8, 12, 16, 32) or not 1 <= checked_width <= allocated:
            raise UnsupportedInputError("unsupported allocated or stored integer pixel width")
        if allocated in (1, 12) and checked_width != allocated:
            raise UnsupportedInputError("nonstandard packed pixel width is unverified")
        if int(ds.PixelRepresentation) not in (0, 1):
            raise UnsupportedInputError("PixelRepresentation must be 0 (unsigned) or 1 (signed)")
        # readDICOMx only consults highBit when bitsStored == 1 (issue 572).
        if (not classic_integer or stored == 1) and int(ds.HighBit) != stored - 1:
            raise UnsupportedInputError("nonstandard HighBit is unverified")
    samples = int(ds.get("SamplesPerPixel", 1))
    photometric = str(ds.get("PhotometricInterpretation", ""))
    if samples == 3 and (photometric in ("RGB", "YBR_FULL") or (projection and photometric == "YBR_FULL_422")):
        from ..scaling.philips import read_scaling

        state = read_scaling(ds)
        if (
            ts not in ("1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2", "1.2.840.10008.1.2.5", "1.2.840.10008.1.2.4.50",
                       "1.2.840.10008.1.2.4.57", "1.2.840.10008.1.2.4.70", *JPEG_LS)
            or allocated != 8 or int(ds.PixelRepresentation) != 0
            or (checked_width != 8 and not jpegls_rgb)
            or ds.get("PlanarConfiguration", 0) not in (0, 1)
            or (state.rescale_slope, state.rescale_intercept, state.scale_slope) != (1, 0, 0)
        ):
            raise UnsupportedInputError(
                  "color conversion requires a supported unsigned RGB24 syntax and identity scaling"
            )
    elif samples == 1 and photometric == "PALETTE COLOR":
        if allocated not in (8, 16) or ts not in (
            "1.2.840.10008.1.2",
            "1.2.840.10008.1.2.1",
            "1.2.840.10008.1.2.2",
        ):
            raise UnsupportedInputError("palette index conversion requires native 8/16-bit pixels")
    elif samples != 1 or (photometric != "MONOCHROME2" and not (projection and photometric == "MONOCHROME1")):
        raise UnsupportedInputError(
            "only MONOCHROME2 and selected native color images are implemented"
        )
    declared_tilt = float(ds.get("GantryDetectorTilt", 0))
    if ds.Modality != "CT" and declared_tilt != 0:
        from .grouping import is_xray

        if not math.isfinite(declared_tilt) or (declared_tilt < 0 and not is_xray(ds)):
            raise UnsupportedInputError("gantry tilt outside the verified non-CT estimation paths")
    image_type = str(ds.get("ImageType", "")).upper()
    from ..bids.mr import is_secondary_anatomical
    from ..siemens.structural import is_b1map, is_structural

    secondary_capture = (
        projection and str(ds.SOPClassUID) == "1.2.840.10008.5.1.4.1.1.7"
        and "SECONDARY" in image_type
    )
    supported_derived = secondary_capture or is_structural(ds) or is_b1map(ds) or is_secondary_anatomical(ds)
    rejected_types = ("LOCALIZER", "SCOUT") if supported_derived else ("LOCALIZER", "SCOUT", "DERIVED")
    if ds.Modality != "CT" and not pm and any(word in image_type for word in rejected_types):
        raise UnsupportedInputError("derived CT and localizers are not yet implemented")
    if ds.Modality == "CT" and ds.get("MRAcquisitionType", ""):
        raise UnsupportedInputError("CT with MR acquisition attributes is unverified")
    if str(ds.get("SpecificCharacterSet", "")) not in ("", "ISO_IR 6", "ISO_IR 100", "ISO_IR 192"):
        raise UnsupportedInputError("non-ASCII metadata normalization is not yet verified")
    text_vrs = {"LO", "LT", "SH", "ST", "PN", "UT", "UC"}
    if any(
        element.tag not in TEXT_TAGS and element.VR in text_vrs
        and any(ord(c) > 127 for c in str(element.value))
        for element in ds.iterall()
    ):
        raise UnsupportedInputError("non-ASCII metadata normalization is not yet verified")
    for name, count in (
        ("ImagePositionPatient", 3),
        ("ImageOrientationPatient", 6),
        ("PixelSpacing", 2),
    ):
        values = ds.get(name)
        missing_position = name == "ImagePositionPatient" and getattr(ds, "_dcm2niix_missing_position", False)
        if ds[name].VM != count or any(
            math.isinf(float(v)) or (not missing_position and math.isnan(float(v))) for v in values
        ):
            raise ConversionError(f"invalid {name}")
    if any(float(v) <= 0 for v in ds.PixelSpacing):
        raise ConversionError("PixelSpacing must be positive")
    if int(ds.Rows) < 1 or int(ds.Columns) < 1 or int(ds.Rows) > 32767 or int(ds.Columns) > 32767:
        raise ConversionError("dimensions outside NIfTI-1 limits")
    for name, default in (("RescaleSlope", 1), ("RescaleIntercept", 0)):
        if not math.isfinite(float(ds.get(name, default))):
            raise ConversionError(f"invalid {name}")


def interslice_distance(first: Dataset, second: Dataset) -> float:
    """Port intersliceDistance, including the source first-slice tilt factor."""
    from ..geometry.tilt import gantry_tilt
    from .grouping import nominal_slice_spacing

    if any(getattr(ds, "_dcm2niix_missing_position", False) for ds in (first, second)):
        return float(nominal_slice_spacing(first))

    diffs = [
        np.float32(np.float32(a) - np.float32(b))
        for a, b in zip(first.ImagePositionPatient, second.ImagePositionPatient)
    ]
    squares = [np.float32(x * x) for x in diffs]
    total = np.float32(np.float32(squares[0] + squares[1]) + squares[2])
    angle = gantry_tilt(first)
    tilt = np.float32(math.cos(float(angle) * math.pi / 180)) if angle != 0 else np.float32(1)
    return float(np.float32(float(tilt) * math.sqrt(float(total))))


def validate_stack(slices: list[Dataset]) -> float:
    from .radiography import ProjectionSeries

    if isinstance(slices, ProjectionSeries):
        from .grouping import nominal_slice_spacing

        validate_stack([slices[0]])
        return float(nominal_slice_spacing(slices[0]))
    if len(slices) > 1 and getattr(slices[0], "_dcm2niix_projection", False):
        raise UnsupportedInputError("projection/ultrasound series stacking is not yet verified")
    layout = getattr(slices, "layout", None)
    if layout is not None and layout.is_4d:
        constant: tuple[str, ...] = ("Rows", "Columns", "SamplesPerPixel", "PhotometricInterpretation", "PixelSpacing", "BitsAllocated", "BitsStored", "PixelRepresentation")
        for ds in slices[1:]:
            for name in constant:
                if ds.get(name) != slices[0].get(name):
                    raise UnsupportedInputError(f"varying {name} across volumes is not yet implemented")
        spatial = layout.spatial_slices
        spacing = validate_stack(slices[:spatial])
        for volume in range(1, layout.volumes):
            validate_stack(slices[volume * spatial:(volume + 1) * spatial])
        return spacing
    if len(slices) > 32767:
        raise UnsupportedInputError("slice count exceeds NIfTI-1 limits")
    if not slices:
        raise UnsupportedInputError("no image slices to convert")
    first = slices[0]
    if len(slices) == 1:
        from .grouping import nominal_slice_spacing

        if not getattr(first, "_dcm2niix_report_orientation", True):
            return float(nominal_slice_spacing(first))
        row = [float(x) for x in first.ImageOrientationPatient[:3]]
        col = [float(x) for x in first.ImageOrientationPatient[3:]]
        for vector in (row, col):
            if abs(sum(v * v for v in vector) - 1) > 1e-5:
                raise UnsupportedInputError("non-unit orientation is not yet verified")
        if abs(sum(row[i] * col[i] for i in range(3))) > 1e-5:
            raise UnsupportedInputError("non-orthogonal orientation is not yet verified")
        return float(nominal_slice_spacing(first))
    constant = (
        "SamplesPerPixel",
        "PhotometricInterpretation",
        "PixelSpacing",
        "BitsAllocated",
        "BitsStored",
        "PixelRepresentation",
    )
    for ds in slices[1:]:
        for name in constant:
            if ds.get(name) != first.get(name):
                raise UnsupportedInputError(f"varying {name} is not yet implemented")
    spacing = interslice_distance(first, slices[1])
    if spacing == 0:
        raise UnsupportedInputError("repeated slice positions / 4D CT is not yet implemented")
    # CT retains the original grid and may produce an equalized companion.
    # Nonuniform MR remains outside the currently admitted MRI route.
    from .grouping import SLICE_TOLERANCE
    for i in range(1, len(slices)):
        if (
            first.Modality != "CT"
            and abs(float(np.float32(interslice_distance(slices[i - 1], slices[i]) - spacing))) > float(SLICE_TOLERANCE)
        ):
            raise UnsupportedInputError("nonuniform slice spacing is not yet implemented")
    if not getattr(first, "_dcm2niix_report_orientation", True):
        return spacing
    row, col = (
        [float(x) for x in first.ImageOrientationPatient[:3]],
        [float(x) for x in first.ImageOrientationPatient[3:]],
    )
    for vector in (row, col):
        if abs(sum(v * v for v in vector) - 1) > 1e-5:
            raise UnsupportedInputError("non-unit orientation is not yet verified")
    if abs(sum(row[i] * col[i] for i in range(3))) > 1e-5:
        raise UnsupportedInputError("non-orthogonal orientation is not yet verified")
    normal = [
        row[1] * col[2] - row[2] * col[1],
        row[2] * col[0] - row[0] * col[2],
        row[0] * col[1] - row[1] * col[0],
    ]
    previous_along = 0.0
    for i in range(1, len(slices)):
        delta = [
            float(slices[i].ImagePositionPatient[j]) - float(slices[i - 1].ImagePositionPatient[j])
            for j in range(3)
        ]
        along = sum(delta[j] * normal[j] for j in range(3))
        if (first.Modality != "CT" and not getattr(first, "_dcm2niix_gantry_tilt", 0)
                and any(abs(delta[j] - along * normal[j]) > 1e-5 for j in range(3))):
            raise UnsupportedInputError("sheared CT grids are not yet implemented")
        if i > 1 and along * previous_along <= 0:
            raise UnsupportedInputError("nonsequential spatial positions are not yet implemented")
        previous_along = along
    return spacing
