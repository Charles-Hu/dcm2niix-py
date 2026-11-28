"""Native API orchestration. No executable or original library is used here.

Original API code (BSD-2-Clause), composing attributed source ports.
"""

from __future__ import annotations

import io
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import uih
from .bids.ct import ct_metadata, write_metadata
from .bids.mr import mr_metadata, mr_slice_timing
from .bids.pet import pet_metadata
from .canon.diffusion import canon_diffusion_sidecars, is_classic_canon_dwi
from .conversion.bids_name import BidsName
from .conversion.naming import filename as create_filename
from .conversion.naming import resolve_collision
from .decoding.jpeg_ls import CharLSFailure
from .decoding.native import apply_integer_range, assemble
from .dicom.enhanced import EnhancedSeries
from .dicom.enhanced_diffusion import write_gradients
from .dicom.filters import ignore_reason
from .dicom.grouping import series_crc
from .dicom.input import InputScan
from .dicom.layout import apply_timing_metadata
from .dicom.overlays import read_overlays, volumes
from .dicom.paths import (
    directory_spelling,
    drop_trailing_separator,
    entries,
    extension,
    is_directory,
)
from .dicom.radiography import ProjectionSeries
from .dicom.reader import input_directory, manufacturer, read_series, validate_stack
from .dicom.timing import acquisition_datetime
from .exceptions import ConversionError, JNIfTICompressionError, UnsupportedInputError
from .foreign.ecat import EcatSeries, save_ecat
from .foreign.mgh import convert_uint16
from .foreign.output import write_foreign
from .foreign.parrec import ParRecSeries
from .foreign.scaling import bake_integer_scaling
from .ge.diffusion import diffusion_sidecars as ge_diffusion_sidecars
from .ge.diffusion import is_diffusion as is_ge_diffusion
from .geometry.crop import crop_volume
from .geometry.nonuniform import equalize_slice_spacing
from .geometry.ortho import set_ortho
from .geometry.tilt import correct_tilt, gantry_tilt, original_tilt_header
from .options import ConversionOptions
from .philips.diffusion import (
    PEPOLAR_WARNING,
    is_classic_philips_dwi,
    pepolar_guess,
    philips_diffusion_sidecars,
)
from .scaling.volume import scaling_plan
from .siemens.ascii import rescue_protocol_name
from .siemens.classic import classic_diffusion_sidecars, is_classic_csa
from .siemens.csa import read_csa
from .siemens.diffusion import diffusion_sidecars
from .siemens.mosaic import build_mosaic_header, split_mosaic, validate_mosaic_series


@dataclass
class SeriesResult:
    series_instance_uid: str
    series_number: int
    input_files: list[Path]
    generated_files: list[Path] = field(default_factory=list)
    status: str = "success"
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    image: Any = None
    metadata: dict = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)


@dataclass
class ConversionResults:
    series: list[SeriesResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    status: str = "success"
    exit_code: int = 0
    implementation: str = "dcm2niix-py 0.1.0.dev0"
    messages: list[str] = field(default_factory=list)

    @property
    def generated_files(self) -> list[Path]:
        return [path for item in self.series for path in item.generated_files]


def convert(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    compress: bool = False,
    bids: bool = True,
    anonymize: bool = True,
    filename: str | None = None,
    bids_only: bool = False,
    depth: int = 5,
    conflict: int = 2,
    compression_level: int = 6,
    in_memory: bool = False,
    philips_precise: bool = True,
    integer_range: str = "o",
    flip_y: bool = True,
    byte_order: str = "native",
    comment: str | None = None,
    single_file: bool = False,
    rotate_3d: bool = True,
    crop: bool = False,
    terse: bool = False,
    series_numbers: tuple[float, ...] = (),
    ignore_trigger_times: bool = False,
    split_3d: bool = False,
    output_format: str = "nifti",
    ignore_derived: bool = False,
    adjacent: bool = False,
    search_only: str = "n",
    rename: bool = False,
    text_report: bool = False,
    merge: int = 2,
    merge_dynamic: bool = True,
    ignore_series_uid: bool = False,
    bids_subject: str = "",
    bids_session: str = "",
    progress: int = 0,
    verbosity: int = 0,
    progress_sink: Callable[[str], None] | None = None,
    ge_diffusion_cycling: int = -1,
    ge_test_slice_timer: bool = False,
    piped_gzip: bool = False,
) -> ConversionResults:
    """Convert admitted classic CT series; return failures as structured results.

    ``in_memory=True`` also returns a nibabel image backed by memory, preserving
    the exact written raw data and scaling. Output files are still generated.
    Unsupported options/inputs are explicit Stage I errors, not upstream parity.
    """
    if filename is None:
        filename = r"%t\%s_%p\%4r_%o.dcm" if rename else "%f_%p_%t_%s"
    options = ConversionOptions(
        compress,
        bids,
        bids_only,
        anonymize,
        filename,
        depth,
        conflict,
        compression_level,
        philips_precise=philips_precise,
        integer_range=integer_range,
        flip_y=flip_y,
        byte_order=byte_order,
        comment=comment,
        single_file=single_file,
        rotate_3d=rotate_3d,
        crop=crop,
        terse=terse,
        series_numbers=tuple(series_numbers),
        ignore_trigger_times=ignore_trigger_times,
        split_3d=split_3d,
        output_format=output_format,
        ignore_derived=ignore_derived,
        adjacent=adjacent,
        search_only=search_only,
        rename=rename,
        text_report=text_report,
        merge=merge,
        merge_dynamic=merge_dynamic,
        ignore_series_uid=ignore_series_uid,
        bids_subject=bids_subject[:510],
        bids_session=bids_session[:510],
        progress=progress, progress_sink=progress_sink, verbosity=verbosity,
        ge_diffusion_cycling=ge_diffusion_cycling, ge_test_slice_timer=ge_test_slice_timer,
        piped_gzip=piped_gzip,
        input_spelling=str(input_dir),
        output_spelling=str(output_dir) if output_dir is not None else "",
    )
    source = Path(input_dir)
    folder = input_directory(input_dir)
    if not source.is_file():
        source = folder
    destination = Path(drop_trailing_separator(str(output_dir))) if output_dir else folder
    direct_file = source.is_file() and (
        single_file or extension(source) in (".par", ".rec", ".v")
    )
    if adjacent and not rename and not direct_file and folder.is_dir() and destination.is_dir():
        local_options = replace(options, depth=0, adjacent=False)

        def per_directory(directory: Path, remaining: int) -> ConversionResults:
            result = _convert(directory, folder, destination, local_options, in_memory)
            if remaining > 0 and result.exit_code != 1:
                for entry, is_directory in entries(directory):
                    if entry.name.startswith(".") or not is_directory:
                        continue
                    child = per_directory(entry, remaining - 1)
                    result.series.extend(child.series)
                    result.warnings.extend(child.warnings)
                    result.messages.extend(child.messages)
                    result.errors.extend(child.errors)
                    if child.exit_code in (0, 1):
                        result.exit_code, result.status = child.exit_code, child.status
                    if child.exit_code == 1:
                        break
            return result

        return per_directory(folder, depth)
    return _convert(source, folder, destination, options, in_memory)


def _convert(
    source: Path, folder: Path, destination: Path, options: ConversionOptions, in_memory: bool
) -> ConversionResults:
    import nibabel as nib

    from .dicom import public_diffusion
    from .nifti import build_ct_header, write_nifti
    from .nifti.header import nifti_payload
    from .nifti.storage import flip_image

    scan = InputScan()
    results = ConversionResults(warnings=scan.warnings, messages=scan.messages, errors=scan.errors)
    if not options.input_spelling:
        results.status, results.exit_code = "failed", 1
        results.messages.append("No input")
        return results
    if not is_directory(folder):
        results.status, results.exit_code = "failed", 5
        results.errors.append(f"Input folder invalid: {folder}")
        return results
    if not is_directory(destination):
        results.status, results.exit_code = "failed", 6
        results.errors.append(f"Output folder invalid: {destination}")
        return results
    direct_foreign = extension(source) in (".v", ".par", ".rec")
    file_list = options.single_file and extension(source) == ".txt"
    if options.rename and not (source.is_file() and (direct_foreign or file_list)):
        from .conversion.rename import RenameDirectoryError, rename_dicom
        try:
            rename_dicom(folder, destination, options, results)
        except RenameDirectoryError:
            results.exit_code, results.status = 9, "failed"
        except (OSError, ValueError, ConversionError) as exc:
            results.exit_code, results.status = 9, "failed"
            results.errors.append(str(exc))
        return results
    progress = None
    if options.progress and not (source.is_file() and (direct_foreign or options.single_file) and not file_list):
        from .conversion.progress import Progress

        progress = Progress(options.progress, options.progress_sink or results.messages.append)
    try:
        groups = read_series(
            source,
            options.depth,
            options.single_file,
            scan,
            ignore_trigger_times=options.ignore_trigger_times,
            ignore_derived=options.ignore_derived,
            search_only=options.search_only,
            merge=options.merge,
            merge_dynamic=options.merge_dynamic,
            ignore_series_uid=options.ignore_series_uid,
            progress=progress,
            verbosity=options.verbosity,
        )
    except (ConversionError, OSError, ValueError, TypeError, OverflowError) as exc:
        results.status, results.exit_code = "failed", 1
        results.errors.append(str(exc))
        return results
    direct = (
        source.is_file()
        and (options.single_file or extension(source) in (".par", ".rec", ".v"))
        and not scan.from_list
    )
    if scan.files and not direct and progress is None:
        results.messages.append(f"Found {len(scan.files)} DICOM file(s)")
        if options.search_only == "l":
            results.messages.extend(
                [
                    "List of DICOM file(s):",
                    *map(str, scan.files),
                    f"End of list ({len(scan.files)} in total)",
                ]
            )
    results.messages.extend(scan.verbose_messages)
    if not groups:
        if options.search_only != "n" and scan.files and not direct:
            return results
        if progress is not None:
            progress.finish()
        results.status, results.exit_code = "failed", 2
        if scan.candidates:
            results.messages.append("No valid DICOM images were found")
        elif options.depth > 0 and not scan.from_list:
            results.errors.append(
                f"Unable to find any DICOM images in {folder} (or subfolders {options.depth} deep)"
            )
        return results
    for slices in groups:
        first = slices[0]
        if isinstance(slices, ParRecSeries):
            paths = [slices.source_path, slices.rec_path]
        elif isinstance(slices, EnhancedSeries):
            paths = slices.source_paths
        elif isinstance(slices, ProjectionSeries):
            paths = [slices.source_path]
        else:
            paths = [Path(str(ds.filename)) for ds in slices]
        item = SeriesResult(
            str(first.SeriesInstanceUID),
            int(first.SeriesNumber),
            paths,
        )
        results.series.append(item)
        item.warnings.extend(getattr(slices, "warnings", ()))
        item.messages.extend(getattr(slices, "messages", ()))
        try:
            if isinstance(slices, EcatSeries):
                save_ecat(slices, item, folder, destination, options, in_memory)
                continue
            if not isinstance(slices, ParRecSeries):
                if len(str(first.get("PatientPosition", ""))) < 3:
                    item.warnings.append("Patient Position (0018,5100) not specified (issue 642).")
                if "QUADRUPED" in str(first.get("AnatomicalOrientationType", "")):
                    item.warnings.append(
                        "Anatomical Orientation Type (0010,2210) is QUADRUPED: rotate coordinates accordingly (issue 642)"
                    )
            if getattr(slices, "tilt_failed", False):
                item.status = "failed"
                continue
            enhanced = isinstance(slices, EnhancedSeries)
            layout = getattr(slices, "layout", None)
            spatial = (
                slices.spatial_count
                if isinstance(slices, (EnhancedSeries, ParRecSeries))
                else getattr(layout, "spatial_slices", len(slices))
            )
            if not spatial or len(slices) % spatial:
                raise UnsupportedInputError("incomplete spatial volumes")
            count = len(slices) // spatial
            volume = slices[:spatial]
            csa = read_csa(first) if first.Modality == "MR" else None
            mosaic = csa is not None and csa.mosaic_slices > 1
            uih_grid = getattr(first, "_dcm2niix_uih_grid", 0)
            if options.ignore_derived:
                reason = ignore_reason(first)
                if not reason and not mosaic and not uih_grid and len(slices) < 2 and spatial < 2:
                    reason = "2D image"
                if reason:
                    item.messages.append(
                        f"Ignoring {reason} of series {item.series_number} {paths[0]}"
                    )
                    item.status = "filtered"
                    continue
            if not manufacturer(first):
                item.warnings.append(
                    "Unable to determine manufacturer (0008,0070), so conversion is not tuned for vendor."
                )
            load_failure = next((ds._dcm2niix_load_failure for ds in slices
                                 if hasattr(ds, "_dcm2niix_load_failure")), None)
            if load_failure is not None:
                item.messages.extend(load_failure["messages"])
                item.warnings.extend(load_failure["warnings"])
                item.status = "failed"
                continue
            if mosaic:
                validate_mosaic_series(slices)
                from .siemens.timing import corrected_csa

                csa, _ = corrected_csa(slices)
                spacing = validate_stack([first])
            elif isinstance(slices, ParRecSeries):
                spacing = slices.slice_spacing
            elif isinstance(slices, EnhancedSeries):
                is_xa_volume = getattr(first, "_dcm2niix_xa_multiframe", False)
                geometry_count = 1 if is_xa_volume else slices.geometry_count
                validate_stack(volume[:geometry_count])
                spacing = slices.slice_spacing
                for start in range(spatial, len(slices), spatial):
                    validate_stack(slices[start : start + geometry_count])
            else:
                spacing = validate_stack(slices)
            overlays = [read_overlays(ds, item.messages) for ds in slices]
            if count > 1 and any(o.offsets for o in overlays):
                raise UnsupportedInputError("four-dimensional overlay output is not yet verified")
            plan = (
                slices.scaling_plan()
                if isinstance(slices, (EnhancedSeries, ParRecSeries))
                else scaling_plan(slices)
            )
            slope, intercept = plan.nifti_parameters(options.philips_precise)
            if options.verbosity and not isinstance(slices, ParRecSeries):
                item.messages.append(f"Converting {paths[0]}")
            voxels = assemble(slices, item.warnings, bids_only=options.bids_only)
            if not options.bids_only:
                voxels = plan.apply(voxels)
            rotate = (
                options.rotate_3d
                and first.get("MRAcquisitionType") == "3D"
                and "EP" not in str(first.get("ScanningSequence", ""))
                and not str(first.get("EchoPlanarPulseSequence", "")).upper().startswith("Y")
                and spatial > 1
                and count == 1
            )
            if mosaic and csa is not None:
                voxels = split_mosaic(voxels, csa.mosaic_slices)
                header, flip_z = build_mosaic_header(
                    first, csa, voxels.dtype, slope, intercept, options.flip_y, volumes=len(slices)
                )
            elif uih_grid:
                if any(getattr(ds, "_dcm2niix_uih_grid", 0) != uih_grid for ds in slices):
                    raise UnsupportedInputError("UIH slice count varies between grid volumes")
                voxels = split_mosaic(voxels, uih_grid, rectangular=True)
                header, flip_z = build_ct_header(
                    first, first._dcm2niix_uih_last, uih.grid_shape(first), spacing, voxels.dtype,
                    slope=slope, intercept=intercept, flip_y=options.flip_y,
                )
                if len(slices) > 1:
                    header["dim"][0], header["dim"][4] = 4, len(slices)
            else:
                header, flip_z = build_ct_header(
                    first,
                    volume[1] if len(volume) > 1 and any(getattr(ds, "_dcm2niix_missing_position", False)
                                                        for ds in volume) else volume[-1],
                    (voxels.shape[0], voxels.shape[1], spatial),
                    spacing,
                    voxels.dtype,
                    slope=slope,
                    intercept=intercept,
                    flip_y=options.flip_y and not rotate,
                    acquisition_times=None
                    if enhanced
                    else [acquisition_datetime(ds)[1] for ds in volume],
                )
                if count > 1:
                    header["dim"][0], header["dim"][4] = 4, count
                    if not options.bids_only:
                        voxels = voxels.reshape((*voxels.shape[:2], spatial, count), order="F")
            if isinstance(slices, ProjectionSeries):
                item.warnings.extend(slices.post_header_warnings)
            elif not getattr(first, "_dcm2niix_projection", False):
                if spatial > 1 and not getattr(first, "_dcm2niix_report_orientation", True):
                    from .dicom.filters import is_derived

                    derived = is_derived(first) or (
                        int(first.BitsAllocated) == 8 and int(first.get("SamplesPerPixel", 1)) == 3
                        and manufacturer(first) == "Siemens"
                    )
                    message = ("probably not a problem: derived image" if derived else
                               "Type 1 attribute: not a valid DICOM")
                    series_text = "" if derived else f" Series {first.SeriesNumber}"
                    item.messages.append(f"Unable to determine spatial orientation: 0020,0037 missing ({message}){series_text}")
                if getattr(first, "_dcm2niix_guessed_direction", False):
                    from .dicom.filters import is_derived

                    suffix = " (derived image)" if is_derived(first) else ""
                    item.warnings.append("Unable to determine slice direction: please check whether slices are flipped" + suffix)
                if spatial > 1 and getattr(first, "_dcm2niix_missing_position", False):
                    item.warnings.append("Bogus spatial matrix (perhaps non-spatial image): inspect spatial orientation")
            if options.image_comments:
                header["aux_file"] = (
                    b""
                    if options.image_comments == "\t"
                    else options.image_comments.encode("ascii")
                )
            timing = getattr(slices, "timing", None)
            if timing is not None and timing.repetition_seconds is not None:
                header["pixdim"][4] = timing.repetition_seconds
            rescue_protocol_name(first)
            metadata_args = (
                first,
                options.anonymize,
                plan.first,
                options.philips_precise,
                options.image_comments,
            )
            if first.Modality == "MR" or (getattr(first, "_dcm2niix_missing_modality", False)
                                          and str(first.SOPClassUID) == "1.2.840.10008.5.1.4.1.1.4"):
                asl_warnings: list[str] = []
                mr_slices = volume if enhanced else slices
                timing_slices = 1 if enhanced else spatial
                if getattr(first, "_dcm2niix_xa_multiframe", False):
                    mr_slices, timing_slices = slices, spatial
                item.metadata = mr_metadata(
                    *metadata_args,
                    slices=mr_slices,
                    spatial_slices=timing_slices,
                    flip_y=options.flip_y,
                    flip_z=flip_z,
                    ge_diffusion_cycling=options.ge_diffusion_cycling,
                    asl_warnings=asl_warnings,
                )
                if manufacturer(first) == "GE":
                    from .ge.timing import acquisition_timing

                    ge_timing = acquisition_timing(
                        first, timing_slices, len(mr_slices) // timing_slices, flip_z,
                        cycling_override=options.ge_diffusion_cycling,
                        timer_slices=mr_slices if options.ge_test_slice_timer else (),
                    )
                    item.warnings.extend(ge_timing.warnings)
                    results.messages.extend(ge_timing.messages)
                else:
                    item.warnings.extend(
                        mr_slice_timing(mr_slices, flip_z, spatial_slices=timing_slices)[2]
                    )
                if options.bids and manufacturer(first) == "Siemens":
                    from .siemens.ascii import metadata_warnings

                    item.warnings.extend(metadata_warnings(mr_slices))
                    item.warnings.extend(asl_warnings)
                if pepolar_guess(first, spatial):
                    item.warnings.append(PEPOLAR_WARNING)
            elif isinstance(slices, ParRecSeries):
                item.metadata = slices.metadata(*metadata_args)
            elif first.Modality == "PT":
                item.metadata = pet_metadata(
                    *metadata_args, slices=slices, spatial_slices=spatial, timing=timing
                )
            else:
                item.metadata = ct_metadata(*metadata_args)
            guess = item.metadata.get("BidsGuess", [])
            if (
                options.ignore_derived
                and guess
                and any(token in guess[0] for token in ("discard", "derived"))
            ):
                item.messages.append(
                    f"Ignoring derived image(s) of series {item.series_number} {paths[0]}"
                )
                item.status = "filtered"
                continue
            if (
                first.Modality in ("CT", "PT")
                and count > 1
                and spatial > 1
                and str(first.get("Manufacturer", "")).upper().startswith("GE")
            ):
                item.warnings.append(
                    f"Unable to determine GE Slice timing, no Protocol Data Block GE (0025,101B): {first.filename}"
                )
            if timing is not None and first.Modality != "PT":
                item.metadata = apply_timing_metadata(item.metadata, timing)
            template = options.filename
            if template.lower().endswith(".dcm") and not (
                options.single_file and source.is_file() and not scan.from_list
            ):
                template = template[:-4]  # nii_loadDirCore removes the rename extension.
            bids_name = BidsName(destination, options.bids_subject, options.bids_session, guess, item.messages)
            name = create_filename(first, template, directory_spelling(options.input_spelling), item.warnings,
                                   terse=options.terse, bids_name=bids_name)
            proposed = bids_name.root / name
            item.generated_files.extend(bids_name.generated)
            base = resolve_collision(proposed, options.conflict, item.warnings)
            if base is None:
                item.status = "skipped"
                continue
            base.parent.mkdir(parents=True, exist_ok=True)
            if options.series_numbers:
                crc = series_crc(first)
                echo = int(first.get("EchoNumbers", 0) or 0)
                selector = crc + (echo / 10 if echo > 1 else 0)
                if any(number < 0 for number in options.series_numbers):
                    if not options.bids_only:
                        label = f"{crc}.{echo}" if echo > 1 else str(crc)
                        item.messages.extend([f"\t{label}\t{base}", f" {first.filename}"])
                    item.status = "listed"
                    continue
                if not any(
                    abs(number - selector) <= sys.float_info.epsilon
                    for number in options.series_numbers
                ):
                    item.status = "filtered"
                    continue
            if options.bids:
                path = Path(str(base) + ".json")
                write_metadata(path, item.metadata)
                item.generated_files.append(path)
            elif options.bids_only:
                item.messages.append(
                    f"Input-only mode: no BIDS/NIfTI output generated for '{base}'"
                )
            if not options.bids_only:
                if options.text_report:
                    from .conversion.text_sidecar import path_spellings, write_text

                    input_name, output_name = path_spellings(
                        options, folder, destination, str(slices[-1].filename), base
                    )
                    item.generated_files.append(write_text(base, first, header, input_name, output_name))
                diffusion = None
                if mosaic:
                    diffusion = diffusion_sidecars(slices, flip_y=options.flip_y, bids=options.bids)
                elif uih_grid:
                    diffusion = uih.diffusion_sidecars(slices, options.flip_y, options.bids)
                elif manufacturer(first) == "UIH" and 0x00651037 in first:
                    diffusion = uih.diffusion_sidecars(slices[::spatial], options.flip_y, options.bids)
                elif is_classic_csa(first):
                    diffusion = classic_diffusion_sidecars(slices, spatial, flip_y=options.flip_y, bids=options.bids)
                elif manufacturer(first) == "GE" and is_ge_diffusion(first):
                    diffusion = ge_diffusion_sidecars(slices, spatial, flip_y=options.flip_y, bids=options.bids)
                elif is_classic_canon_dwi(first):
                    diffusion = canon_diffusion_sidecars(slices, spatial, flip_y=options.flip_y, bids=options.bids)
                elif public_diffusion.classic_diffusion(first):
                    diffusion = public_diffusion.sidecars(slices, spatial, options.flip_y, options.bids)
                elif is_classic_philips_dwi(first):
                    diffusion = philips_diffusion_sidecars(slices, spatial, flip_y=options.flip_y, bids=options.bids)
                elif isinstance(slices, ParRecSeries):
                    diffusion = slices.diffusion_sidecars(options.flip_y, options.bids)
                elif isinstance(slices, EnhancedSeries) and slices.diffusion_gradients:
                    diffusion = write_gradients(
                        first, slices.diffusion_gradients, options.flip_y, options.bids
                    )
                if diffusion is not None:
                    sidecars = (
                        diffusion.files
                        if options.output_format == "nifti"
                        else diffusion.initial_zero_files
                    )
                    for suffix, content in sidecars.items():
                        sidecar = Path(str(base) + suffix)
                        sidecar.write_bytes(content)
                        item.generated_files.append(sidecar)
                    item.messages.extend(diffusion.messages)
                    item.warnings.extend(diffusion.warnings)

                def save_image(suffix, image_header, data, vectors=None):
                    image_base = Path(str(base) + suffix)
                    if options.output_format != "nifti":
                        item.generated_files.extend(write_foreign(image_base, image_header, data, first,
                                                                  options, item.warnings, vectors))
                        return
                    path = Path(str(image_base) + (".nii.gz" if options.compress else ".nii"))
                    path = write_nifti(
                        path,
                        image_header,
                        data,
                        options.compress,
                        options.compression_level,
                        options.byte_order,
                        warnings=item.warnings,
                        piped_gzip=options.piped_gzip,
                    )
                    item.generated_files.append(path)

                item.messages.extend(plan.information())
                roi_header = header.copy()
                roi_header.set_data_dtype("uint8")
                roi_header["dim"][0] = 3
                roi_header["scl_slope"], roi_header["scl_inter"] = 1, 0
                for number, mask in volumes(slices, overlays, item.warnings):
                    mask_header = roi_header.copy()
                    if flip_z:
                        mask = flip_image(mask, 2)
                    if rotate:
                        mask = set_ortho(mask, mask_header)
                    elif options.flip_y:
                        mask = flip_image(mask, 1)
                    save_image(f"_ROI{number}", mask_header, mask)
                if flip_z:
                    voxels = flip_image(voxels, 2)
                if options.output_format == "mgh":
                    voxels = convert_uint16(voxels, header)
                voxels = apply_integer_range(
                    voxels, header, first, options.integer_range, item.messages
                )
                if rotate:
                    voxels = set_ortho(voxels, header)
                elif options.flip_y:
                    voxels = flip_image(voxels, 1)
                else:
                    item.messages.append(
                        "DICOM row order preserved: may appear upside down in tools that ignore spatial transforms"
                    )
                angle = float(gantry_tilt(first))
                if options.output_format != "nifti":
                    bake_integer_scaling(header, voxels)
                base_header = original_tilt_header(header, angle) if angle else header

                def save_numbered(suffix, image_header, all_voxels):
                    volume_header = image_header.copy()
                    volume_header["dim"][0] = 3
                    volume_header["dim"][4:8] = 0
                    output_volumes = all_voxels.shape[3] if all_voxels.ndim == 4 else 1
                    digits = len(str(output_volumes))
                    for index in range(output_volumes):
                        data = all_voxels[:, :, :, index] if all_voxels.ndim == 4 else all_voxels
                        save_image(f"{suffix}_{index + 1:0{digits}d}", volume_header, data)

                if diffusion and diffusion.adc_count:
                    if diffusion.volume_order:
                        voxels = voxels[..., list(diffusion.volume_order)]
                    if options.ignore_derived:
                        item.messages.append("Ignoring derived diffusion image(s). Better isotropic and ADC maps can be generated later processing.")
                    elif options.split_3d:
                        save_numbered("_ADC", base_header, voxels)
                    else:
                        save_image("_ADC", base_header, voxels)
                    keep = voxels.shape[3] - diffusion.adc_count
                    voxels = voxels[:, :, :, :keep]
                    base_header["dim"][4] = keep
                    if keep < 2:
                        base_header["dim"][0] = 3
                        voxels = voxels[:, :, :, 0]
                if options.split_3d and options.output_format == "nifti":
                    save_numbered("", base_header, voxels)
                else:
                    save_image("", base_header, voxels, diffusion.vectors if diffusion else None)
                if in_memory:
                    payload = nifti_payload(base_header, voxels, options.byte_order)
                    item.image = nib.Nifti1Image.from_file_map(
                        {"image": nib.FileHolder(fileobj=io.BytesIO(payload))}
                    )
                distances = getattr(slices, "slice_distances", None)
                correction_suffix = ""
                if angle:
                    tilted = correct_tilt(header, voxels, angle, first, distances)
                    item.messages.extend(tilted.messages)
                    header, voxels = tilted.header, tilted.voxels
                    correction_suffix = "_Tilt"
                    if tilted.write_companion:
                        save_image("_Tilt_1", header, voxels)
                if distances is not None:
                    if str(first.get("DerivationDescription", "")).upper() == "MEDCOM_RESAMPLED":
                        item.messages.append(
                            "Slice thickness correction skipped: 0008,2111 reports RESAMPLED"
                        )
                    else:
                        corrected = equalize_slice_spacing(header, voxels, distances)
                        item.messages.extend(corrected.messages)
                        if corrected.exit_code:
                            item.status = "failed"
                        elif corrected.header is not None and corrected.voxels is not None:
                            save_image(
                                correction_suffix + "_Eq_1", corrected.header, corrected.voxels
                            )
                if rotate and options.crop and int(header["dim"][3]) > 1:
                    cropped = crop_volume(voxels, header, item.messages)
                    if cropped is None:
                        item.status = "failed"
                    else:
                        save_image("_Crop_1", *cropped)
        except CharLSFailure as exc:
            item.status = "failed"
            item.messages.append(str(exc))
        except (ConversionError, OSError, ValueError, TypeError, OverflowError) as exc:
            item.status = "failed"
            item.errors.append(str(exc))
            if isinstance(exc, JNIfTICompressionError) and exc.partial_path is not None:
                item.generated_files.append(exc.partial_path)
        finally:
            if progress is not None:
                early = isinstance(slices, (EnhancedSeries, ParRecSeries, EcatSeries))
                succeeded = item.status in ("success", "filtered", "listed")
                progress.group((1 if early else len(item.input_files)) if succeeded else 0, early)
    if progress is not None and options.search_only == "n":
        progress.finish()
    results.warnings.extend(w for item in results.series for w in item.warnings)
    results.messages.extend(m for item in results.series for m in item.messages)
    results.errors = [e for item in results.series for e in item.errors]
    completed = {"success", "filtered", "listed"}
    if results.errors or any(item.status not in completed for item in results.series):
        converted = sum(
            (1 if isinstance(group, ParRecSeries) else len(item.input_files))
            for item, group in zip(results.series, groups)
            if item.status in completed
        )
        if converted:
            results.errors.append(f"Converted {converted} of {scan.candidates} files")
            results.exit_code = 8
        elif not direct and not scan.from_list and all(isinstance(group, EcatSeries) for group in groups):
            # searchDirForDICOM counts ECAT files only when their immediate conversion
            # succeeds. nii_loadDirCore returns kEXIT_NO_VALID_FILES_FOUND otherwise.
            results.exit_code = 2
            if options.depth > 0:
                results.errors.append(
                    f"Unable to find any DICOM images in {folder} (or subfolders {options.depth} deep)"
                )
        else:
            results.exit_code = 1
        results.status = "partial" if results.generated_files else "failed"
    results.errors[:0] = scan.errors
    return results
