"""searchDirRenameDICOM and copyFile from console/nii_dicom_batch.cpp.

Source 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55, copyright 2014–2021
Chris Rorden, BSD-3-Clause. Rename mode copies the original DICOM stream.
"""

import shutil
from pathlib import Path

from pydicom.errors import InvalidDicomError

from ..dicom.filters import ignore_reason
from ..dicom.identifiers import prepare_identifiers
from ..dicom.input import InputScan, read_candidate
from ..dicom.paths import directory_spelling, entries, is_dicomdir, readable
from ..dicom.text import prepare_text
from ..exceptions import ConversionError
from ..options import ConversionOptions
from .bids_name import BidsName
from .naming import filename, resolve_collision


class RenameDirectoryError(ConversionError):
    """tinydir_open_sorted failed before copying entries from this directory."""


def _ordered_files(directory: Path, remaining: int, messages: list[str] | None):
    try:
        items = list(entries(directory, ordered=True, messages=messages))
    except OSError as exc:
        if messages is not None:
            messages.append(f"Unable to open {directory}")
        raise RenameDirectoryError(str(directory)) from exc
    for item, is_directory in items:
        if item.name.startswith("."):
            continue
        if is_directory:
            if remaining > 0:
                yield from _ordered_files(item, remaining - 1, messages)
        elif not is_dicomdir(item.name):
            yield item


def rename_dicom(folder: Path, destination: Path, options: ConversionOptions, result) -> None:
    from ..api import SeriesResult

    scan = InputScan(warnings=result.warnings, messages=result.messages)
    converted = 0
    for source in _ordered_files(folder, options.depth, result.messages if options.verbosity else None):
        try:
            ds = read_candidate(source, scan)
        except InvalidDicomError:
            continue
        if ds is None:
            continue
        if "InstanceNumber" not in ds and not any(tag in ds for tag in (0x7FE00010, 0x7FE00008, 0x7FE00009)):
            continue
        prepare_text(ds)
        prepare_identifiers(ds, scan.warnings)
        if int(ds.InstanceNumber) <= 0:
            continue
        reason = ignore_reason(ds)
        if options.ignore_derived and reason:
            label = "localizer" if reason.startswith("localizer") else "derived"
            result.messages.append(f"Ignoring {label} {source}")
            continue
        if int(ds.get("EchoNumbers", 0) or 0) > 1:
            ds._dcm2niix_multi_echo = True
        bids_name = BidsName(destination, options.bids_subject, options.bids_session, [], result.messages)
        name = filename(ds, options.filename, directory_spelling(options.input_spelling), result.warnings, terse=options.terse,
                        rename=True, bids_name=bids_name)
        target = resolve_collision(bids_name.root / name, options.conflict, result.warnings)
        if target is None:
            raise ConversionError("Unable to rename all DICOM images.")
        target.parent.mkdir(parents=True, exist_ok=True)
        item = SeriesResult(str(ds.SeriesInstanceUID), int(ds.SeriesNumber), [source], status="renamed")
        item.generated_files.extend(bids_name.generated)
        if readable(target):
            result.warnings.append(f"Naming conflict (duplicates?): '{source}' '{target}'")
            item.status = "skipped"
        else:
            with source.open("rb") as original, target.open("wb") as clone:
                shutil.copyfileobj(original, clone, length=32768)
            item.generated_files.append(target)
        result.series.append(item)
        if options.verbosity:
            result.messages.append(f"Renaming {source} -> {target}")
        converted += 1
    result.messages.append(f"Converted {converted} DICOMs")
