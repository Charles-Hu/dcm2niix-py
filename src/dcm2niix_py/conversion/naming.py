"""Restricted port of nii_createFilename and niiExists.

Source console/nii_dicom_batch.cpp, commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

from ..dicom.filters import media_storage_flags
from ..dicom.paths import basename, readable
from ..dicom.reader import manufacturer, protocol_name
from ..dicom.text import clean_filename
from ..exceptions import ConversionError, UnsupportedInputError
from ..mr.components import component_flags, is_multi_echo
from ..philips.asl import label_type as philips_asl_label
from ..philips.asl import repeat_number
from ..siemens.private import coil_name
from .bids_name import BidsName

BIDS_WARNING = "hazardous (%h) or volatile (%v) bids naming experimental"


def filename(
    ds: Dataset,
    template: str,
    input_path: str | Path,
    warnings: list[str] | None = None,
    *,
    terse: bool = False,
    rename: bool = False,
    bids_name: BidsName | None = None,
) -> str:
    from ..dicom.grouping import study_datetime

    vendor = manufacturer(ds)
    echo = int(ds.get("EchoNumbers", 0) or 0)
    run = repeat_number(ds) if vendor == "Philips" else int(ds.get("TemporalPositionIdentifier", -1) or 0)
    if vendor == "GE" and 0x001910A2 in ds:
        value = ds[0x001910A2].value
        if isinstance(value, bytes):
            little = str(ds.file_meta.TransferSyntaxUID) != "1.2.840.10008.1.2.2"
            value = int.from_bytes(value, "little" if little else "big", signed=True)
        run = max(run, int(value))
    scanning = ds.get("ScanningSequence", "")
    if isinstance(scanning, (MultiValue, tuple, list)):
        scanning = "\\".join(str(part) for part in scanning)
    sex = str(ds.get("PatientSex", "?"))[:1].upper()
    sex = sex if sex in ("M", "F", "O") else "?"
    weight = float(np.float32(ds.get("PatientWeight", 0) or 0))
    weight_int = math.floor(weight + 0.5) if weight >= 0 else math.ceil(weight - 0.5)
    instance_uid = str(getattr(ds, "file_meta", Dataset()).get("MediaStorageSOPInstanceUID", ""))
    protocol = protocol_name(ds)
    substitutions = {
        "a": coil_name(ds) if vendor == "Siemens" else str(ds.get("ReceiveCoilName", "")),
        "b": ds.__dict__.get("_dcm2niix_image_basename", basename(str(getattr(ds, "filename", "")), 66)),
        "c": str(ds.get("ImageComments", "")),
        "d": str(ds.get("SeriesDescription", "")),
        "e": str(echo),
        "f": basename(input_path, 512),
        "g": str(ds.get("AccessionNumber", "")),
        "i": str(ds.get("PatientID", "")),
        "j": str(ds.SeriesInstanceUID),
        "k": str(ds.get("StudyInstanceUID", "")),
        "l": str(ds.get("PerformedProcedureStepDescription", "")),
        "n": str(ds.get("PatientName", "")),
        "o": instance_uid,
        "p": protocol,
        "q": str(scanning),
        "r": str(ds.InstanceNumber),
        "s": str(ds.SeriesNumber),
        "t": f"{study_datetime(ds):.0f}",
        "u": str(int(ds.get("AcquisitionNumber", 0) or 0)),
        "v": ("MRsolutions" if vendor == "MRSolutions" else vendor)
        if vendor not in ("", "Hitachi") else "NA",
        "w": f"dob{ds.get('PatientBirthDate', '')}g{sex}wt{weight_int}"
        + ("R" if "Richland" in str(ds.get("InstitutionName", "")) else ""),
        "x": str(ds.get("StudyID", "")),
        "y": str(run) * 2 if run >= 0 else "",
        "z": str(ds.get("SequenceName", "")),
        "m": {
            "Siemens": "Si",
            "GE": "GE",
            "Philips": "Ph",
            "Canon": "Ca",
            "Toshiba": "To",
            "UIH": "UI",
            "Bruker": "Br",
            "Mediso": "Me",
            "MRSolutions": "MR",
            "Hyperfine": "Hy",
        }.get(vendor, "NA"),
    }
    dcm_extension = template.lower().endswith(".dcm")
    if dcm_extension:
        template = template[:-4]
    template = template or "T%t_N%n_S%s"
    template = template.replace("\\", "\a").replace("/", "\a")
    parts = []
    echo_reported = False
    coil_reported = False
    image_reported = False
    postfixes = not terse
    position = 0
    while position < len(template):
        char = template[position]
        position += 1
        if char != "%":
            parts.append(char)
            continue
        key = template[position : position + 1].lower() or "p"
        position += 1
        if key in ("h", "v"):
            if bids_name is None:
                raise UnsupportedInputError("BIDS naming requires an output directory")
            if warnings is not None:
                warnings.append(BIDS_WARNING)
            expanded, suppress_postfix = bids_name.expand(ds, key == "v")
            parts.append(expanded)
            if suppress_postfix:
                postfixes = False
        if key == "e":
            echo_reported = True
        if key == "a":
            coil_reported = True
        if key == "r":
            image_reported = True
        if key == "o" and instance_uid:
            postfixes = False
        if warnings is not None:
            if key == "p" and not protocol:
                warnings.append(
                    "Unable to append protocol name (0018,1030) to filename (it is empty)."
                )
            elif key == "u" and not rename:
                warnings.append("'%u' in output filename can be misleading (issue 526)")
        if key in "0123456789":
            # The source uses three sequential tests with a shared cursor.
            for letter, number in (
                ("s", int(ds.SeriesNumber)),
                ("r", int(ds.InstanceNumber)),
                ("y", run),
            ):
                if template[position : position + 1].lower() == letter and (
                    letter != "y" or run >= 0
                ):
                    parts.append(f"{number:0{int(key)}d}")
                    if letter == "r":
                        image_reported = True
                    position += 1
        else:
            parts.append(substitutions.get(key, ""))
    output = "".join(parts)
    if postfixes and not coil_reported and getattr(ds, "_dcm2niix_coil_varies", False):
        output += "_c" + substitutions["a"]
    if postfixes and vendor == "Philips":
        from ..philips.acquisition import multiple_tr

        tr = float(np.float32(ds.get("RepetitionTime", 0) or 0))
        if tr > 0 and multiple_tr(ds):
            output += f"_r{tr:g}"
    if postfixes and not echo_reported and (is_multi_echo(ds) or echo > 1):
        te = float(np.float32(ds.get("EchoTime", 0) or ds.get("Exposure", 0) or 0))
        output += f"_e{te:g}" if echo < 1 and te > 0 else f"_e{echo}"
    if getattr(ds, "_dcm2niix_nonparallel", False) and not image_reported:
        output += f"_i{int(ds.InstanceNumber):05d}"
    if postfixes and (ds.get("Modality") == "MR" or "ComplexImageComponent" in ds):
        flags = component_flags(ds)
        if flags.imaginary:
            output += "_imaginary"
        if flags.real:
            output += "_fieldmaphz" if flags.phase_map_hz else "_real"
        if flags.phase:
            output += "_phMag" if flags.magnitude else "_ph"
    trigger = float(np.float32(ds.get("TriggerTime", 0) or 0))
    if postfixes and vendor == "Philips" and trigger >= 1 and not philips_asl_label(ds):
        output += f"_t{math.floor(trigger + 0.5)}"
    storage = media_storage_flags(ds)
    # DirectoryRecordSequence sets isRawDataStorage separately and does not imply isDerived.
    if storage.raw or "DirectoryRecordSequence" in ds:
        output += "_Raw"
    if storage.presentation:
        output += "_PS"
    if dcm_extension:
        output += ".dcm"
    if output.startswith("."):
        output = "_" + output[1:]
    # The source uses !defined(_WIN64) || !defined(_WIN32), including 32-bit Windows.
    if os.name != "nt" or sys.maxsize <= 2**32:
        output = output.replace("`", "_")
    output = "".join(
        "_" if c in '\\ /<>:;"$*|?' or (ord(c) < 32 and c != "\a") else c for c in output
    )
    output = re.sub("_+", "_", clean_filename(output)).replace("\a", "/") or "dcm2nii_invalidName"
    # Workspace confinement is an explicit safety restriction, not equivalence.
    if Path(output).is_absolute() or ".." in Path(output).parts:
        raise ConversionError("output filename must stay inside output_dir")
    return output


def resolve_collision(base: Path, behavior: int, warnings: list[str]) -> Path | None:
    def exists(path: Path) -> bool:
        return any(readable(Path(str(path) + ext)) for ext in (".nii", ".nii.gz", ".nrrd", ".nhdr"))

    if exists(base) and behavior == 0:
        warnings.append(f"Skipping existing file named {base}")
        return None
    if exists(base) and behavior == 1:
        warnings.append(f"Overwriting existing file with the name {base}")
        for ext in (".nii", ".nii.gz", ".nrrd", ".nhdr", ".raw.gz", ".json", ".bval", ".bvec"):
            target = Path(str(base) + ext)
            if readable(target):
                try:
                    if target.is_dir() and not target.is_symlink():
                        target.rmdir()
                    else:
                        target.unlink()
                except OSError:
                    pass  # niiDeleteFnm ignores remove's return code.
        return base
    candidate = base
    index = 0
    while exists(candidate) and index < 26:
        candidate = Path(str(base) + chr(ord("a") + index))
        index += 1
    if index >= 26:
        raise ConversionError(f"Too many NIFTI images with the name {base}")
    return candidate
