"""nii_saveText from nii_dicom_batch.cpp at 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.

Copyright 2014–2021 Chris Rorden, BSD-3-Clause. This opt-in legacy report
contains identity fields independently of the BIDS anonymization setting.
"""

import os
import platform
import sys
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

from ..constants import UPSTREAM_TAG
from ..dicom.grouping import crc32_text, study_datetime
from ..dicom.identifiers import signed32
from ..dicom.reader import manufacturer, protocol_name
from ..exceptions import UnsupportedInputError
from ..options import ConversionOptions
from ..siemens.private import coil_name


def _build_string() -> str:
    machine = platform.machine().lower()
    if sys.platform == "win32" and machine in ("amd64", "x86_64"):
        suffix = "MSC1942 "
    elif sys.platform == "darwin" and machine in ("arm64", "aarch64"):
        suffix = "Clang12.0.0 ARM"
    elif sys.platform == "darwin" and machine == "x86_64":
        suffix = "Clang11.0.0 x86-64"
    elif sys.platform == "linux" and machine == "x86_64":
        suffix = "GCC8.4.0 x86-64"
    else:
        raise UnsupportedInputError("no locked compiler identification for legacy text on this platform")
    return f"{UPSTREAM_TAG}  (JP2:OpenJPEG) (JP-LS:CharLS) {suffix}"


def _number(value) -> str:
    return f"{float(np.float32(value or 0)):g}"


def path_spellings(
    options: ConversionOptions, folder: Path, destination: Path, source: str, base: Path
) -> tuple[str, str]:
    raw = options.input_spelling
    direct = Path(raw).is_file()
    if direct:
        split_at = raw.rfind("/") if "/" in raw else raw.rfind("\\")
        directory = raw[:split_at] if split_at >= 0 else "."
    else:
        directory = raw
    if direct and options.single_file and Path(raw).suffix.lower() == ".txt":
        source_name = source
    elif direct and options.single_file and Path(raw) == Path(source):
        source_name = raw
    else:
        source_name = os.path.join(directory, str(Path(source).relative_to(folder)))
    output_name = os.path.join(options.output_spelling or directory, str(base.relative_to(destination)))
    return source_name, output_name


def write_text(base: Path, ds: Dataset, header, input_name: str, output_name: str) -> Path:
    scanning = ds.get("ScanningSequence", "")
    if isinstance(scanning, (MultiValue, list, tuple)):
        scanning = "\\".join(map(str, scanning))
    coil = coil_name(ds) if manufacturer(ds) == "Siemens" else str(ds.get("ReceiveCoilName", ""))
    orientation = ds.get("ImageOrientationPatient", (0,) * 6)
    sex = str(ds.get("PatientSex", ""))[:1].upper()
    fields = [
        "Field Strength:", _number(ds.get("MagneticFieldStrength")),
        "ProtocolName:", protocol_name(ds),
        "ScanningSequence00180020:", str(scanning),
        "TE:", _number(ds.get("EchoTime")),
        "TR:", _number(ds.get("RepetitionTime")),
        "SeriesNum:", str(int(ds.SeriesNumber)),
        "AcquNum:", str(int(ds.get("AcquisitionNumber", 0) or 0)),
        "ImageNum:", str(int(ds.InstanceNumber)),
        "ImageComments:", str(ds.get("ImageComments", "")),
        "DateTime:", f"{study_datetime(ds):f}",
        "Name:", str(ds.get("PatientName", "")),
        "ConvVers:", _build_string(),
        "DoB:", str(ds.get("PatientBirthDate", "")),
        "Gender:", sex if sex in ("M", "F", "O") else "?",
        "Age:", str(ds.get("PatientAge", "")),
        "DimXYZT:", *(str(int(value)) for value in header["dim"][1:5]),
        "Coil:", str(signed32(crc32_text(coil))),
        "EchoNum:", str(int(ds.get("EchoNumbers", 0) or 0)),
        "Orient(6)", *(_number(value) for value in orientation),
        "bitsAllocated", str(int(ds.BitsAllocated)),
        "InputName",
    ]
    path = Path(str(base) + ".txt")
    contents = b"\t".join([os.fsencode(output_name), "\t".join(fields).encode("latin-1"), os.fsencode(input_name)])
    path.write_bytes(contents + os.linesep.encode("ascii"))
    return path
