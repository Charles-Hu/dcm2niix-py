"""NRRD0005 writer from console/nii_dicom_batch.cpp::nii_saveNRRD.

dcm2niix 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55, copyright 2014–2021
Chris Rorden, BSD-3-Clause. Upstream credits the NRRD transforms to Tashrif Billah.
"""

import math
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

from ..constants import UPSTREAM_TAG
from ..dicom.reader import manufacturer
from ..exceptions import ConversionError
from ..geometry.core import mat33_inverse, mat33_mul
from ..nifti.miniz import gzip_nifti


def _triple(values) -> str:
    return "(" + ",".join(f"{float(value):g}" for value in values) + ")"


def _dicom_fields(ds: Dataset) -> list[str]:
    lines = []

    def string(tag: str, attribute: str) -> None:
        value = ds.get(attribute, "")
        if isinstance(value, (MultiValue, list, tuple)):
            value = "\\".join(str(v) for v in value)
        if value:
            lines.append(f"DICOM_{tag}:={value}")

    def number(tag: str, attribute: str) -> None:
        value = np.float32(ds.get(attribute, 0) or 0)
        if value > 0:
            lines.append(f"DICOM_{tag}:={float(value):g}")

    if ds.get("Modality") in ("CT", "MR"):
        string("0008_0060_Modality", "Modality")
    vendors = {
        "GE": "GE MEDICAL SYSTEMS",
        "Philips": "Philips Medical Systems",
        "Siemens": "SIEMENS",
    }
    vendor = vendors.get(manufacturer(ds))
    if vendor:
        lines.append(f"DICOM_0008_0070_Manufacturer:={vendor}")
    string("0008_1090_ManufacturerModelName", "ManufacturerModelName")
    string("0018_0022_ScanOptions", "ScanOptions")
    acq = str(ds.get("MRAcquisitionType", "")).upper()[:2]
    if acq in ("2D", "3D"):
        lines.append(f"DICOM_0018_0023_MRAcquisitionType:={acq}")
    number("0018_0080_RepetitionTime", "RepetitionTime")
    if float(ds.get("EchoTime", 0) or 0) != 0:
        number("0018_0081_EchoTime", "EchoTime")
    else:
        number("0018_1152_XRayExposure", "Exposure")
    number("0018_0083_NumberOfAverages", "NumberOfAverages")
    number("0018_0087_MagneticFieldStrength", "MagneticFieldStrength")
    string("0018_1020_SoftwareVersions", "SoftwareVersions")
    number("0018_1314_FlipAngle", "FlipAngle")
    return lines


def _dwi(header, sform, vectors, ds) -> list[str]:
    if int(header["dim"][0]) <= 3 or not vectors or len(vectors) >= 131070:
        return []
    inverse = mat33_inverse(np.diag(header["pixdim"][1:4]))
    frame = mat33_mul(inverse, sform[:, :3])
    maximum = max((v[0] for v in vectors), default=0)
    threshold = 50 if manufacturer(ds) == "Siemens" else 6
    lines = [
        "measurement frame: " + " ".join(_triple(col) for col in frame.T),
        "modality:=DWMRI",
        f"DWMRI_b-value:={float(maximum):g}",
    ]
    for i, (b, *direction) in enumerate(vectors):
        if b > threshold and all(abs(v) <= 0.0001 for v in direction):
            value = "isotropic" if abs(maximum - b) <= 0.0001 else f"isotropic b={float(b):g}"
        else:
            factor = np.float32(math.sqrt(float(b / maximum))) if maximum > 0 else np.float32(0)
            value = " ".join(f"{float(factor * v):.17g}" for v in direction)
        lines.append(f"DWMRI_gradient_{i:04d}:={value}")
    return lines


def write_nrrd(
    base: Path,
    header: nib.Nifti1Header,
    voxels: np.ndarray,
    ds: Dataset,
    compress: bool,
    level: int,
    warnings: list[str],
    vectors=None,
) -> list[Path]:
    dim = header["dim"]
    rank = int(dim[0])
    code = int(header["datatype"])
    rgb = code == 128
    types = {
        128: "uint8",
        2: "uint8",
        4: "int16",
        512: "uint16",
        16: "float",
        8: "int32",
        64: "double",
    }
    data = voxels.astype(header.get_data_dtype().newbyteorder("="), copy=False).tobytes(order="F")
    if compress and len(data) >= 2147483647:
        warnings.append("Saving huge image uncompressed (many GZip tools have 2 Gb limit).")
        compress = False
    path = Path(str(base) + (".nhdr" if compress else ".nrrd"))
    raw_path = Path(str(base) + ".raw.gz")
    lines = [
        "NRRD0005",
        "# Complete NRRD file format specification at:",
        "# http://teem.sourceforge.net/nrrd/format.html",
        f"# dcm2niix {UPSTREAM_TAG} NRRD export transforms by Tashrif Billah",
    ]
    if code not in types:
        path.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
        raise ConversionError(f"Unknown NRRD datatype {code}")
    rgb_none = " none" if rgb else ""
    sizes = (["3"] if rgb else []) + [str(n) for n in dim[1 : rank + 1]]
    lines.extend(
        [
            f"type: {types[code]}",
            f"dimension: {rank + int(rgb)}",
            "space: right-anterior-superior",
            "sizes: " + " ".join(sizes),
        ]
    )
    thickness = float(np.float32(ds.get("SliceThickness", 0) or 0))
    if thickness > 0 and rank >= 3:
        lines.append(f"thicknesses: NaN NaN {thickness:g}" + " NaN" * (rank - 3))
    lines.extend([f"endian: {sys.byteorder}", "encoding: gzip" if compress else "encoding: raw"])
    if compress:
        lines.append(f"data file: {raw_path.name}")
    sform = np.array([header[name] for name in ("srow_x", "srow_y", "srow_z")])
    lines.extend(
        [
            'space units: "mm" "mm" "mm"',
            "space origin: " + _triple(sform[:, 3]),
            "space directions:"
            + rgb_none
            + " "
            + " ".join(_triple(c) for c in sform[:, :3].T)
            + " none" * (rank - 3),
            "centerings:" + rgb_none + " cell cell cell" + (" ???" if rank >= 4 else ""),
            "kinds:"
            + (" RGB-color" if rgb else "")
            + " space" * min(rank, 3)
            + " list" * (rank - 3),
        ]
    )
    slope, intercept = float(header["scl_slope"]), float(header["scl_inter"])
    eps = np.finfo(np.float32).eps
    if code not in (16, 64) and (abs(slope - 1) > eps or abs(intercept) > eps):
        low, high = {4: (-32768, 32767), 8: (-2147483648, 2147483647), 512: (0, 65535)}.get(
            code, (0, 255)
        )
        lines += [
            f"oldmin: {low * slope + intercept:8.8f}",
            f"oldmax: {high * slope + intercept:8.8f}",
        ]
    lines.extend(_dicom_fields(ds))
    lines.extend(_dwi(header, sform, vectors, ds))
    preamble = ("\n".join(lines) + "\n\n").encode("latin-1")
    if compress:
        path.write_bytes(preamble)
        raw_path.write_bytes(gzip_nifti(data, level))
        return [path, raw_path]
    path.write_bytes(preamble + data)
    return [path]
