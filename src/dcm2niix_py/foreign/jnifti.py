"""nii_savejnii and zmat_run, console/nii_dicom_batch.cpp at 98ecd0bec9a1dfab.

Copyright 2014–2021 Chris Rorden and contributors, BSD-3-Clause. JSON number
printing follows console/cJSON.cpp::print_number, Dave Gamble and cJSON
contributors, MIT. Encoding uses Python's standard-library Base64.
"""

import base64
import json
import math
import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from pydicom.dataset import Dataset

from .._platform import CLOUDFLARE_ZLIB
from ..bids.ct import RepeatedFields
from ..decoding.rle import PMSCT_PRIVATE_PIXEL, PMSCT_RLE1
from ..exceptions import ConversionError, JNIfTICompressionError
from ..nifti.miniz import deflate_raw
from ..nifti.storage import stored_bytes

CJSON_INT_MAX = (1 << 31) - 1

TYPES = {
    2: ("uint8", "uint8", 1, "U"),
    4: ("int16", "int16", 1, "I"),
    8: ("int32", "int32", 1, "l"),
    16: ("single", "single", 1, "d"),
    32: ("complex64", "double", 2, "D"),
    64: ("double", "double", 1, "D"),
    128: ("rgb24", "uint8", 3, "U"),
    256: ("int8", "int8", 1, "i"),
    512: ("uint16", "uint16", 1, "u"),
    768: ("uint32", "uint32", 1, "m"),
    1024: ("int64", "int64", 1, "L"),
    1280: ("uint64", "uint64", 1, "M"),
    1536: ("double128", "uint8", 16, "U"),
    1792: ("complex128", "double", 2, "D"),
    2048: ("complex256", "uint8", 32, "U"),
    2304: ("rgba32", "uint8", 4, "U"),
}
UNKNOWN_TYPE = ("", "uint8", 1, "U")
INTENTS = dict(zip(
    [0, *range(2, 25), *range(1001, 1012), *range(2001, 2006)],
    ["", *("corr ttest ftest zscore chi2 beta binomial gamma poisson normal ncftest ncchi2 logistic "
     "laplace uniform ncttest weibull chi invgauss extval pvalue logpvalue log10pvalue estimate "
     "label neuronames matrix symmatrix dispvec vector point triangle quaternion unitless tseries "
     "elem rgb rgba shape").split()], strict=True,
))
UNITS = {1: "m", 2: "mm", 3: "um", 8: "s", 16: "ms", 24: "us", 32: "hz", 40: "ppm", 48: "rad"}
SLICES = ("", "seq+", "seq-", "alt+", "alt-", "alt2+", "alt2-")
INFO = {
    "JNIFTIVersion": "0.5",
    "Comment": "Created by dcm2niix and NeuroJSON (http://neurojson.org)",
    "AnnotationFormat": "https://github.com/NeuroJSON/jnifti/blob/master/JNIfTI_specification.md",
    "SerialFormat": "http://json.org",
    "Parser": {
        "Python": "https://pypi.org/project/jdata\thttps://pypi.org/project/bjdata",
        "MATLAB": "https://github.com/NeuroJSON/jnifty",
        "JavaScript": "https://github.com/NeuroJSON/jsdata",
    },
}


def pixel_offset(ds: Dataset) -> int:
    """Source imageStart used by headerDcm2Nii before NIfTI-specific rewriting."""
    if "_dcm2niix_pixel_offset" in ds.__dict__:
        return int(ds.__dict__["_dcm2niix_pixel_offset"])
    private = getattr(ds, "file_meta", {}).get("TransferSyntaxUID") == PMSCT_RLE1
    tags: tuple[int, ...] = (0x7FE00008, 0x7FE00009, 0x7FE00010)
    if private:
        tags = (int(PMSCT_PRIVATE_PIXEL, 16), *tags)
    for tag in tags:
        if tag not in ds:
            continue
        item = ds.get_item(tag)
        offset = getattr(item, "value_tell", getattr(item, "file_tell", None)) or 0
        if tag != 0x7FE00010 or (not private and not ds.file_meta.TransferSyntaxUID.is_compressed):
            return int(offset)
        data = item.value
        pos = 0
        while pos + 8 <= len(data) and data[pos : pos + 4] == b"\xfe\xff\x00\xe0":
            length = int.from_bytes(data[pos + 4 : pos + 8], "little")
            pos += 8
            if length > 24:
                return int(offset + pos)
            pos += length
        return int(offset)
    return 0


def zlib_data(data: bytes, level: int) -> bytes:
    # zmat_run passes -iscompress directly to deflateInit. Unlike writeNiiGz,
    # it does not replace level 11 with 6: miniz clamps its probe index to 10.
    if not 1 <= level <= 11:
        raise ValueError("JNIfTI compression level must be 1..11")
    if not data:
        raise JNIfTICompressionError(-1)
    if CLOUDFLARE_ZLIB:
        if level > 9:
            # zmat_run returns -2 on deflateInit failure, before updating status.
            raise JNIfTICompressionError(-2)
        return zlib.compress(data, level)
    stream = deflate_raw(data, min(10, level))
    return b"\x78\x01" + stream + struct.pack(">I", zlib.adler32(data))


@dataclass(frozen=True)
class RawJSON:
    """cJSON_Raw embeds the supplied C string verbatim."""

    text: str


def _cjson(value, depth: int = 0, *, formatted: bool = True) -> str:
    if isinstance(value, dict):
        tab = "\t" * depth if formatted else ""
        indent, colon, newline = (tab + "\t", ":\t", "\n") if formatted else ("", ":", "")
        items = value.source_items() if isinstance(value, RepeatedFields) else value.items()
        pairs = [
            indent + _cjson(key) + colon + _cjson(v, depth + 1, formatted=formatted) for key, v in items
        ]
        return "{" + newline + ("," + newline).join(pairs) + (newline if pairs else "") + tab + "}"
    if isinstance(value, (np.ndarray, list, tuple)) and not (
        isinstance(value, np.ndarray) and value.ndim == 0
    ):
        separator = ", " if formatted else ","
        return "[" + separator.join(_cjson(v, depth + 1, formatted=formatted) for v in value) + "]"
    if isinstance(value, str):
        return json.dumps(value.partition("\0")[0], ensure_ascii=False)
    if isinstance(value, RawJSON):
        return value.text.partition("\0")[0]
    if value is None or isinstance(value, (bool, np.bool_)):
        return "null" if value is None else ("true" if value else "false")
    number = float(value)
    if not math.isfinite(number):
        return "null"
    first = format(number, ".15g")
    return first if abs(float(first) - number) <= 1e-16 else format(number, ".17g")


def jnii_header(h: nib.Nifti1Header, image_start: int) -> dict:
    def string(name):
        return bytes(h[name]).split(b"\0", 1)[0].decode("latin-1")

    def numeric(names):
        return {key: h[field] for key, field in names}

    rank = int(h["dim"][0])
    units = int(h["xyzt_units"])
    datatype = TYPES.get(int(h["datatype"]), UNKNOWN_TYPE)
    slice_code = int(h["slice_code"])
    unit = {"L": UNITS.get(units & 7, ""), "T": UNITS.get(units & 56, "")}
    if units in (32, 40, 48):
        unit["Special"] = UNITS[units]
    header = {
        "NIIHeaderSize": h["sizeof_hdr"],
        "Dim": h["dim"][1 : rank + 1],
        **numeric([("Param1", "intent_p1"), ("Param2", "intent_p2"), ("Param3", "intent_p3")]),
        "Intent": INTENTS.get(int(h["intent_code"]), ""),
        "DataType": datatype[0],
        "BitDepth": h["bitpix"],
        "FirstSliceID": h["slice_start"],
        "VoxelSize": h["pixdim"][1 : rank + 1],
        "Orientation": {"x": "l" if int(h["pixdim"][0]) else "r", "y": "a", "z": "s"},
        "ScaleSlope": h["scl_slope"],
        "ScaleOffset": h["scl_inter"],
        "LastSliceID": h["slice_end"],
        "SliceType": SLICES[slice_code] if 0 <= slice_code < len(SLICES) else "",
        "Unit": unit,
        **numeric(
            [
                ("MaxIntensity", "cal_max"),
                ("MinIntensity", "cal_min"),
                ("SliceTime", "slice_duration"),
                ("TimeOffset", "toffset"),
            ]
        ),
        "Description": string("descrip"),
        "AuxFile": string("aux_file"),
        "QForm": h["qform_code"],
        "SForm": h["sform_code"],
        "Quatern": {axis: h["quatern_" + axis] for axis in "bcd"},
        "QuaternOffset": {axis: h["qoffset_" + axis] for axis in "xyz"},
        "Affine": [h["srow_" + axis] for axis in "xyz"],
        "Name": string("intent_name"),
        "NIIFormat": string("magic"),
    }
    if image_start:
        header["NIIByteOffset"] = np.float32(image_start)
    pairs = list(header.items())
    for key, field in (("A75DataTypeName", "data_type"), ("A75DBName", "db_name")):
        if string(field):
            pairs.append((key, string(field)))
    for key, field in (
        ("A75Extends", "extents"),
        ("A75SessionError", "session_error"),
        ("A75DataTypeName", "regular"),
        ("A75GlobalMax", "glmax"),
        ("A75GlobalMin", "glmin"),
    ):
        value = int.from_bytes(bytes(h[field]), "little", signed=True) if field == "regular" else int(h[field])
        if value:
            pairs.append((key, value))
    return RepeatedFields(pairs)


def write_jnii(
    base: Path,
    header: nib.Nifti1Header,
    voxels: np.ndarray,
    ds: Dataset,
    compress: bool,
    level: int,
    binary: bool = False,
) -> Path:
    fields = jnii_header(header, pixel_offset(ds))
    _, array_type, channels, _ = TYPES.get(int(header["datatype"]), UNKNOWN_TYPE)
    try:
        dtype = header.get_data_dtype().newbyteorder("=")
    except KeyError:
        dtype = voxels.dtype
    if dtype.itemsize:
        voxels = voxels.astype(dtype, copy=False)
    word_bytes = int(header["bitpix"]) // 8
    expected = stored_bytes(int(header["bitpix"]), header["dim"][1:])
    if not word_bytes or voxels.nbytes != expected:
        raise ValueError("JNIfTI image byte length disagrees with bitpix and dimensions")
    dims = list(fields["Dim"])
    if channels > 1:
        dims.append(channels)
    if binary:
        from .bjnifti import write_bnii

        return write_bnii(base, header, fields, dims, voxels.tobytes(order="F"), compress, level)
    compressed = zlib_data(voxels.tobytes(order="F"), level) if compress else None
    payload_size = len(compressed) if compressed is not None else voxels.nbytes
    array = {
        "_ArrayType_": array_type,
        "_ArraySize_": dims,
        "_ArrayOrder_": "c",
        "_ArrayZipType_": "zlib" if compress else "base64",
        "_ArrayZipSize_": voxels.nbytes // word_bytes,
        "_ArrayZipData_": "",
    }
    doc = {"_DataInfo_": INFO, "NIFTIHeader": fields, "NIFTIData": array}
    # The final print_object ensure() requests the closing brace, NUL and one
    # spare byte. Its offset precedes the C runtime's text-mode LF translation.
    # Header strings carry original single-byte chars via Latin-1.
    if len(_cjson(doc)) + 4 * ((payload_size + 2) // 3) + 2 > CJSON_INT_MAX:
        raise ConversionError("error when converting to JNIfTI")
    payload = compressed if compressed is not None else voxels.tobytes(order="F")
    array["_ArrayZipData_"] = base64.b64encode(payload).decode("ascii")
    path = Path(str(base) + ".jnii")
    path.write_bytes((_cjson(doc) + "\n").replace("\n", os.linesep).encode("latin-1"))
    return path
