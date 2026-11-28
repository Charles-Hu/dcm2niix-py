"""nii_savebnii and write_ubjsonint, console/nii_dicom_batch.cpp at 98ecd0bec9a1dfab.

Copyright 2014–2021 Chris Rorden and contributors, BSD-3-Clause. BJData
marker widths and array dimension handling follow the pinned binary writer.
"""

import struct
from pathlib import Path

import nibabel as nib
import numpy as np

from ..exceptions import JNIfTICompressionError
from .jnifti import INFO, TYPES, UNKNOWN_TYPE, zlib_data


def _length(size: int, small: bool = False) -> bytes:
    if small and size < 256:
        return b"U" + bytes([size])
    # BJData's 'l' and 'L' markers denote signed int32 and int64.
    return b"l" + struct.pack("<i", size) if size <= 0x7FFFFFFF else b"L" + struct.pack("<q", size)


def _string(text: str) -> bytes:
    raw = text.encode("latin-1")
    return _length(len(raw), small=True) + raw


def _metadata_object(fields: dict) -> bytes:
    result = bytearray(b"{")
    for key, value in fields.items():
        result.extend(_string(key))
        if isinstance(value, dict):
            result.extend(_metadata_object(value))
        elif isinstance(value, str):
            result.extend(b"S" + _string(value))
        else:
            result.extend(b"d" + struct.pack("<f", value))
    return bytes(result + b"}")


def _header(fields: dict, h: nib.Nifti1Header, ndim: int) -> bytes:
    result = bytearray(b"{")
    markers = {
        "NIIHeaderSize": (b"l", "<i"),
        "BitDepth": (b"U", "B"),
        "FirstSliceID": (b"I", "<h"),
        "LastSliceID": (b"I", "<h"),
        "QForm": (b"I", "<h"),
        "SForm": (b"I", "<h"),
    }
    for key, value in fields.items():
        if key.startswith("A75") or key == "NIIByteOffset":
            continue
        result.extend(_string(key))
        if key in markers:
            marker, fmt = markers[key]
            number = int(value) & 255 if key == "BitDepth" else int(value)
            result.extend(marker + struct.pack(fmt, number))
        elif key in ("Dim", "VoxelSize"):
            dims = key == "Dim"
            arr = h["dim" if dims else "pixdim"][1 : ndim + 1]
            result.extend(
                (b"[$I#U" if dims else b"[$d#U")
                + bytes([ndim])
                + arr.astype("<i2" if dims else "<f4").tobytes()
            )
        elif key == "Affine":
            result.extend(b"[$d#[$U#U\x02\x03\x04" + np.asarray(value, dtype="<f4").tobytes())
        elif isinstance(value, dict):
            result.extend(_metadata_object(value))
        elif isinstance(value, str):
            result.extend(b"S" + _string(value))
        else:
            result.extend(b"d" + struct.pack("<f", value))
    result.extend(
        _string("NIIByteOffset") + b"l" + struct.pack("<i", int(fields.get("NIIByteOffset", 0)))
    )
    return bytes(result + b"}")


def write_bnii(
    base: Path,
    h: nib.Nifti1Header,
    fields: dict,
    dims: list,
    data: bytes,
    compress: bool,
    level: int,
) -> Path:
    _, array_type, _, marker = TYPES.get(int(h["datatype"]), UNKNOWN_TYPE)
    elements = len(data) // (int(h["bitpix"]) >> 3)
    info = dict(
        INFO,
        SerialFormat="https://github.com/NeuroJSON/bjdata/blob/master/Binary_JData_Specification.md",
    )
    out = bytearray(b"{" + _string("_DataInfo_") + _metadata_object(info))
    out.extend(_string("NIFTIHeader") + _header(fields, h, len(dims)))
    out.extend(_string("NIFTIData") + b"{" + _string("_ArrayType_") + b"S" + _string(array_type))
    out.extend(
        _string("_ArraySize_")
        + b"[$l#U"
        + bytes([len(dims)])
        + np.asarray(dims, dtype="<i4").tobytes()
    )
    path = Path(str(base) + ".bnii")
    if compress:
        out.extend(_string("_ArrayOrder_") + b"S" + _string("c"))
        out.extend(_string("_ArrayZipType_") + b"S" + _string("zlib"))
        out.extend(_string("_ArrayZipSize_") + _length(elements))
        out.extend(_string("_ArrayZipData_") + b"[$U#")
        try:
            compressed = zlib_data(data, level)
        except JNIfTICompressionError as exc:
            # nii_savebnii emits the key and type marker before calling zmat_run.
            path.write_bytes(out)
            exc.partial_path = path
            raise
        out.extend(_length(len(compressed)) + compressed)
    else:
        out.extend(
            _string("_ArrayData_") + b"[$" + marker.encode() + b"#" + _length(elements) + data
        )
    path.write_bytes(out + b"}}")
    return path
