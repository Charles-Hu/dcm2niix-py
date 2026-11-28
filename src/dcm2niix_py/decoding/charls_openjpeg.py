"""Scalar frame paths in nii_loadImgJPEGLS, nii_loadImgCoreOpenJPEG and imagetoimg.

Source: console/nii_dicom.cpp, upstream v1.0.20241211, commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. Copyright (c) 2014-2021
Chris Rorden, BSD-3-Clause. The optional imagecodecs wheel supplies CharLS
and OpenJPEG. See docs/licensing.md for their independent notices.
"""

import struct

import numpy as np

from ..exceptions import ConversionError, UnsupportedInputError
from .encapsulation import single_fragment
from .jpeg_ls import decode_jpeg_ls

JPEG_LS = {"1.2.840.10008.1.2.4.80", "1.2.840.10008.1.2.4.81"}
JPEG_2000 = {
    "1.2.840.10008.1.2.4.90", "1.2.840.10008.1.2.4.91",
    "1.2.840.10008.1.2.4.201", "1.2.840.10008.1.2.4.203",
}


def _j2k_plane(fragment: memoryview, filename: str | None) -> tuple[int, int, int, bool]:
    if fragment[:12] == b"\x00\x00\x00\x0cjP  \r\n\x87\n":
        # The source passes the entire file through EOF to opj_end_decompress.
        # It rejects the tested JP2 boxes followed by a DICOM delimiter.
        raise UnsupportedInputError(f"OpenJPEG j2k_to_image failed to decode {filename or 'boxed JP2 input'}")
    if len(fragment) < 45 or fragment[:4] != b"\xff\x4f\xff\x51":
        raise ConversionError("JPEG 2000 codestream SIZ marker missing or truncated")
    if int.from_bytes(fragment[40:42], "big") != 1 or fragment[43:45] != b"\x01\x01":
        raise UnsupportedInputError("JPEG 2000 requires one full-resolution component")
    width, height, x_offset, y_offset = struct.unpack_from(">4I", fragment, 8)
    precision = (fragment[42] & 127) + 1
    signed = bool(fragment[42] & 128)
    if signed and precision <= 8:
        raise UnsupportedInputError("OpenJPEG imagetoimg does not support signed 8-bit codestreams")
    return height - y_offset, width - x_offset, precision, signed


def decode_scalar_frame(
    syntax: str, pixel_data: bytes, rows: int, columns: int, allocated: int, *,
    filename: str | None = None,
) -> bytes:
    """Return scalar samples before DICOM-driven sign and integer range passes."""
    if syntax in JPEG_LS:
        return decode_jpeg_ls(pixel_data, rows, columns, allocated, 1)
    name = "JPEG 2000"
    if syntax not in JPEG_2000:
        raise UnsupportedInputError(f"unrecognized compressed transfer syntax {syntax}")
    if allocated not in (8, 16) or rows < 1 or columns < 1:
        raise UnsupportedInputError(f"{name} requires a positive 8/16-bit scalar plane")
    fragment = single_fragment(pixel_data, name)
    height, width, precision, signed = _j2k_plane(fragment, filename)
    if (height, width) != (rows, columns) or ((precision + 7) // 8) * 8 != allocated:
        raise UnsupportedInputError(f"{name} codestream dimensions or precision differ from DICOM")
    try:
        import imagecodecs
    except ImportError as exc:
        raise UnsupportedInputError(f"{name} requires the dcm2niix-py[codecs] extra") from exc
    # OpenJPEG imagetoimg chooses the width and signedness from the codestream. A
    # shaped native-endian buffer preserves the codestream dtype and bounds
    # the decoded frame independently of its algorithm.
    dtype = np.dtype(("i" if signed else "u") + str(allocated // 8))
    buffer = np.empty((rows, columns), dtype=dtype)
    codestream = bytes(fragment)
    try:
        plane = imagecodecs.jpeg2k_decode(codestream, out=buffer)
    except ImportError as exc:
        raise UnsupportedInputError(f"{name} backend is unavailable in imagecodecs") from exc
    except (RuntimeError, ValueError) as exc:
        raise ConversionError(f"OpenJPEG j2k_to_image failed to decode {filename or 'frame'}") from exc
    if plane.shape != (rows, columns) or plane.dtype != dtype:
        raise UnsupportedInputError(f"{name} codestream dimensions or precision differ from DICOM")
    # imagecodecs returns native-endian integer samples. Feed the little-
    # endian DICOM transfer syntax path the corresponding bytes on every host.
    little_endian = plane.dtype.newbyteorder("<")
    return plane.astype(little_endian, copy=False).tobytes()
