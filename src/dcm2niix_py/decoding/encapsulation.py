"""Encapsulated items in readDICOMx and decode_JPEG_SOF_0XC3_stack.

Source: console/nii_dicom.cpp, upstream commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

import struct

from ..exceptions import ConversionError, UnsupportedInputError

_ITEM = b"\xfe\xff\x00\xe0"


def sof3_stack_frames(pixel_data: bytes, count: int) -> list[bytes]:
    """Extract one JPEG-bearing item per frame in its original disk order."""
    if count < 2:
        raise UnsupportedInputError("Enhanced CT JPEG stack requires at least two frames")
    if len(pixel_data) < 8 or pixel_data[:4] != _ITEM:
        raise ConversionError("missing Enhanced CT JPEG Basic Offset Table")
    table_size = struct.unpack_from("<I", pixel_data, 4)[0]
    # readDICOMx counts all items longer than 24 bytes, including the BOT.
    if table_size not in (0, 4 * count) or table_size > 24:
        raise UnsupportedInputError("unverified Enhanced CT JPEG Basic Offset Table length")
    pos = 8 + table_size
    result = []
    empty_table = _ITEM + bytes(4)
    while pos + 8 <= len(pixel_data) and pixel_data[pos : pos + 4] == _ITEM:
        size = struct.unpack_from("<I", pixel_data, pos + 4)[0]
        end = pos + 8 + size
        if end > len(pixel_data):
            raise ConversionError("truncated Enhanced CT JPEG frame item")
        if size <= 24 or pixel_data[pos + 8 : pos + 11] != b"\xff\xd8\xff":
            raise UnsupportedInputError("Enhanced CT requires one complete SOF3 frame per item")
        result.append(empty_table + pixel_data[pos:end])
        pos = end
    if pos != len(pixel_data) or len(result) != count:
        raise UnsupportedInputError("Enhanced CT JPEG fragment count differs from frame count")
    if size == 65536:
        raise UnsupportedInputError("unverified 65536-byte terminal Enhanced CT JPEG fragment")
    return result


def single_fragment(pixel_data: bytes, codec: str) -> memoryview:
    """Return the one frame's fragment from the pydicom Pixel Data value."""
    # pydicom supplies the value without the sequence delimiter.
    if len(pixel_data) < 16 or pixel_data[:4] != _ITEM:
        raise ConversionError(f"invalid {codec} Basic Offset Table item")
    table_size = struct.unpack_from("<I", pixel_data, 4)[0]
    if table_size not in (0, 4) or (table_size and pixel_data[8:12] != bytes(4)):
        raise UnsupportedInputError(
            f"only a single-frame {codec} Basic Offset Table is implemented"
        )
    item = 8 + table_size
    if item + 8 > len(pixel_data) or pixel_data[item : item + 4] != _ITEM:
        raise ConversionError(f"missing {codec} frame fragment")
    length = struct.unpack_from("<I", pixel_data, item + 4)[0]
    start = item + 8
    if start + length > len(pixel_data):
        raise ConversionError(f"truncated {codec} frame fragment")
    if start + length != len(pixel_data):
        raise UnsupportedInputError(f"only one {codec} fragment per image is implemented")
    return memoryview(pixel_data)[start:]
