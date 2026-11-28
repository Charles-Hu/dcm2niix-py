"""Pixel paths of readDICOMx, nii_loadImgRLE and nii_loadImgPMSCT_RLE1.

Source: console/nii_dicom.cpp, dcm2niix v1.0.20241211, commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

import struct

from ..exceptions import ConversionError, UnsupportedInputError
from .encapsulation import single_fragment

RLE_LOSSLESS = "1.2.840.10008.1.2.5"
PMSCT_RLE1 = "1.3.46.670589.33.1.4.1"
PMSCT_PRIVATE_PIXEL = "07A1100A"


def _decode_segment(segment: memoryview, count: int) -> bytes:
    plane = bytearray()
    position = 0
    while len(plane) < count:
        if position >= len(segment):
            raise ConversionError("incomplete RLE segment")
        control = segment[position]
        position += 1
        if control == 128:
            continue
        if control < 128:
            length = control + 1
            end = position + length
            if end > len(segment):
                raise ConversionError("incomplete RLE literal run")
            run = bytes(segment[position:end])
            position = end
        else:
            length = 257 - control
            if position >= len(segment):
                raise ConversionError("incomplete RLE repeated run")
            run = bytes([segment[position]]) * length
            position += 1
        plane.extend(run[:count - len(plane)])
    return bytes(plane)


def decode_rle(pixel_data: bytes, count: int, allocated: int, samples: int = 1) -> bytes:
    """Return little-endian scalar words or interleaved three-channel bytes."""
    if (samples, allocated) not in ((1, 8), (1, 16), (3, 8)):
        raise UnsupportedInputError("only 8/16-bit scalar and 8-bit three-channel RLE is implemented")
    frame = single_fragment(pixel_data, "RLE")
    if len(frame) < 66:
        raise ConversionError("RLE fragment too small for header and data")
    table = struct.unpack_from("<16I", frame)
    width = samples * (allocated // 8)
    if table[0] != width:
        raise ConversionError(f"RLE segment count {table[0]} differs from bytes per sample {width}")
    bounds = (*table[1 : 1 + width], len(frame))
    output = bytearray(count * width)
    for index in range(width):
        start, end = bounds[index], bounds[index + 1]
        if not 64 <= start < end <= len(frame):
            raise ConversionError("invalid RLE segment offsets")
        plane = _decode_segment(frame[start:end], count)
        # RGB segments are interleaved in component order. Scalar segments
        # are most significant first and assemble into little-endian words.
        target = width - 1 - index if samples == 1 else index
        output[target::width] = plane
    return bytes(output)


def decode_pmsct(payload: bytes, count: int, allocated: int, filename: str) -> bytes:
    """Expand Philips byte runs, then little-endian absolute words or signed deltas."""
    if len(payload) < 66:
        raise ConversionError(f"{len(payload)} is not enough bytes for PMSCT_RLE1 compression '{filename}'")
    if allocated != 16:
        raise ConversionError("PMSCT_RLE1 should be 16-bits per sample (please report on Github and use pmsct_rgb1).")
    size = count * 2
    if len(payload) == size:
        return payload
    expanded = bytearray()
    pos = 0
    while pos < len(payload):
        code = payload[pos]
        pos += 1
        if code == 0xA5:
            if pos + 2 > len(payload):
                raise ConversionError("incomplete PMSCT_RLE1 byte run")
            length, code = payload[pos] + 1, payload[pos + 1]
            pos += 2
        else:
            length = 1
        if len(expanded) + length > size:
            raise ConversionError("PMSCT_RLE1 intermediate exceeds declared image size")
        expanded.extend(bytes([code]) * length)

    output = bytearray()
    value = 0
    pos = 0
    while pos < len(expanded) and len(output) < size:
        code = expanded[pos]
        pos += 1
        if code == 0x5A:
            if pos + 2 > len(expanded):
                raise ConversionError("incomplete PMSCT_RLE1 absolute word")
            value = expanded[pos] | (expanded[pos + 1] << 8)
            pos += 2
        else:
            delta = code if code < 128 else code - 256
            value = (value + delta) & 0xFFFF
        output.extend(struct.pack("<H", value))
    if len(output) != size:
        raise ConversionError("PMSCT_RLE1 stream does not define every output sample")
    return bytes(output)
