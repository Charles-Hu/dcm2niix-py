"""Scalar JPEG Lossless SOF3 port of decode_JPEG_SOF_0XC3 / decodePixelDifference.

Source: console/jpg_0XC3.cpp and console/nii_dicom.cpp (nii_loadImgJPEGC3),
dcm2niix v1.0.20241211, commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

import sys
from array import array

from ..exceptions import ConversionError, UnsupportedInputError
from .encapsulation import single_fragment
from .jpeg_bits import BitReader, HuffmanTable, canonical_table, entropy_segments

JPEG_LOSSLESS = {"1.2.840.10008.1.2.4.57", "1.2.840.10008.1.2.4.70"}


class HeaderCursor:
    """SOF3 readByte/readWord advance once per byte, even at end-of-buffer."""

    def __init__(self, data: bytes, position: int = 0):
        self.data = data
        self.position = position

    def read_byte(self) -> int:
        position = self.position
        self.position += 1
        return self.data[position] if position < len(self.data) else 0

    def read_word(self) -> int:
        return (self.read_byte() << 8) + self.read_byte()


def _read_tables(data: bytes, tables: list[HuffmanTable]) -> None:
    # decode_JPEG_SOF_0XC3 numbers tables by encounter order, across DHTs.
    pos = 0
    while pos + 17 < len(data):
        counts = data[pos + 1 : pos + 17]
        end = pos + 17 + sum(counts)
        categories = data[pos + 17 : end]
        if len(tables) >= 4 or not 1 <= len(categories) <= 17 or max(categories) > 16:
            raise ConversionError("invalid JPEG difference categories or table count")
        tables.append(canonical_table(counts, categories))
        pos = end


def _difference(bits: BitReader, table: HuffmanTable) -> int:
    category = bits.symbol(table)
    if category == 16:
        return 32768
    return bits.amplitude(category)


def _prediction(pixels, y: int, x: int, width: int, predictor: int, initial: int) -> int:
    if y == 0:
        return pixels[-1] if x else initial
    if x == 0:
        return pixels[-width]
    left, above, diagonal = pixels[-1], pixels[-width], pixels[-width - 1]
    if predictor <= 3:
        return (left, above, diagonal)[predictor - 1]
    if predictor == 4:
        return left + above - diagonal
    if predictor == 5:
        return left + ((above - diagonal) >> 1)
    if predictor == 6:
        return above + ((left - diagonal) >> 1)
    return (left + above) >> 1


def decode_jpeg_lossless(
    pixel_data: bytes, rows: int, columns: int, allocated: int, *, samples: int = 1
) -> bytes:
    frame = bytes(single_fragment(pixel_data, "JPEG"))
    if frame[:3] != b"\xff\xd8\xff":
        raise ConversionError("JPEG start-of-image marker missing")
    tables: list[HuffmanTable] = []
    precision = 0
    cursor = HeaderCursor(frame, 2)
    while cursor.position < len(frame):
        if cursor.read_byte() != 255:
            raise ConversionError("JPEG segment marker missing")
        marker = cursor.read_byte()
        size = cursor.read_word()
        end = cursor.position + size - 2
        if size < 2 or end > len(frame):
            raise ConversionError("invalid JPEG segment length")
        segment = frame[cursor.position : end]
        cursor.position = end
        if marker == 0xC3:
            fields = HeaderCursor(segment)
            precision = fields.read_byte()
            height = fields.read_word()
            width = fields.read_word()
            if fields.read_byte() != samples or samples not in (1, 3):
                raise UnsupportedInputError("SOF3 component count is unsupported")
            if (height, width) != (rows, columns):
                raise ConversionError("JPEG frame dimensions differ from DICOM")
            out_bits = 8 if precision <= 8 else 16
            if (
                not 1 <= precision <= 16
                or allocated != out_bits
                or (samples == 3 and allocated != 8)
            ):
                raise UnsupportedInputError("SOF3 precision and DICOM allocation are incompatible")
        elif marker == 0xC4:
            _read_tables(segment, tables)
        elif marker == 0xDA:
            if len(segment) != 4 + 2 * samples or segment[0] != samples:
                raise UnsupportedInputError("SOF3 requires one scan containing all components")
            predictor, _, transform = segment[-3:]
            if not 1 <= predictor <= 7 or transform >= precision:
                raise UnsupportedInputError("unsupported SOF3 prediction or scan parameters")
            break
        elif marker == 0xDD:
            raise UnsupportedInputError(
                "SOF3 restart intervals are unsupported by the pinned decoder"
            )
        elif not (0xE0 <= marker <= 0xEF or marker == 0xFE):
            raise UnsupportedInputError(f"unverified SOF3 marker 0x{marker:02x}")
    else:
        raise ConversionError("JPEG start-of-scan marker missing")
    if not precision or not tables:
        raise ConversionError("SOF3 frame or Huffman table missing")
    bits = BitReader(entropy_segments(frame, cursor.position, allow_restart=False)[0])
    planes = [array("B" if allocated == 8 else "H") for _ in range(samples)]
    # Scalar uses the first table. Three-component images repeat the last
    # available table for any components without their own table.
    tables.extend([tables[-1]] * max(0, samples - len(tables)))
    initial = 1 << (precision - 1 - (transform & 16))
    word_mask = (1 << allocated) - 1
    for y in range(rows):
        for x in range(columns):
            for pixels, table in zip(planes, tables):
                predicted = _prediction(pixels, y, x, columns, predictor, initial)
                pixels.append((predicted + _difference(bits, table)) & word_mask)
    if sys.byteorder != "little" and allocated == 16:
        planes[0].byteswap()
    return b"".join(pixels.tobytes() for pixels in planes)
