"""JPEG entropy bit and canonical Huffman operations used by scalar decoders.

Adapted from console/jpg_0XC3.cpp (readBit, readBits, decodePixelDifference,
decode_JPEG_SOF_0XC3) at 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

from ..exceptions import ConversionError, UnsupportedInputError

HuffmanTable = dict[tuple[int, int], int]


def canonical_table(counts: bytes, symbols: bytes) -> HuffmanTable:
    if len(counts) != 16 or len(symbols) != sum(counts):
        raise ConversionError("incomplete JPEG Huffman table")
    table = {}
    code = index = 0
    for length, count in enumerate(counts, start=1):
        code <<= 1
        if code + count > 1 << length:
            raise ConversionError("oversubscribed JPEG Huffman table")
        for _ in range(count):
            table[length, code] = symbols[index]
            code += 1
            index += 1
    return table


class BitReader:
    unknown_huffman_code = "unknown JPEG Huffman code"

    def __init__(self, data: bytes):
        self.data = data
        self.position = 0

    def read(self, length: int) -> int:
        if self.position + length > len(self.data) * 8:
            raise ConversionError("truncated JPEG entropy data")
        value = 0
        for _ in range(length):
            offset = self.position
            value = (value << 1) | ((self.data[offset // 8] >> (7 - offset % 8)) & 1)
            self.position += 1
        return value

    def symbol(self, table: HuffmanTable) -> int:
        code = 0
        for length in range(1, 17):
            code = (code << 1) | self.read(1)
            symbol = table.get((length, code))
            if symbol is not None:
                return symbol
        raise ConversionError(self.unknown_huffman_code)

    def amplitude(self, length: int) -> int:
        if length == 0:
            return 0
        value = self.read(length)
        if value < 1 << (length - 1):
            value -= (1 << length) - 1
        return value


def entropy_segments(frame: bytes, position: int, *, allow_restart: bool) -> list[bytes]:
    """Unstuff bytes, splitting on permitted restart markers up to EOI."""
    parts: list[bytes] = []
    output = bytearray()
    while position < len(frame):
        value = frame[position]
        position += 1
        if value == 255:
            if position >= len(frame):
                break
            marker = frame[position]
            position += 1
            if marker == 0xD9:
                return [*parts, bytes(output)]
            if 0xD0 <= marker <= 0xD7 and allow_restart:
                if marker != 0xD0 + (len(parts) % 8):
                    raise ConversionError("unexpected JPEG restart marker number")
                parts.append(bytes(output))
                output.clear()
                continue
            if marker:
                raise UnsupportedInputError("unsupported JPEG scan or restart marker")
        output.append(value)
    raise ConversionError("JPEG end-of-image marker missing")
