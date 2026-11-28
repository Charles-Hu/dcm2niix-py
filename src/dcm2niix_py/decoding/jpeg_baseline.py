"""NanoJPEG baseline frame dispatch and grayscale decode used by nii_loadImgJPEG50.

Port of njDecodeDHT, njDecodeDQT, njDecodeScan, njDecodeBlock, njRowIDCT,
njColIDCT and njConvert in console/ujpeg.cpp at upstream commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. NanoJPEG 1.3.5, Copyright (c)
2009-2016 Martin J. Fiedler, MIT. Item selection and physical input length
follow readDICOMx/nii_loadImgJPEG50 in console/nii_dicom.cpp at the same
commit (Chris Rorden, BSD-3-Clause). See NOTICE and third_party_licenses.
"""

import struct
from pathlib import Path

from pydicom.dataset import Dataset

from ..exceptions import ConversionError, UnsupportedInputError
from .jpeg_bits import BitReader, HuffmanTable, canonical_table

JPEG_BASELINE = "1.2.840.10008.1.2.4.50"


def _ends_with_complete_scan(data: bytes, start: int) -> bool:
    """Recognize the physical end of one scan, ignoring marker bytes inside headers."""
    if not data.startswith(b"\xff\xd8", start):
        return False
    pos = start + 2
    while pos + 4 <= len(data) and data[pos] == 0xFF:
        marker = data[pos + 1]
        size = int.from_bytes(data[pos + 2 : pos + 4], "big")
        pos += 2 + size
        if size < 2 or pos > len(data):
            return False
        if marker == 0xDA:
            # Inside entropy data literal 0xff is stuffed. An unescaped EOI
            # ends this scan; a DICOM item can add one byte of zero padding.
            end = data.find(b"\xff\xd9", pos)
            return end != -1 and data[end + 2 :] in (b"", b"\x00")
    return False


def baseline_frame(pixel_data: bytes) -> bytes:
    """readDICOMx locates a single JPEG fragment by physical item length."""
    if pixel_data.startswith(b"\xff\xd8\xff"):
        return pixel_data
    start = None
    pos = 0
    while pos < len(pixel_data):
        if pos + 8 > len(pixel_data) or pixel_data[pos:pos + 4] != b"\xfe\xff\x00\xe0":
            raise ConversionError("invalid JPEG encapsulated item")
        length = struct.unpack_from("<I", pixel_data, pos + 4)[0]
        pos += 8
        if pos + length > len(pixel_data):
            # readDICOMx records the item's start; nii_loadImgJPEG50 uses
            # physical EOF rather than the declared item size for its read.
            if start is None and 24 < length <= 0x7FFFFFFF and _ends_with_complete_scan(pixel_data, pos):
                return pixel_data[pos:]
            raise ConversionError("truncated JPEG frame fragment")
        if length > 24:
            if start is not None:
                raise UnsupportedInputError("only one JPEG fragment per image is implemented")
            start = pos
        pos += length
    if start is None:
        raise ConversionError("Unable to decode JPEG image.")
    # nii_loadImgJPEG50 passes the physical suffix, including later short items.
    return pixel_data[start:]


def baseline_file_tail(ds: Dataset) -> bytes:
    """nii_loadImgJPEG50 passes all bytes from imageStart to physical EOF."""
    element = ds["PixelData"]
    if element.file_tell is None or not getattr(ds, "filename", None):
        return b""
    with Path(ds.filename).open("rb") as stream:
        stream.seek(element.file_tell + len(element.value))
        return stream.read()

_ZIGZAG = (
    0,
    1,
    8,
    16,
    9,
    2,
    3,
    10,
    17,
    24,
    32,
    25,
    18,
    11,
    4,
    5,
    12,
    19,
    26,
    33,
    40,
    48,
    41,
    34,
    27,
    20,
    13,
    6,
    7,
    14,
    21,
    28,
    35,
    42,
    49,
    56,
    57,
    50,
    43,
    36,
    29,
    22,
    15,
    23,
    30,
    37,
    44,
    51,
    58,
    59,
    52,
    45,
    38,
    31,
    39,
    46,
    53,
    60,
    61,
    54,
    47,
    55,
    62,
    63,
)


def _shift(value: int, places: int) -> int:
    """Right shift after 32-bit signed assignment on the reference platform."""
    return (((value + 0x80000000) & 0xFFFFFFFF) - 0x80000000) >> places


def _idct_line(values: list[int], *, column: bool) -> list[int]:
    # njRowIDCT and njColIDCT share the butterfly. Their roundings differ.
    if not any(values[1:]):
        if column:
            return [max(0, min(255, ((values[0] + 32) >> 6) + 128))] * 8
        return [_shift(values[0] << 3, 0)] * 8
    if column:
        initial_shift, initial_bias, bias, intermediate_shift, final_shift = 8, 8192, 4, 3, 14
    else:
        initial_shift, initial_bias, bias, intermediate_shift, final_shift = 11, 128, 0, 0, 8
    x0 = (values[0] << initial_shift) + initial_bias
    x1 = values[4] << initial_shift
    x2, x3 = values[6], values[2]
    x4, x5, x6, x7 = values[1], values[7], values[5], values[3]
    w1, w2, w3, w5, w6, w7 = 2841, 2676, 2408, 1609, 1108, 565
    x8 = w7 * (x4 + x5) + bias
    x4 = _shift(x8 + (w1 - w7) * x4, intermediate_shift)
    x5 = _shift(x8 - (w1 + w7) * x5, intermediate_shift)
    x8 = w3 * (x6 + x7) + bias
    x6 = _shift(x8 - (w3 - w5) * x6, intermediate_shift)
    x7 = _shift(x8 - (w3 + w5) * x7, intermediate_shift)
    x8, x0 = x0 + x1, x0 - x1
    x1 = w6 * (x3 + x2) + bias
    x2 = _shift(x1 - (w2 + w6) * x2, intermediate_shift)
    x3 = _shift(x1 + (w2 - w6) * x3, intermediate_shift)
    x1, x4 = x4 + x6, x4 - x6
    x6, x5 = x5 + x7, x5 - x7
    x7, x8 = x8 + x3, x8 - x3
    x3, x0 = x0 + x2, x0 - x2
    x2, x4 = _shift(181 * (x4 + x5) + 128, 8), _shift(181 * (x4 - x5) + 128, 8)
    line = [x7 + x1, x3 + x2, x0 + x4, x8 + x6, x8 - x6, x0 - x4, x3 - x2, x7 - x1]
    line = [_shift(value, final_shift) for value in line]
    if column:
        line = [max(0, min(255, value + 128)) for value in line]
    return line


def _block(
    bits: BitReader, dc_table: HuffmanTable, ac_table: HuffmanTable, quant: bytes, previous_dc: int
) -> tuple[list[int], int]:
    dc = previous_dc + bits.amplitude(bits.symbol(dc_table) & 15)
    block = [0] * 64
    block[0] = dc * quant[0]
    coefficient = 0
    while coefficient < 63:
        code = bits.symbol(ac_table)
        if code == 0:
            break
        if not code & 15 and code != 0xF0:
            raise ConversionError("invalid JPEG AC run")
        coefficient += (code >> 4) + 1
        if coefficient >= 64:
            raise ConversionError("JPEG AC coefficient exceeds 8x8 block")
        block[_ZIGZAG[coefficient]] = bits.amplitude(code & 15) * quant[coefficient]
    for start in range(0, 64, 8):
        block[start : start + 8] = _idct_line(block[start : start + 8], column=False)
    for x in range(8):
        block[x::8] = _idct_line(block[x::8], column=True)
    return block, dc


class NanoBits(BitReader):
    """njShowBits/njGetVLC read ahead through stuffed bytes and restart markers."""

    unknown_huffman_code = "Unable to decode JPEG image."

    def __init__(self, data: bytes, position: int):
        super().__init__(data)
        self.position = position
        self.buffer = self.available = 0

    def _fill(self, length: int) -> None:
        while self.available < length:
            value = 255
            if self.position < len(self.data):
                value = self.data[self.position]
                self.position += 1
                if value == 255:
                    if self.position == len(self.data):
                        raise ConversionError("Unable to decode JPEG image.")
                    marker = self.data[self.position]
                    self.position += 1
                    if marker == 0xD9:
                        self.position = len(self.data)
                    elif 0xD0 <= marker <= 0xD7:
                        self.buffer = (self.buffer << 8) | value
                        self.available += 8
                        value = marker
                    elif marker not in (0, 255):
                        raise ConversionError("Unable to decode JPEG image.")
            self.buffer = ((self.buffer << 8) | value) & 0xFFFFFFFF
            self.available += 8

    def read(self, length: int) -> int:
        self._fill(length)
        self.available -= length
        return (self.buffer >> self.available) & ((1 << length) - 1)

    def symbol(self, table: HuffmanTable) -> int:
        self._fill(16)
        return super().symbol(table)

    def restart(self, number: int) -> None:
        self.available &= ~7
        if self.read(16) != 0xFFD0 + (number % 8):
            raise ConversionError("Unable to decode JPEG image.")


def _read_huffman_tables(segment: bytes, tables: dict[int, HuffmanTable]) -> None:
    position = 0
    while position < len(segment):
        if position + 17 > len(segment):
            raise ConversionError("incomplete baseline JPEG Huffman table")
        key = segment[position]
        if key not in (0, 1, 16, 17):
            raise UnsupportedInputError("unverified baseline Huffman table selector")
        counts = segment[position + 1 : position + 17]
        start = position + 17
        position = start + sum(counts)
        tables[key] = canonical_table(counts, segment[start:position])


def segment_end(frame: bytes, pos: int, size: int) -> int:
    # njDecodeLength/njSkipMarker eventually signal a syntax error for
    # incomplete metadata. nii_loadImgJPEG50 reports this message to the CLI.
    end = pos + 2 + size
    if size < 2 or end > len(frame):
        raise ConversionError("Unable to decode JPEG image.")
    return end


def decode_jpeg_baseline(
    pixel_data: bytes, rows: int, columns: int, *, tail: bytes = b"", samples: int = 1
) -> bytes:
    frame = baseline_frame(pixel_data) + tail
    dicom_bytes = rows * columns * samples
    if frame[:3] != b"\xff\xd8\xff":
        raise ConversionError("JPEG start-of-image marker missing")
    tables: dict[int, HuffmanTable] = {}
    quantizers: dict[int, bytes] = {}
    component = quant_id = -1
    restart = 0
    position = 2
    while position + 4 <= len(frame):
        if frame[position] != 255:
            raise ConversionError("baseline JPEG segment marker missing")
        marker = frame[position + 1]
        size = int.from_bytes(frame[position + 2 : position + 4], "big")
        end = segment_end(frame, position, size)
        segment = frame[position + 4 : end]
        position = end
        if marker == 0xC0:
            if len(segment) >= 6 and segment[5] == 3:
                from .jpeg_color import decode_color_frame

                # The wrapper copies the DICOM byte count from NanoJPEG's RGB
                # buffer even when the DICOM describes one sample per pixel.
                return decode_color_frame(frame, dicom_bytes)
            if len(segment) < 9 or segment[0] != 8 or segment[5:6] != b"\x01":
                raise UnsupportedInputError("only scalar 8-bit baseline JPEG is supported")
            height, width = struct.unpack_from(">HH", segment, 1)
            if height * width < dicom_bytes or not height or not width:
                raise ConversionError("JPEG frame dimensions differ from DICOM")
            rows, columns = height, width
            component, sampling, quant_id = segment[6:9]
            if sampling >> 4 not in (1, 2, 4, 8) or sampling & 15 not in (1, 2, 4, 8):
                raise UnsupportedInputError("unverified baseline JPEG sampling factors")
        elif marker == 0xC4:
            _read_huffman_tables(segment, tables)
        elif marker == 0xDB:
            if len(segment) % 65:
                raise UnsupportedInputError(
                    "only eight-bit baseline quantization tables are supported"
                )
            for offset in range(0, len(segment), 65):
                key = segment[offset]
                if key > 3:
                    raise UnsupportedInputError("invalid baseline quantization table selector")
                quantizers[key] = segment[offset + 1 : offset + 65]
        elif marker == 0xDD:
            if len(segment) < 2:
                raise ConversionError("invalid JPEG restart interval")
            restart = int.from_bytes(segment[:2], "big")
        elif marker == 0xDA:
            if (
                len(segment) < 6
                or tuple(segment[:2]) != (1, component)
                or segment[3:6] != bytes((0, 63, 0))
                or segment[2] & 0xEE
            ):
                raise UnsupportedInputError("only a single baseline grayscale scan is supported")
            dc_table = tables.get(segment[2] >> 4)
            ac_table = tables.get(16 | (segment[2] & 1))
            quant = quantizers.get(quant_id)
            if dc_table is None or ac_table is None or quant is None:
                raise ConversionError("required baseline JPEG coding tables are missing")
            break
        elif not (0xE0 <= marker <= 0xEF or marker == 0xFE):
            raise UnsupportedInputError(f"unverified baseline JPEG marker 0x{marker:02x}")
    else:
        raise ConversionError("baseline JPEG start-of-scan marker missing")
    bits, dc = NanoBits(frame, position), 0
    blocks_x, blocks_y = (columns + 7) // 8, (rows + 7) // 8
    count = blocks_x * blocks_y
    output = bytearray(rows * columns)
    for index in range(count):
        if restart and index and index % restart == 0:
            bits.restart(index // restart - 1)
            dc = 0
        block, dc = _block(bits, dc_table, ac_table, quant, dc)
        y, x = divmod(index, blocks_x)
        x, y = x * 8, y * 8
        width = min(8, columns - x)
        for line in range(min(8, rows - y)):
            first = (y + line) * columns + x
            output[first : first + width] = bytes(block[line * 8 : line * 8 + width])
    # The volume writer consumes the DICOM-sized prefix of NanoJPEG's buffer.
    return bytes(memoryview(output)[:dicom_bytes])
