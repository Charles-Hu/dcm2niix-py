"""NanoJPEG three-component baseline MCU, chroma-filter and RGB conversion port.

Source njDecodeSOF/njDecodeScan/njUpsampleH/njUpsampleV/njConvert in
console/ujpeg.cpp, dcm2niix 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
NanoJPEG 1.3.5, Copyright (c) 2009-2016 Martin J. Fiedler, MIT;
see third_party_licenses/nanojpeg-MIT.txt. Reuses the scalar IDCT port.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from ..exceptions import ConversionError, UnsupportedInputError
from .jpeg_baseline import NanoBits, _block, _read_huffman_tables, decode_jpeg_baseline, segment_end
from .jpeg_bits import HuffmanTable


@dataclass
class Component:
    identifier: int
    sx: int
    sy: int
    quantizer: int
    width: int = 0
    height: int = 0
    stride: int = 0
    pixels: bytearray | None = None
    dc_table: int = 0
    ac_table: int = 16


def clip(value: int) -> int:
    return max(0, min(255, value))


def _filter(value: int) -> int:
    return clip((value + 64) >> 7)


def upsample_horizontal(component: Component) -> None:
    """Keep the source right edge's stride-relative addressing, including padding."""
    assert component.pixels is not None
    width, height, stride = component.width, component.height, component.stride
    source, output = component.pixels, bytearray(width * height * 2)
    for y in range(height):
        i, o = y * stride, y * width * 2
        output[o] = _filter(139 * source[i] - 11 * source[i + 1])
        output[o + 1] = _filter(104 * source[i] + 27 * source[i + 1] - 3 * source[i + 2])
        output[o + 2] = _filter(28 * source[i] + 109 * source[i + 1] - 9 * source[i + 2])
        for x in range(width - 3):
            a, b, c, d = source[i + x : i + x + 4]
            output[o + x * 2 + 3] = _filter(-9 * a + 111 * b + 29 * c - 3 * d)
            output[o + x * 2 + 4] = _filter(-3 * a + 29 * b + 111 * c - 9 * d)
        end, out_end = i + stride, o + width * 2
        output[out_end - 3] = _filter(
            28 * source[end - 1] + 109 * source[end - 2] - 9 * source[end - 3]
        )
        output[out_end - 2] = _filter(
            104 * source[end - 1] + 27 * source[end - 2] - 3 * source[end - 3]
        )
        output[out_end - 1] = _filter(139 * source[end - 1] - 11 * source[end - 2])
    component.width *= 2
    component.stride, component.pixels = component.width, output


def upsample_vertical(component: Component) -> None:
    assert component.pixels is not None
    width, height, stride = component.width, component.height, component.stride
    source, output = component.pixels, bytearray(width * height * 2)
    for x in range(width):
        line = [source[y * stride + x] for y in range(height)]
        output[x] = _filter(139 * line[0] - 11 * line[1])
        output[width + x] = _filter(104 * line[0] + 27 * line[1] - 3 * line[2])
        output[2 * width + x] = _filter(28 * line[0] + 109 * line[1] - 9 * line[2])
        for y in range(height - 3):
            a, b, c, d = line[y : y + 4]
            output[(y * 2 + 3) * width + x] = _filter(-9 * a + 111 * b + 29 * c - 3 * d)
            output[(y * 2 + 4) * width + x] = _filter(-3 * a + 29 * b + 111 * c - 9 * d)
        output[(height * 2 - 3) * width + x] = _filter(
            28 * line[-1] + 109 * line[-2] - 9 * line[-3]
        )
        output[(height * 2 - 2) * width + x] = _filter(
            104 * line[-1] + 27 * line[-2] - 3 * line[-3]
        )
        output[(height * 2 - 1) * width + x] = _filter(139 * line[-1] - 11 * line[-2])
    component.height *= 2
    component.stride, component.pixels = width, output


def decode_jpeg_color(pixel_data: bytes, rows: int, columns: int, *, tail: bytes = b"") -> bytes:
    return decode_jpeg_baseline(pixel_data, rows, columns, tail=tail, samples=3)


def decode_color_frame(frame: bytes, output_bytes: int) -> bytes:
    """Decode SOF0 RGB and take the bounded byte count requested by nii_loadImgJPEG50."""
    if frame[:3] != b"\xff\xd8\xff":
        raise ConversionError("JPEG start-of-image marker missing")
    components: list[Component] = []
    tables: dict[int, HuffmanTable] = {}
    quantizers: dict[int, bytes] = {}
    position, restart = 2, 0
    while position + 4 <= len(frame):
        if frame[position] != 255:
            raise ConversionError("color JPEG segment marker missing")
        marker = frame[position + 1]
        size = int.from_bytes(frame[position + 2 : position + 4], "big")
        end = segment_end(frame, position, size)
        segment = frame[position + 4 : end]
        position = end
        if marker == 0xC0:
            if len(segment) < 15 or segment[0] != 8 or segment[5] != 3:
                raise UnsupportedInputError("color JPEG requires three baseline 8-bit components")
            height, width = struct.unpack_from(">HH", segment, 1)
            if height * width * 3 < output_bytes or not height or not width:
                raise ConversionError("JPEG frame dimensions differ from DICOM")
            rows, columns = height, width
            components = [
                Component(segment[i], segment[i + 1] >> 4, segment[i + 1] & 15, segment[i + 2])
                for i in (6, 9, 12)
            ]
            if any(
                c.sx not in (1, 2, 4, 8) or c.sy not in (1, 2, 4, 8) or c.quantizer > 3
                for c in components
            ):
                raise UnsupportedInputError("unverified color JPEG sampling factors")
        elif marker == 0xC4:
            _read_huffman_tables(segment, tables)
        elif marker == 0xDB:
            if len(segment) % 65:
                raise UnsupportedInputError("color JPEG requires 8-bit quantizers")
            for i in range(0, len(segment), 65):
                if segment[i] > 3:
                    raise UnsupportedInputError("invalid color JPEG quantizer")
                quantizers[segment[i]] = segment[i + 1 : i + 65]
        elif marker == 0xDD:
            if len(segment) < 2:
                raise ConversionError("invalid JPEG restart interval")
            restart = int.from_bytes(segment[:2], "big")
        elif marker == 0xDA:
            if (
                not components
                or len(segment) < 10
                or segment[0] != 3
                or segment[7:10] != bytes((0, 63, 0))
            ):
                raise UnsupportedInputError("color JPEG requires one interleaved baseline scan")
            for i, component in enumerate(components):
                identifier, selector = segment[1 + 2 * i : 3 + 2 * i]
                if identifier != component.identifier or selector & 0xEE:
                    raise UnsupportedInputError("unverified color JPEG scan component selector")
                component.dc_table, component.ac_table = selector >> 4, 16 | (selector & 1)
                if (
                    component.dc_table not in tables
                    or component.ac_table not in tables
                    or component.quantizer not in quantizers
                ):
                    raise ConversionError("required color JPEG tables are missing")
            break
        elif not (0xE0 <= marker <= 0xEF or marker == 0xFE):
            raise UnsupportedInputError(f"unverified color JPEG marker 0x{marker:02x}")
    else:
        raise ConversionError("color JPEG start-of-scan marker missing")
    sx, sy = max(c.sx for c in components), max(c.sy for c in components)
    mcu_x, mcu_y = (columns + sx * 8 - 1) // (sx * 8), (rows + sy * 8 - 1) // (sy * 8)
    for component in components:
        component.width = (columns * component.sx + sx - 1) // sx
        component.height = (rows * component.sy + sy - 1) // sy
        component.stride = mcu_x * component.sx * 8
        if (component.width < 3 and component.sx != sx) or (
            component.height < 3 and component.sy != sy
        ):
            raise UnsupportedInputError(
                "NanoJPEG does not support subsampled dimensions below three"
            )
        component.pixels = bytearray(component.stride * mcu_y * component.sy * 8)
    bits, previous = NanoBits(frame, position), [0, 0, 0]
    for mcu in range(mcu_x * mcu_y):
        if restart and mcu and mcu % restart == 0:
            bits.restart(mcu // restart - 1)
            previous = [0, 0, 0]
        y, x = divmod(mcu, mcu_x)
        for index, component in enumerate(components):
            assert component.pixels is not None
            for by in range(component.sy):
                for bx in range(component.sx):
                    block, previous[index] = _block(
                        bits,
                        tables[component.dc_table],
                        tables[component.ac_table],
                        quantizers[component.quantizer],
                        previous[index],
                    )
                    offset = (
                        (y * component.sy + by) * component.stride + x * component.sx + bx
                    ) * 8
                    for row in range(8):
                        start = offset + row * component.stride
                        component.pixels[start : start + 8] = bytes(block[row * 8 : row * 8 + 8])
    for component in components:
        while component.width < columns or component.height < rows:
            if component.width < columns:
                upsample_horizontal(component)
            if component.height < rows:
                upsample_vertical(component)
    output = bytearray(rows * columns * 3)
    a, b, c = components
    assert a.pixels is not None and b.pixels is not None and c.pixels is not None
    for row in range(rows):
        for x in range(columns):
            y = a.pixels[row * a.stride + x] << 8
            cb, cr = b.pixels[row * b.stride + x] - 128, c.pixels[row * c.stride + x] - 128
            offset = (row * columns + x) * 3
            output[offset : offset + 3] = bytes(
                (
                    clip((y + 359 * cr + 128) >> 8),
                    clip((y - 88 * cb - 183 * cr + 128) >> 8),
                    clip((y + 454 * cb + 128) >> 8),
                )
            )
    return bytes(memoryview(output)[:output_bytes])
