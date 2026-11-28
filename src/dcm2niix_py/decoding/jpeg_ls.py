"""DICOM frame adapter for the bundled CharLS 1.x reader and its output layout.

Derived from console/charls/jpegstreamreader.cpp (ComputeDefault, Read, ReadHeader,
ReadMarker, ReadStartOfFrame, ReadStartOfScan) and console/nii_dicom.cpp
(nii_loadImgJPEGLS), commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
CharLS: Jan de Vaan, BSD-3-Clause. See third_party_licenses and NOTICE.
The zero-run witness follows console/charls/scan.h (EncodeRunPixels,
DecodeRunPixels), jpegls.cpp (J) and encoderstrategy.h (EndScan) at that commit.
"""

import re
import struct

import numpy as np

from ..exceptions import ConversionError, UnsupportedInputError
from .encapsulation import single_fragment

_MARKER = re.compile(b"\xff[\x80-\xff]")
_RUN_EXPONENTS = (
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
    4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15,
)


class CharLSFailure(ConversionError):
    """The reference loader emits this diagnostic on stdout."""


def _segment(marker: int, payload: bytes) -> bytes:
    return bytes((255, marker)) + struct.pack(">H", 2 + len(payload)) + payload


def _defaults(maximum: int, near: int) -> tuple[int, int, int, int, int]:
    factor = (min(maximum, 4095) + 128) // 256
    thresholds = []
    previous = near + 1
    for value in (2 + factor + 3 * near, 3 + 4 * factor + 5 * near, 4 + 17 * factor + 7 * near):
        previous = value if previous <= value <= maximum else previous
        thresholds.append(previous)
    t1, t2, t3 = thresholds
    return maximum, t1, t2, t3, 64


def _complete_zero_runs(entropy: bytes, height: int, width: int) -> bool:
    """Check the entire lossless scan against uninterrupted runs from the zero boundary."""
    run_index = ones = 0
    for _ in range(height):
        remaining = width
        while remaining >= 1 << _RUN_EXPONENTS[run_index]:
            remaining -= 1 << _RUN_EXPONENTS[run_index]
            run_index = min(31, run_index + 1)
            ones += 1
        if remaining:
            # At end of line a single one covers the remaining short run.
            ones += 1
    pairs, tail = divmod(ones, 15)
    expected = b"\xff\x7f" * pairs  # one stuffed zero after each FF
    if tail >= 8:
        expected += b"\xff" + bytes([((1 << (tail - 8)) - 1) << (15 - tail)])
    elif tail:
        expected += bytes([((1 << tail) - 1) << (8 - tail)])
    return entropy == expected


def _stream(
    frame: bytes, *, rgb_description: tuple[int, int, int] | None = None
) -> tuple[bytes | None, int, int, int, int, int]:
    """Read the frame description and adapt markers for the legacy decode paths."""
    header_error = "CharLS failed to read header."
    start = re.match(b"\xff+\xd8", frame)
    if not start:
        raise CharLSFailure(header_error)
    output = bytearray(b"\xff\xd8")
    pos, scan = start.end(), 0
    height = width = bits = components = mode = 0
    presets = None
    transform_marker = b""
    while pos < len(frame):
        error = "CharLS failed to read image." if scan else header_error
        if frame[pos] != 255 or (scan and frame[pos : pos + 2] not in (b"\xff\xda", b"\xff\xdd")):
            raise CharLSFailure(error)
        while pos < len(frame) and frame[pos] == 255:
            pos += 1
        if pos + 3 > len(frame):
            raise CharLSFailure(error)
        marker = frame[pos]
        if marker == 0xDA:
            # ReadStartOfScan consumes the fields independent of the length word.
            if pos + 3 >= len(frame):
                raise CharLSFailure(error)
            size = 6 + 2 * frame[pos + 3]
        else:
            size = int.from_bytes(frame[pos + 1 : pos + 3], "big")
        end = pos + 1 + size
        if size < 2 or end > len(frame):
            raise CharLSFailure(error)
        segment = frame[pos + 3 : end]
        pos = end
        if rgb_description is not None and marker not in (0xF7, 0xDA):
            # The original reduced-precision stream goes to CharLS intact. Only read the
            # frame/scan description here to check the destination before decode.
            continue
        if marker == 0xDD:
            # JPEG-LS permits a 16-, 24- or 32-bit restart interval. An
            # explicit zero leaves the following scan in its no-restart mode.
            if len(segment) not in (2, 3, 4) or any(segment):
                raise CharLSFailure(error)
        elif marker == 0xF7:
            if len(segment) < 6:
                raise CharLSFailure(error)
            bits, height, width, components = struct.unpack_from(">BHHB", segment)
        elif marker == 0xF8:
            if len(segment) < 11 or segment[0] != 1:
                raise CharLSFailure(error)
            presets = struct.unpack_from(">5H", segment, 1)
        elif marker == 0xE8:
            if len(segment) < 4:
                raise CharLSFailure(error)
            if segment[:4] == b"mrfx":
                if len(segment) < 5 or segment[4] > 3:
                    raise CharLSFailure(error)
                transform_marker = _segment(marker, segment[:5])
        elif marker in (0xE0, 0xE7, 0xFE):
            continue
        elif marker == 0xDA:
            n = segment[0] if segment else 0
            if not n or n not in (1, components) or len(segment) != 4 + 2 * n:
                raise CharLSFailure(error)
            near, mode, transform = segment[-3:]
            if transform or mode > 2:
                raise CharLSFailure(error)
            if not 2 <= bits <= 16 or not width or not height:
                raise CharLSFailure("CharLS failed to read image.")
            if rgb_description is not None:
                if (height, width, bits) != rgb_description or components != 3:
                    precision = ("two", "three", "four", "five", "six", "seven")[rgb_description[2] - 2]
                    raise UnsupportedInputError(
                        f"JPEG-LS frame does not match the {precision}-bit RGB DICOM description"
                    )
                # T.87 uses different default thresholds below MAXVAL=128. Pass the
                # original entropy and all per-scan presets to the standard decoder.
                return frame, height, width, bits, components, mode
            if not scan and (
                (components == 4 and mode == 2) or (components not in (3, 4) and mode != 0)
            ):
                # JpegLsDecode receives the first SOS parameters from JpegLsReadHeader.
                raise CharLSFailure("CharLS failed to read image.")
            if not scan:
                # The last SOF before SOS supplies the frame parameters. The old
                # reader does not consult its component descriptors.
                descriptors = b"".join(bytes((i + 1, 0x11, 0)) for i in range(components))
                sof = struct.pack(">BHHB", bits, height, width, components)
                output.extend(_segment(0xF7, sof + descriptors))
                output.extend(transform_marker)
            if bits < 8 or presets:
                # The pinned reader constructs a fresh codec for each scan. An
                # omitted threshold is derived from that scan's own NEAR.
                nominal = (1 << bits) - 1
                # CreateOptimizedCodec keeps the nominal range with default RESET.
                # The generic nondefault-RESET factory assigns the supplied MAXVAL.
                maximum = presets[0] if presets and presets[4] not in (0, 64) else nominal
                defaults = _defaults(maximum, near)
                thresholds_and_reset = tuple(
                    v or d for v, d in zip((presets or defaults)[1:], defaults[1:])
                )
                preset_data = struct.pack(">5H", maximum, *thresholds_and_reset)
                output.extend(_segment(0xF8, b"\x01" + preset_data))
            selectors = b"".join(bytes((i + 1, 0)) for i in range(scan, scan + n))
            output.extend(_segment(marker, bytes([n]) + selectors + segment[-3:]))
            # JPEG-LS stuffs a zero bit after FF in entropy data; marker bytes
            # have their high bit set. EndScan needs a marker, not specifically EOI.
            following = _MARKER.search(frame, pos)
            if following is None:
                raise CharLSFailure("CharLS failed to read image.")
            entropy = frame[pos : following.start()]
            if presets and (bits, components, mode, near) == (8, 1, 0, 0) and not transform_marker:
                maximum, t1, t2, t3, _ = presets
                # For NEAR=0, all positive thresholds map a zero gradient to
                # context zero even when unordered. Each entire line then repeats
                # its zero left pixel. Any interrupted or incomplete scan falls
                # through to CharLS, which rejects invalid threshold order.
                if (
                    1 <= min(t1, t2, t3) and max(t1, t2, t3) <= maximum <= 255
                    and not t1 <= t2 <= t3
                    and _complete_zero_runs(entropy, height, width)
                ):
                    # A complete run never updates a context counter. EndScan
                    # stops at the first marker after the aligned scan and Read
                    # returns after its final component, independent of any tail.
                    return None, height, width, bits, components, mode
            output.extend(entropy)
            scan += n
            if mode or scan == components:
                output.extend(b"\xff\xd9")
                return bytes(output), height, width, bits, components, mode
            pos = following.start()
        else:
            raise CharLSFailure(error)
    raise CharLSFailure(header_error)


def decode_jpeg_ls(
    pixel_data: bytes, rows: int, columns: int, allocated: int, samples: int,
    *, rgb_bits_stored: int | None = None,
) -> bytes:
    stream, height, width, bits, components, mode = _stream(
        bytes(single_fragment(pixel_data, "JPEG-LS")),
        rgb_description=(
            (rows, columns, rgb_bits_stored)
            if rgb_bits_stored is not None and 2 <= rgb_bits_stored < 8 else None
        ),
    )
    word_size = (bits + 7) // 8
    stream_bytes = width * height * components * word_size
    dicom_bytes = rows * columns * samples * (allocated // 8)
    if stream_bytes > dicom_bytes:
        raise CharLSFailure("CharLS failed to read image.")
    if stream_bytes < dicom_bytes:
        raise UnsupportedInputError(
            "JPEG-LS codestream does not initialize the complete DICOM pixel buffer"
        )
    if stream is None:
        return bytes(dicom_bytes)
    try:
        import imagecodecs

        pixels = imagecodecs.jpegls_decode(stream)
    except ImportError as exc:
        raise UnsupportedInputError("JPEG-LS requires the dcm2niix-py[codecs] extra") from exc
    except (RuntimeError, ValueError) as exc:
        raise CharLSFailure("CharLS failed to read image.") from exc
    shape = (height, width) if components == 1 else (height, width, components)
    if pixels.shape != shape or pixels.dtype != np.dtype(f"u{word_size}"):
        raise CharLSFailure("CharLS failed to read image.")
    # Legacy CharLS emits planes for separate scans. For standard RGB24 DICOM,
    # assemble_rgb consumes triplets (PS3.5 table 8.2.3-1, D058).
    rgb_triplets = word_size == 1 and (height, width, components, bits) == (
        rows, columns, 3, rgb_bits_stored
    )
    if mode == 0 and components > 1 and not rgb_triplets:
        pixels = pixels.transpose(2, 0, 1)
    return pixels.astype(pixels.dtype.newbyteorder("<"), copy=False).tobytes()
