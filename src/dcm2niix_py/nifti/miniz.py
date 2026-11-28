"""miniz 1.15 x86/x64 parse choices and writeNiiGz's deterministic gzip frame.

Sources: console/miniz.c::tdefl_find_match, tdefl_compress_normal,
tdefl_compress_fast, tdefl_init, tdefl_create_comp_flags_from_zip_params
(Rich Geldreich, public domain), and console/nii_dicom_batch.cpp::writeNiiGz
(Chris Rorden, BSD-3-Clause), at 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
See third_party_licenses/miniz-unlicense.txt and dcm2niix.txt.
"""

import struct
import zlib

from .._platform import CLOUDFLARE_ZLIB
from .deflate import BitWriter, Token, write_block

WINDOW = 32768
MASK = WINDOW - 1
PROBES = (0, 1, 6, 32, 16, 32, 128, 256, 512, 768, 1500)


class Blocks:
    def __init__(self, data: bytes):
        self.data = data
        self.writer = BitWriter()
        self.start = 0
        self.raw_size = 0
        self.code_bytes = 1
        self.tokens: list[Token] = []

    def record(self, token: Token) -> None:
        self.tokens.append(token)
        if isinstance(token, int):
            self.raw_size += 1
            self.code_bytes += 1
        else:
            self.raw_size += token[0]
            self.code_bytes += 3
        if len(self.tokens) % 8 == 0:
            self.code_bytes += 1

    def flush(self, available: bool, final: bool = False) -> None:
        end = self.start + self.raw_size
        write_block(self.writer, self.tokens, self.data, self.start, end, available, final)
        self.start, self.raw_size, self.code_bytes = end, 0, 1
        self.tokens.clear()


def _match(
    data: bytes,
    pos: int,
    previous: list[int],
    distance_limit: int,
    length_limit: int,
    best: int,
    probes: int,
) -> tuple[int, int]:
    """Unsigned 16-bit links, 3 suffix probes per outer iteration, nearest tie wins."""
    distance = 0
    candidate = pos & MASK
    if length_limit <= best:
        return distance, best
    # The source diminishes the probe budget after a previous long match.
    rounds = ((probes if best < 32 else probes >> 2) + 2) // 3
    for _ in range(rounds):
        for _ in range(3):
            link = previous[candidate]
            delta = (pos - link) & 65535
            if link == 0 or delta > distance_limit:
                return distance, best
            candidate = link & MASK
            head = pos - delta
            if data[head + best - 1 : head + best + 1] == data[pos + best - 1 : pos + best + 1]:
                break
        else:
            continue
        if not delta:
            return distance, best
        if data[head : head + 2] != data[pos : pos + 2]:
            continue
        length = 2
        while length < length_limit and data[head + length] == data[pos + length]:
            length += 1
        if length > best:
            distance, best = delta, length
            if length == length_limit:
                break
    return distance, best


def _normal(blocks: Blocks, level: int) -> None:
    data = blocks.data
    table = [0] * WINDOW
    previous = [0] * WINDOW
    pos = inserted = history = 0
    saved_length = saved_distance = 0
    while pos < len(data):
        lookahead = min(258, len(data) - pos)
        while inserted <= pos + lookahead - 3:
            key = ((data[inserted] << 10) ^ (data[inserted + 1] << 5) ^ data[inserted + 2]) & MASK
            previous[inserted & MASK] = table[key]
            table[key] = inserted & 65535
            inserted += 1
        history = min(history, WINDOW - lookahead)
        distance, length = _match(
            data, pos, previous, history, lookahead, saved_length or 2, PROBES[level]
        )
        if (length == 3 and distance >= 8192) or (pos & MASK) == distance:
            distance, length = 0, 0
        move = 1
        if saved_length:
            if length > saved_length:
                blocks.record(data[pos - 1])
                if length >= 128:
                    blocks.record((length, distance))
                    move, saved_length = length, 0
                else:
                    saved_length, saved_distance = length, distance
            else:
                blocks.record((saved_length, saved_distance))
                move, saved_length = saved_length - 1, 0
        elif not distance:
            blocks.record(data[pos])
        elif level <= 3 or length >= 128:
            blocks.record((length, distance))
            move = length
        else:
            saved_length, saved_distance = length, distance
        pos += move
        history = min(WINDOW, history + move)
        if blocks.code_bytes > 65536 - 8 or (
            blocks.raw_size > 31 * 1024 and ((blocks.code_bytes * 115) >> 7) >= blocks.raw_size
        ):
            blocks.flush(pos - blocks.start <= history)
    blocks.flush(pos - blocks.start <= history, final=True)


def _level_one(blocks: Blocks) -> None:
    """Direct-mapped trigram path selected by the x86/x64 miniz level-one flags."""
    data = blocks.data
    table = [0] * 4096
    pos = history = 0
    while pos < len(data):
        end = min(len(data), pos + 4096)
        history = min(history, WINDOW - (end - pos))
        while pos < end:
            length, distance = 1, 0
            if end - pos >= 4:
                triple = data[pos] | (data[pos + 1] << 8) | (data[pos + 2] << 16)
                key = (triple ^ (triple >> 17)) & 4095
                distance = (pos - table[key]) & 65535
                table[key] = pos & 65535
                if 0 < distance <= history:
                    head = pos - distance
                    if data[head : head + 3] == data[pos : pos + 3]:
                        length = 3
                        while (
                            length < min(258, end - pos)
                            and data[head + length] == data[pos + length]
                        ):
                            length += 1
                        if length == 3 and distance >= 8192:
                            length = 1
            blocks.record(data[pos] if length == 1 else (length, distance))
            pos += length
            history = min(WINDOW, history + length)
            if blocks.code_bytes > 65536 - 8:
                blocks.flush(pos - blocks.start <= history)
    blocks.flush(pos - blocks.start <= history, final=True)


def deflate_raw(data: bytes, level: int) -> bytes:
    """miniz's level-to-probe selection, before container-specific framing."""
    if not 1 <= level <= 10:
        raise ValueError("miniz level must be 1..10")
    blocks = Blocks(data)
    if level == 1:
        _level_one(blocks)
    else:
        _normal(blocks, level)
    return bytes(blocks.writer.data)


def gzip_nifti(data: bytes, level: int, *, header_size: int = 0) -> bytes:
    """writeNiiGz/writeMghGz clamp 10 to 9 and substitute default 6 for 11.

    nii_dicom_batch.cpp #ifndef MZ_UBER_COMPRESSION defines a macro of 9.
    miniz's same-named enum value 10 does not satisfy that preprocessor check.
    """
    if not 1 <= level <= 11:
        raise ValueError("gzip level must be 1..11")
    effective = 6 if level == 11 else min(9, level)
    if CLOUDFLARE_ZLIB:
        if not 0 <= header_size <= len(data):
            raise ValueError("Invalid header size")
        # These upstream builds use zlib. DEFLATE block choices may differ
        # between encoders while the complete decompressed payload stays exact.
        stream = zlib.compress(data, effective, wbits=-zlib.MAX_WBITS)
    else:
        stream = deflate_raw(data, effective)
    header = bytes.fromhex("1f8b08000000000000ff")
    trailer = struct.pack("<II", zlib.crc32(data), len(data) & 0xFFFFFFFF)
    return header + stream + trailer
