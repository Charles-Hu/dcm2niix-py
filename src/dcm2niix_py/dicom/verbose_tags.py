"""Physical tag trace in readDICOMx's isVerbose > 1 diagnostic branch.

Source: console/nii_dicom.cpp::readDICOMx, dcmInt, dcmFloat,
dcmFloatDouble and dcmStr, v1.0.20241211,
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. Copyright (c) 2014–2021
Chris Rorden. BSD-3-Clause; see NOTICE. This is the source's deliberately
incomplete diagnostic dump, not a dictionary-based DICOM pretty printer.
"""

import struct
from pathlib import Path

import numpy as np

from ..exceptions import UnsupportedInputError
from .private_creators import _IMPLICIT_SQ, creator_block
from .text import dcm_string

_LONG_VR = {"UN", "UC", "UR", "UT", "UV", "OB", "OD", "OF", "OL", "OV", "OW", "SV"}
_TEXT_VR = {"AE", "AS", "CS", "DA", "DS", "DT", "IS", "LO", "LT", "PN", "SH", "ST", "TM", "UI", "UT"}
_ITEM, _ITEM_END, _SQ_END = 0xFFFEE000, 0xFFFEE00D, 0xFFFEE0DD
_PIXEL = {0x7FE00010, 0x7FE00008, 0x7FE00009}
_NATIVE = {"1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2"}
_PMSCT = "1.3.46.670589.33.1.4.1"
_COMPRESSED = {_PMSCT, "1.2.840.10008.1.2.5"} | {
    f"1.2.840.10008.1.2.4.{suffix}" for suffix in (50, 51, 57, 70, 80, 81, 90, 91, 201, 203)
}


def _integer(data: bytes, position: int, length: int, endian: str) -> int:
    # dcmInt ignores the signedness declared by SS/US/SL/UL. For a VM>1
    # short value (length >= 4), it reads the first *four* bytes as one int.
    size = 2 if length <= 3 else 4
    if position + size > len(data):
        raise UnsupportedInputError("truncated numeric verbose tag")
    return int.from_bytes(data[position:position + size], "little" if endian == "<" else "big", signed=size == 4)


def _line(data: bytes, tag: int, position: int, length: int, vr: str,
          explicit: bool, endian: str, depth: int, ignored: bool) -> str:
    if position + length > len(data):
        raise UnsupportedInputError("truncated verbose DICOM value")
    prefix = f"{' ' * (depth + 1)}{tag >> 16:04x},{tag & 65535:04x}{'~' if ignored else ' '} {length}@{position} "
    text = False
    if explicit and tag != _ITEM:
        # The source appends each of the two VR bytes with strncat(..., 1).
        prefix += vr.replace("\0", "") + " "
        if vr in ("FD", "FL"):
            size, code = (8, "d") if vr == "FD" else (4, "f")
            value = struct.unpack_from(endian + code, data, position)[0] if length >= size else 0.0
            prefix += f"{value:g} "
        elif vr in ("SS", "SL", "US", "UL"):
            prefix += f"{_integer(data, position, length, endian)} "
        text = vr in _TEXT_VR
    else:
        text = length > 12
    if length > 128:
        return prefix + f"<{length} bytes>"
    if text:
        value = dcm_string(data[position:position + length], 66) if length else ""
        if len(value) > 1:
            # Both pinned x86 builds use signed char for this comparison.
            value = "".join("_" if c in '<>:"\\/*|?' or ord(c) < 32 or ord(c) >= 128 else c for c in value)
        return prefix + " " + value
    return prefix


def verbose_tags(path: Path) -> list[str]:
    """Trace physical records through native pixels or encapsulated fragments.

    Source byte lengths/offsets and its sequence-item indentation are retained;
    repeated tags are not collapsed into a Dataset. Scanner-specific internal
    CSA/protocol dumps are separate from this physical-element trace.
    """
    data = path.read_bytes()
    if len(data) < 8:
        raise UnsupportedInputError("truncated verbose DICOM input")
    part10 = data[128:132] == b"DICM"
    position, explicit, endian = (132, True, "<") if part10 else (0, False, "<")
    lines = []
    if not part10:
        lines.append("DICOM preamble and prefix missing: this is not a valid DICOM image.")
        if int.from_bytes(data[4:8], "little") > len(data):
            explicit = True
            lines.append("Guessing this is an explicit VR image.")
    switch_implicit = switch_big = False
    philips = False
    depth, positions = 0, 0
    ends: list[int] = []
    vr = "UN"
    ignore_depth = -1
    referenced = False
    philips_private = False
    compressed = encapsulated = pmsct = False
    icon, icon_depth = False, -1
    remaps: dict[tuple[int, int], int] = {}
    # readDICOMx deliberately excludes the final record when exactly eight
    # bytes remain (normally the encapsulated sequence delimiter).
    while position + 8 < len(data):
        stop = False
        group, element = struct.unpack_from(endian + "HH", data, position)
        if group != 2:
            if switch_big:
                endian, switch_big = ">", False
                group, element = struct.unpack_from(endian + "HH", data, position)
            if switch_implicit:
                explicit, switch_implicit = False, False
        tag = group << 16 | element
        position += 4
        unnested = False
        while ends and ends[-1] <= position:
            ends.pop()
            depth -= 1
            unnested = True
        if tag == _ITEM_END:
            depth -= 1
            unnested = True
        if unnested:
            if icon_depth >= 0 and depth <= icon_depth:
                icon, icon_depth = False, -1
            if tag != _ITEM and depth <= ignore_depth:
                ignore_depth = -1
            depth = max(depth, 0)
            referenced = philips_private = False
        if tag == _ITEM:
            item_length = int.from_bytes(data[position:position + 4], "little" if endian == "<" else "big")
            if item_length != 0xFFFFFFFF:
                ends.append(position + item_length)
            depth += 1
            length = 4
        elif tag in (_ITEM_END, _SQ_END) and not encapsulated:
            vr, length = "NA", 4
        elif explicit:
            vr = data[position:position + 2].decode("latin-1")
            if data[position + 1] < ord("A"):
                length = struct.unpack_from(endian + "I", data, position)[0]
                position += 4
            elif vr in _LONG_VR:
                if position + 8 > len(data):
                    raise UnsupportedInputError("truncated verbose DICOM length")
                position += 4
                length = struct.unpack_from(endian + "I", data, position)[0]
                position += 4
            elif vr == "SQ":
                length = 8  # source reports the VR/length header as SQ data
            else:
                length = struct.unpack_from(endian + "H", data, position + 2)[0]
                position += 4
        else:
            vr = "UN"
            length = struct.unpack_from(endian + "I", data, position)[0]
            position += 4
            if tag in _IMPLICIT_SQ or tag == 0x00189076 or philips and tag == 0x2005140F:
                vr, length = "SQ", 0
        if length == 0xFFFFFFFF and vr == "OB" and icon:
            length = 0
        if length == 0xFFFFFFFF:
            vr, length = "SQ", 8
        if tag == _ITEM and vr == "OB" and icon:
            length += item_length
        if tag == _ITEM and encapsulated:
            length = _integer(data, position, 4, endian)
            position += 4
            if length < 0:
                raise UnsupportedInputError("negative encapsulated verbose fragment length")
        if position + length > len(data):
            raise UnsupportedInputError("truncated verbose DICOM value")
        ignored = ignore_depth >= 0 or referenced or icon and group & 0x0028 == 0x0028
        effective = tag
        if group % 2:
            if 0x10 <= element <= 0xFF:
                remaps.pop((group, element), None)
                target = creator_block(group, data[position:position + length])
                if target and target != element and len(remaps) + 1 < 16:
                    lines.append(f"new remapping ({len(remaps)}) {group:04x},{element:02x}xy -> {group:04x},{target:02x}xy")
                    remaps[group, element] = target
            elif (group, element >> 8) in remaps:
                effective = group << 16 | remaps[group, element >> 8] << 8 | (element & 255)
                lines.append(f"remapping {group:04x},{element:04x} -> {effective >> 16:04x},{effective & 65535:04x}")
                ignored = True  # source marks any remapped tag with '~'
        if not (ignore_depth >= 0 or referenced or icon and group & 0x0028 == 0x0028):
            value = data[position:position + length]
            if effective == 0x00020010:
                syntax = dcm_string(value, 66)
                switch_implicit = syntax == "1.2.840.10008.1.2"
                switch_big = syntax == "1.2.840.10008.1.2.2"
                compressed, pmsct = syntax in _COMPRESSED, syntax == _PMSCT
                # Unknown/deflated syntax stops the source parser at this tag.
                # Admission owns its error, rather than the diagnostic helper.
                stop = bool(syntax and syntax not in _NATIVE | _COMPRESSED)
            elif effective == 0x00080070:
                philips = value[:2].upper() == b"PH"
            elif effective == 0x2005140F:
                philips_private = True
            elif effective == 0x00200032 and not philips_private:
                try:
                    coordinates = [np.float32(float(v)) for v in value.rstrip(b" \0").split(b"\\")]
                except (ValueError, OverflowError) as exc:
                    raise UnsupportedInputError("malformed verbose patient position") from exc
                if len(coordinates) != 3:
                    raise UnsupportedInputError("verbose patient position requires three values")
                positions += 1
                lines.append(f"   Patient Position 0020,0032 (#,@,X,Y,Z)\t{positions}\t{position}\t" + "\t".join(f"{float(v):g}" for v in coordinates))
            elif effective == 0x04000561 and length <= 8:
                ignore_depth = depth
            elif effective == 0x00089092 and length <= 8:
                referenced = True
            elif (effective == 0x00880200 and length <= 8
                  or effective == 0x07A310CE
                  or effective == 0x00091110 and vr == "SQ" and length == 8
                  or effective == 0x00290010 and length > 4 and value.startswith(b"GEII")):
                icon = True
                if icon_depth < 0:
                    icon_depth = depth
            elif effective == 0x07A1100A and pmsct:
                stop = True
            elif effective in _PIXEL:
                if not icon:
                    if effective == 0x7FE00010 and compressed:
                        encapsulated, length = True, 0
                    else:
                        stop = True
                icon = False
        lines.append(_line(data, tag, position, length, vr, explicit, endian, depth, ignored))
        if stop:
            return lines
        position += length
    return lines
