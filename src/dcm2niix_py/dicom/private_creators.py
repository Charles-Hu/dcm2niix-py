"""Private creator callback rebasing in readDICOMx (salvageAgfa, issue 437).

Source: console/nii_dicom.cpp::readDICOMx and isSQ, v1.0.20241211,
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. Copyright (c) 2014-2021
Chris Rorden. BSD-3-Clause; see NOTICE.
"""

from copy import copy
from pathlib import Path
from typing import Literal

from pydicom.dataelem import DataElement, RawDataElement
from pydicom.dataset import Dataset
from pydicom.filereader import read_partial
from pydicom.sequence import Sequence
from pydicom.tag import BaseTag, Tag

from ..exceptions import UnsupportedInputError
from .numeric import MR_ACQUISITION_INTEGERS, callback_width, int_from_bytes
from .private_stream import PrivateStream, Record, records
from .text import dcm_string, prepare_text

# Successive independent strstr checks in the source. The repeated SIEMENS
# MR HEADER assignment finally selects group 0051, even in group 0019.
_CREATORS = (
    ("SIEMENS MR HEADER", 0x0019, 0x10),
    ("SIEMENS MR SDS 01", 0x0021, 0x10),
    ("SIEMENS MR SDI 02", 0x0021, 0x11),
    ("SIEMENS CSA HEADER", 0x0029, 0x10),
    ("SIEMENS MR HEADER", 0x0051, 0x10),
    ("GEMS_ACQU_01", 0x0019, 0x10),
    ("GEMS_RELA_01", 0x0021, 0x10),
    ("GEMS_SERS_01", 0x0025, 0x10),
    ("GEMS_PARM_01", 0x0043, 0x10),
)

_IMPLICIT_SQ = {
    0x00081111, 0x00081115, 0x00081140, 0x00081199, 0x00082218, 0x00089092,
    0x00189006, 0x00189042, 0x00189045, 0x00189049, 0x00189076, 0x00189112, 0x00189114,
    0x00189115, 0x00189117, 0x00189119, 0x00189125, 0x00189152, 0x00189176,
    0x00189226, 0x00189239, 0x00209071, 0x00209111, 0x00209113, 0x00209116,
    0x00209221, 0x00209222, 0x00289110, 0x00289132, 0x00289145, 0x00400260,
    0x00400555, 0x0040A170, 0x52009229, 0x52009230,
}


def traversed_sequence(record: Record, implicit: bool, philips: bool) -> bool:
    """Mirror readDICOMx's SQ recognition and masked evidence sequences."""
    tag = record.tag
    if tag in (0x04000561, 0x00089092):
        return False
    undefined = record.length == 0xFFFFFFFF if isinstance(record, RawDataElement) else record.is_undefined_length
    if undefined and tag.group < 0x7FE0:
        return True
    if implicit:
        return tag in _IMPLICIT_SQ or (philips and tag == 0x2005140F)
    return record.VR == "SQ"


def creator_block(group: int, value: str | bytes) -> int:
    """Return the effective canonical block, or zero after source group check."""
    raw = value if isinstance(value, bytes) else str(value).encode("latin-1", errors="replace")
    name = dcm_string(raw, 66).encode("latin-1").upper().decode("latin-1")
    selected = (0, 0)
    for marker, target_group, target_block in _CREATORS:
        if marker in name:
            selected = target_group, target_block
    if group in (0x07A1, 0x07A3) and "ELSCINT1" in name:
        selected = group, 0x10
    for prefix, target_group in (("PHILIPS IMAGING", 0x2001), ("PHILIPS MR IMAGING", 0x2005)):
        if prefix in name:
            for number in range(1, 6):
                if f"DD {number:03}" in name:
                    selected = target_group, 0x0F + number
    # Upstream compares mixed-case "Image Private Header" to the uppercased
    # creator string. The UIH branch consequently never establishes a remap.
    return selected[1] if selected[0] == group else 0


def _scope(
    ds: Dataset,
    blocks: dict[tuple[int, int], tuple[int, str]],
    implicit: bool,
    vendor: str,
    wire: PrivateStream | None,
) -> Dataset:
    mapped: dict[BaseTag, Record] = {}
    philips = vendor == "PH"
    events: list[tuple[BaseTag, Record]] = []
    repeated = wire.repeated_records(ds) if wire is not None else None
    changed = duplicate = repeated is not None
    context = None
    if repeated is not None:
        # Decode each occurrence against the declarations preceding it.
        # Preserve the wire record until its length-dependent callback runs.
        context = copy(ds)
        context._dict = {tag: value for tag, value in ds._dict.items() if not tag.is_private}
        context._private_blocks = {}
    for record in records(ds) if repeated is None else repeated:
        tag = record.tag
        destination = tag
        declared = ""
        if tag.is_private_creator:
            key = (tag.group, tag.element)
            blocks.pop(key, None)
            value = record.value or ""
            target = creator_block(tag.group, value)
            if target and target != tag.element and len(blocks) + 1 < 16:
                declared = dcm_string(value, 66) if isinstance(value, bytes) else str(value)
                blocks[key] = target, declared
        elif tag.is_private and tag.element >= 0x1000:
            mapping = blocks.get((tag.group, tag.element >> 8))
            if mapping is not None:
                replacement_block, declared = mapping
                destination = Tag(tag.group, replacement_block << 8 | (tag.element & 0xFF))
        if wire is not None and isinstance(record, RawDataElement) and (
            record.length < 4 or destination in (0x00209057, 0x00209128)
        ):
            width = callback_width(destination, vendor)
            frame_index = destination in (0x00209057, 0x00209128)
            if frame_index and not width and record.length < 4:
                # There is no stack-index callback for this manufacturer.
                # Do not ask the VR decoder to interpret a truncated UL.
                changed = True
                continue
            if record.length < width or (frame_index and width):
                # readDICOMx gives the callback the address in the file
                # buffer even when the declared value length is too short.
                if record.length >= width and isinstance(record.value, bytes):
                    word = record.value[:width]
                else:
                    wire.file.seek(wire.base + record.value_tell)
                    word = wire.file.read(width)
                if len(word) != width:
                    raise UnsupportedInputError(f"short numeric callback at {tag} extends past DICOM file")
                endian: Literal["little", "big"] = "little" if record.is_little_endian else "big"
                if destination == 0x00209165:
                    value = Tag(int.from_bytes(word[:2], endian), int.from_bytes(word[2:], endian))
                    vr = "AT"
                else:
                    value = int.from_bytes(word, endian, signed=frame_index)
                    vr = "SL" if frame_index else "US"
                if not (frame_index and record.length == 4 and record.VR in (None, "UL") and value >= 0):
                    record = DataElement(tag, vr, value, file_value_tell=record.value_tell)
                    changed = True
                    if destination in (0x00280010, 0x00280011):
                        ds._dcm2niix_short_dimensions = True
        # The four public MR acquisition callbacks consume one dcmInt even
        # when nested in an item. Decode before pydicom splits the US into
        # words (or rejects the final unpaired byte).
        if (destination in MR_ACQUISITION_INTEGERS and isinstance(record, RawDataElement)
                and record.length > 2 and isinstance(record.value, bytes)):
            value = int_from_bytes(record.value, "<" if record.is_little_endian else ">")
            vr = "US" if 0 <= value <= 65535 else "SL"
            record = DataElement(tag, vr, value, file_value_tell=record.value_tell)
            changed = True
        # kTRArray floors the byte length to a number of complete floats.
        # pydicom's inferred FL rejects this documented wire-level callback
        # before the converter can ignore the trailing bytes.
        if (philips and int(destination) == 0x20051030 and isinstance(record, RawDataElement)
                and record.length % 4 and record.VR in (None, "FL")):
            record = record._replace(VR="OB")
            changed = True
        if context is not None:
            context[tag] = copy(record)
            record = context[tag]
        undefined = record.length == 0xFFFFFFFF if isinstance(record, RawDataElement) else record.is_undefined_length
        if traversed_sequence(record, implicit, philips):
            element = ds[tag] if isinstance(record, RawDataElement) else record
            if element.VR == "SQ":
                children = [
                    _scope(
                        item, blocks, implicit, vendor,
                        wire.item(item, record, undefined) if wire is not None else None,
                    )
                    for item in element.value
                ]
                if any(left is not right for left, right in zip(children, element.value, strict=True)):
                    new_element = copy(element)
                    new_element.value = Sequence(children)
                    record = new_element
                    changed = True
        if destination != tag:
            # Decode using the creator and original encoding of the physical
            # tag. The canonical ID is only assigned to its source callback.
            replacement = copy(ds[tag] if isinstance(record, RawDataElement) else record)
            replacement.tag = destination
            replacement.private_creator = declared
            record = replacement
            changed = True
        duplicate |= destination in mapped
        mapped[destination] = record
        events.append((tag, record))
    if not changed:
        return ds
    view = copy(ds)
    view._dict = mapped
    view._private_blocks = {}
    if duplicate:
        # Point lookups see the last callback. Stream readers (e.g. the
        # Philips gradient collector) still see every occurrence in order.
        view._dcm2niix_private_events = [
            ds[original] if isinstance(event, RawDataElement) else event for original, event in events
        ]
    return view


def normalize_creators(ds: Dataset, wire: PrivateStream | None = None) -> Dataset:
    """Expose source callback IDs without editing files or caller-owned tags."""
    if getattr(ds, "_dcm2niix_private_prepared", False):
        return ds
    syntax = str(getattr(ds, "file_meta", Dataset()).get("TransferSyntaxUID", ""))
    implicit = syntax == "1.2.840.10008.1.2" if syntax else ds.original_encoding[0] is True
    vendor = str(ds.get("Manufacturer", ""))[:2].upper()
    result = _scope(ds, {}, implicit, vendor, wire)
    if result is not ds:
        result._dcm2niix_private_prepared = True
    return result


def read_image_dataset(path: Path, *, force: bool = False) -> Dataset:
    """Read an image and retain the source callback order of duplicate private IDs."""
    with path.open("rb") as stream:
        wire = PrivateStream(stream)
        ds = read_partial(stream, stop_when=wire.observe, force=force)
        # Preserve the source's raw string decoding before a repeated private
        # record requires materializing the dataset in physical order.
        prepare_text(ds)
        result = normalize_creators(ds, wire)
    result._dcm2niix_private_prepared = True
    return result
