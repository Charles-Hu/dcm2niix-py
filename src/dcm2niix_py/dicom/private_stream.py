"""Retain the physical order of repeated private attributes during DICOM parsing.

The readDICOMx callback in console/nii_dicom.cpp visits each encoded element.
Source behavior: dcm2niix v1.0.20241211, 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55,
BSD-3-Clause; see NOTICE. The Python implementation uses pydicom's element
reader. Its ordinary Dataset mapping retains only the last occurrence of an ID.
"""

import struct
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import BinaryIO

from pydicom.dataelem import DataElement, RawDataElement
from pydicom.dataset import Dataset
from pydicom.filereader import data_element_generator
from pydicom.tag import BaseTag

from ..exceptions import UnsupportedInputError

Record = RawDataElement | DataElement
# Classic diffusion callbacks also depend on repeated public positions and
# b-values. A Dataset's ordinary lookup preserves only the last occurrence.
_DIFFUSION_IDS = {0x00200032, 0x00189075, 0x00189087, 0x00189089, 0x00189602}


def value_position(record: Record) -> int:
    return record.value_tell if isinstance(record, RawDataElement) else int(record.file_tell or 0)


@dataclass
class PrivateStream:
    file: BinaryIO
    base: int = 0
    item_end: int | None = None
    offsets: dict[BaseTag, list[tuple[int, str | None, int]]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def observe(self, tag: BaseTag, vr: str | None, length: int) -> bool:
        position = self.file.tell()
        if self.item_end is not None and position > self.item_end:
            return True
        if tag.is_private or int(tag) in _DIFFUSION_IDS:
            self.offsets[tag].append((position, vr, length))
        return False

    def item(self, ds: Dataset, parent: Record, undefined: bool) -> "PrivateStream":
        # Defined-length SQ values are decoded from a byte buffer starting at
        # their value. Undefined-length SQ values use the enclosing file buffer.
        base = self.base if undefined else self.base + value_position(parent)
        child = PrivateStream(self.file, base)
        if not any(tag.is_private or int(tag) in _DIFFUSION_IDS for tag in ds.keys()):
            return child
        implicit, little = ds.original_encoding
        if implicit is None or little is None:
            raise UnsupportedInputError("private item without a known wire encoding")
        self.file.seek(self.base + ds.seq_item_tell)
        header = self.file.read(8)
        if len(header) != 8:
            raise UnsupportedInputError("truncated private sequence item")
        group, element, length = struct.unpack(("<" if little else ">") + "HHI", header)
        if (group, element) != (0xFFFE, 0xE000):
            raise UnsupportedInputError("unverified private sequence item framing")
        if length != 0xFFFFFFFF:
            child.item_end = self.file.tell() + length
        # The array values are already available in the ordinary Dataset.
        # Only header offsets are required to recover repeated private IDs.
        for _ in data_element_generator(
            self.file, implicit, little, stop_when=child.observe, defer_size=0
        ):
            if child.item_end is not None and self.file.tell() >= child.item_end:
                break
        return child

    def repeated_records(self, ds: Dataset) -> list[Record] | None:
        repeated = {tag for tag, positions in self.offsets.items() if len(positions) > 1}
        if not repeated:
            return None
        implicit, little = ds.original_encoding
        if implicit is None or little is None:
            raise UnsupportedInputError("repeated private tag without a known wire encoding")
        records: list[Record] = [
            ds.get_item(tag, keep_deferred=True) for tag in ds.keys() if tag not in repeated
        ]
        for tag in repeated:
            for position, vr, length in self.offsets[tag]:
                if length == 0xFFFFFFFF:
                    raise UnsupportedInputError("repeated undefined-length private tag is unverified")
                self.file.seek(position)
                records.append(RawDataElement(
                    tag, vr, length, self.file.read(length), position - self.base, implicit, little
                ))
        return sorted(records, key=value_position)


def records(ds: Dataset) -> Iterator[Record]:
    tags = ds.keys() if ds.original_encoding != (None, None) else sorted(ds.keys())
    for tag in tags:
        yield ds.get_item(tag, keep_deferred=True)
