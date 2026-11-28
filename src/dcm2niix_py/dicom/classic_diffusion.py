"""Classic per-file diffusion callbacks, console/nii_dicom.cpp::readDICOMx,
set_bVal, set_bMatrix, set_directionality0018_9075, set_orientation0018_9089,
set_diffusion_directionPhilips, set_isAtFirstPatientPosition_tvd and _update_tvd.
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. BSD-3-Clause, see NOTICE.
"""

import math
import re
import struct
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
from pydicom.dataelem import DataElement
from pydicom.dataset import Dataset

from ..exceptions import UnsupportedInputError
from ..scaling.philips import _ordered_elements
from .numeric import decimal_prefix, element_bytes

PRIVATE_B = 0x20011003
PRIVATE_AXES = (0x200510B0, 0x200510B1, 0x200510B2)
GE_B = 0x00431039
GE_AXES = (0x001910BB, 0x001910BC, 0x001910BD)
SIEMENS_B, SIEMENS_VECTOR = 0x0019100C, 0x0019100E
PUBLIC_B, PUBLIC_VECTOR = 0x00189087, 0x00189089
DIRECTIONALITY, POSITION, BXX = 0x00189075, 0x00200032, 0x00189602
DIFFUSION_GROUP, DIRECTION_GROUP, MATRIX_GROUP = 0x00189117, 0x00189076, 0x00189601


def callbacks(ds: Dataset, implicit: bool, vendor: str, xa_frames: bool = False) -> Iterator[DataElement]:
    for element in _ordered_elements(ds):
        tag = int(element.tag)
        if tag in (PUBLIC_B, PUBLIC_VECTOR, DIRECTIONALITY, POSITION):
            yield element
        elif (vendor == "Bruker" and tag == BXX) or (vendor == "Philips" and tag in (PRIVATE_B, *PRIVATE_AXES)):
            yield element
        elif vendor == "GE" and tag in (GE_B, *GE_AXES):
            yield element
        elif vendor == "Siemens" and tag in (SIEMENS_B, SIEMENS_VECTOR):
            yield element
        elif tag in (DIFFUSION_GROUP, DIRECTION_GROUP, MATRIX_GROUP) or (
            xa_frames and tag in (0x52009229, 0x52009230, 0x00209113)
        ):
            # readDICOMx explicitly identifies the direction sequence after
            # its isSQ lookup. Only the B-matrix sequence lacks that fallback.
            if implicit and tag == MATRIX_GROUP and not element.is_undefined_length:
                continue
            for item in element.value:
                yield from callbacks(item, implicit, vendor, xa_frames)


def _floats(element: DataElement, endian: str, fmt: str, count: int):
    raw = element_bytes(element, endian)
    stride = len(raw) // count
    if stride < struct.calcsize(fmt):
        return [np.float32(0)] * count
    return [np.float32(struct.unpack_from(endian + fmt, raw, i * stride)[0]) for i in range(count)]


@dataclass
class DiffusionRecords:
    vectors: list[list[np.float32]] = field(default_factory=list)
    positions: list[list[np.float32]] = field(default_factory=list)
    last_b: np.float32 = np.float32(-1)
    missing_vector: bool = False
    public_vector: bool = False
    retained_b: np.float32 | None = None
    retained_xyz: list[np.float32] | None = None

    @property
    def gradient(self) -> list[np.float32]:
        # EOF fallback: B0Philips can supply a b value without a gradient.
        values = self.vectors[-1] if self.vectors else [max(self.last_b, np.float32(0)), *([np.float32(0)] * 3)]
        b = self.retained_b if self.retained_b is not None else values[0]
        xyz = self.retained_xyz if self.retained_xyz is not None else values[1:]
        return [b, *xyz]


def collect(ds: Dataset, *, vendor: str, xa_frames: bool = False) -> DiffusionRecords:
    prepared = getattr(ds, "_dcm2niix_diffusion_records", None)
    if prepared is not None:
        return prepared
    syntax = str(getattr(ds, "file_meta", Dataset()).get("TransferSyntaxUID", ""))
    endian = ">" if syntax == "1.2.840.10008.1.2.2" else "<"
    b = last_b = np.float32(-1)
    xyz = [np.float32(2)] * 3
    xx = math.nan
    result = DiffusionRecords()
    at_position = nondirectional = has_matrix = has_vector = False
    for el in callbacks(ds, syntax == "1.2.840.10008.1.2", vendor, xa_frames):
        tag = int(el.tag)
        if tag == POSITION:
            point = [np.float32(v) for v in el.value]
            at_position = not result.positions or not any(
                abs(a - b0) > np.finfo(np.float32).eps for a, b0 in zip(point, result.positions[0])
            )
            result.positions.append(point)
        elif tag in (PUBLIC_B, PRIVATE_B):
            b = last_b = _floats(el, endian, "d" if tag == PUBLIC_B else "f", 1)[0]
        elif tag == DIRECTIONALITY:
            nondirectional = not element_bytes(el, endian).startswith((b"DIRECTIONAL", b"BMATRIX"))
            if nondirectional:
                xyz = [np.float32(0)] * 3
        elif tag == PUBLIC_VECTOR:
            has_vector = True
            if not nondirectional:
                xyz = _floats(el, endian, "d", 3)
        elif tag == BXX:
            has_matrix = True
            raw = element_bytes(el, endian)
            xx = struct.unpack_from(endian + "d", raw)[0] if len(raw) >= 8 else 0
        elif tag in (GE_B, SIEMENS_B):
            prefix = re.match(rb"\s*([+-]?\d+)", element_bytes(el, endian))
            integer = int(prefix[1]) if prefix else 0
            if tag == GE_B:
                integer -= math.trunc(integer / 1000000000) * 1000000000
                # GE also sets CSA.dtiV[0] when the collector is waiting.
                result.retained_b = np.float32(integer)
            b = last_b = np.float32(integer)
        elif tag == SIEMENS_VECTOR:
            # This switch arm writes the descriptor directly as three doubles
            # cast to float. It does not call _update_tvd.
            result.retained_xyz = _floats(el, endian, "d", 3)
            continue
        elif tag in GE_AXES:
            xyz[GE_AXES.index(tag)] = np.float32(decimal_prefix(element_bytes(el, endian)))
        else:
            xyz[PRIVATE_AXES.index(tag)] = _floats(el, endian, "f", 1)[0]
        if not all(np.isfinite(x) for x in xyz):
            raise UnsupportedInputError("nonfinite classic diffusion encoding")
        # _update_tvd's b >= 0 predicate leaves a NaN or negative value pending.
        if not (at_position and b >= 0):
            continue
        if any(value > 1.5 for value in xyz):
            if b >= 100 or math.isnan(xx):
                continue
            xyz = [np.float32(0)] * 3
        if not np.isfinite(b):
            raise UnsupportedInputError("nonfinite classic diffusion encoding")
        result.vectors.append([b, *xyz])
        result.retained_b = None
        result.retained_xyz = None
        # Native clear_volume rearms the collector after a complete observation.
        b, xx, at_position, nondirectional = np.float32(-1), math.nan, False, False
        xyz = [np.float32(2)] * 3
    if not np.isfinite(last_b):
        raise UnsupportedInputError("nonfinite classic diffusion encoding")
    result.last_b = last_b
    result.missing_vector = has_matrix and not has_vector
    result.public_vector = has_vector
    return result
