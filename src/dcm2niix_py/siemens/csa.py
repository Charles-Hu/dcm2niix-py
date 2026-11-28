"""Pinned Siemens CSA2 image-header reader and slice-time interpretation.

Ports console/nii_dicom.cpp::readCSAImageHeader, csaMultiFloat, csaICEdims,
checkSliceTimes at 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt. Malformed lengths and unsupported CSA1 fail
explicitly instead of reproducing undefined reads. CSA series ASCII and
ImageHistory's source undefined-memory branch are not implemented here.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field

import numpy as np
from pydicom.dataset import Dataset

from ..exceptions import UnsupportedInputError

F32 = np.float32
CSA_IMAGE = 0x00291010
_NUMBER = re.compile(r"^[\t\n\r ]*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")


@dataclass
class CSAState:
    mosaic_slices: int = 0
    slice_normal: tuple[float, float, float] = (0, 0, 1)
    slice_times: tuple[float, ...] = ()
    slice_order: int = 0
    slice_start: int = 0
    slice_end: int = 0
    multiband: int = 1
    protocol_slice_number: int = 0
    phase_positive: int = -1
    bandwidth_per_pixel_phase: float = 0
    slice_measurement_duration: float = 0
    table_position: tuple[float, float, float] | None = None
    coil_number: int = -1
    b_value: float | None = None
    diffusion_vector: tuple[float, float, float] = (0, 0, 0)
    negative_slice_times: bool = False
    warnings: list[str] = field(default_factory=list)


def _float(item: bytes) -> float:
    text = item.split(b"\0", 1)[0].decode("ascii")
    match = _NUMBER.match(text)
    value = float(match[1]) if match else 0.0
    result = float(F32(value))
    if not math.isfinite(result):
        raise UnsupportedInputError("nonfinite Siemens CSA numeric item")
    return result


def _round(value: float) -> int:
    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


def check_slice_times(state: CSAState, is_3d: bool = False) -> None:
    if is_3d or not state.slice_times:
        return
    times = list(state.slice_times)
    minimum = min(times)
    if minimum < 0:
        state.negative_slice_times = True
        times = [float(F32(F32(t) - F32(minimum))) for t in times]
        state.slice_times = tuple(times)
    first = times[0]
    state.multiband = sum(int(t == first) for t in times)
    zeros = sum(int(t == 0) for t in times)
    min_index = times.index(min(times))
    max_index = times.index(max(times))
    state.slice_start, state.slice_end = min_index, max_index
    if zeros < 2:
        if min_index == 1:
            state.slice_order = 5
        elif min_index == len(times) - 2:
            state.slice_order = 6
        elif min_index == 0 and times[1] < times[2]:
            state.slice_order = 1
        elif min_index == 0 and times[1] > times[2]:
            state.slice_order = 3
        elif min_index == len(times) - 1 and times[-3] > times[-2]:
            state.slice_order = 2
        elif min_index == len(times) - 1 and times[-3] < times[-2]:
            state.slice_order = 4
        else:
            state.warnings.append("Unable to determine slice order from CSA tag MosaicRefAcqTimes")
    if state.slice_order != 0 and 1 < zeros < len(times):
        state.slice_order = 0


def parse_csa(payload: bytes, *, is_3d: bool = False, initial: CSAState | None = None) -> CSAState:
    if len(payload) < 36 or payload[:4] != b"SV10":
        raise UnsupportedInputError("only Siemens CSA2 SV10 image headers are implemented")
    tags, sentinel = struct.unpack_from("<II", payload, 8)
    if not 1 <= tags <= 128 or sentinel & 255 != 77:
        raise UnsupportedInputError("corrupt Siemens CSA2 tag count or sentinel")
    position = 16
    state = initial if initial is not None else CSAState()
    for _ in range(tags):
        if position + 84 > len(payload):
            raise UnsupportedInputError("truncated Siemens CSA2 tag header")
        name, _, _, _, count, _ = struct.unpack_from("<64si4siii", payload, position)
        name = name.split(b"\0", 1)[0].decode("ascii")
        position += 84
        if count < 0 or count > 4096:
            raise UnsupportedInputError("unsupported Siemens CSA2 item count")
        items = []
        for _ in range(count):
            if position + 16 > len(payload):
                raise UnsupportedInputError("truncated Siemens CSA2 item header")
            length = struct.unpack_from("<i", payload, position + 4)[0]
            position += 16
            if length < 0 or position + length > len(payload):
                raise UnsupportedInputError("invalid Siemens CSA2 item length")
            # csaIsPhaseMap copies four bytes, including the padding of a
            # three-byte item. With four allocated bytes a mismatch is defined.
            if name == "ImageHistory" and length and (
                length < 3 or payload[position:position + 4] == b"CC:C"
            ):
                raise UnsupportedInputError("Siemens CSA ImageHistory phase-map comparison has undefined source reads")
            items.append(payload[position:position + length])
            position += ((length + 3) // 4) * 4
            if position > len(payload):
                raise UnsupportedInputError("truncated Siemens CSA2 item padding")
        if not items:
            continue
        if name == "ImageHistory":
            continue
        if name == "ICE_Dims":
            text = items[0].split(b"\0", 1)[0].decode("ascii")
            if text and text[0].isdigit():
                match = re.match(r"\d+", text)
                assert match is not None
                state.coil_number = int(match[0])
            continue
        if name == "NumberOfImagesInMosaic":
            state.mosaic_slices = _round(_float(items[0]))
        elif name == "B_value":
            state.b_value = _float(items[0])
            if state.b_value < 0:
                state.warnings.append(f"(Corrupt) CSA reports negative b-value! {state.b_value:g}")
                state.b_value = 0.0
        elif name == "DiffusionGradientDirection" and count > 2:
            state.diffusion_vector = tuple(_float(v) for v in items[:3])  # type: ignore[assignment]
        elif name == "SliceNormalVector" and count > 2:
            state.slice_normal = tuple(_float(v) for v in items[:3])  # type: ignore[assignment]
        elif name == "SliceMeasurementDuration":
            if count < 3:
                raise UnsupportedInputError("short Siemens CSA duration invokes an undefined upstream read")
            state.slice_measurement_duration = _float(items[0])
        elif name == "BandwidthPerPixelPhaseEncode":
            if count < 3:
                raise UnsupportedInputError("short Siemens CSA bandwidth invokes an undefined upstream read")
            state.bandwidth_per_pixel_phase = _float(items[0])
        elif name == "ImaRelTablePosition":
            if count < 3:
                raise UnsupportedInputError("short Siemens CSA table position")
            state.table_position = (_float(items[0]), _float(items[1]), -_float(items[2]))
        elif name == "MosaicRefAcqTimes" and count > 3:
            last = max((i + 1 for i, item in enumerate(items) if item), default=0)
            if last > 1024 or any(not item for item in items[:last]):
                raise UnsupportedInputError("sparse or excessive Siemens CSA slice times are unported")
            state.slice_times = tuple(_float(item) for item in items[:last])
            state.negative_slice_times = False  # new CSA timing resets the source sentinel array
            check_slice_times(state, is_3d)
        elif name == "ProtocolSliceNumber":
            state.protocol_slice_number = _round(_float(items[0]))
        elif name == "PhaseEncodingDirectionPositive":
            state.phase_positive = _round(_float(items[0]))
    if state.protocol_slice_number > 1:
        state.slice_order = 0
    return state


def read_csa(ds: Dataset) -> CSAState | None:
    if CSA_IMAGE not in ds:
        return None
    value = ds[CSA_IMAGE].value
    if not isinstance(value, bytes):
        raise UnsupportedInputError("Siemens CSA image header must contain binary data")
    is_3d = str(ds.get("MRAcquisitionType", "")) == "3D"
    initial = CSAState()
    from .private import pat_factors, private_number, private_vector
    if 0x0019100C in ds:
        initial.b_value = float(F32(private_number(ds, 0x0019100C)))
    if 0x0019100E in ds:
        vector = private_vector(ds, 0x0019100E)
        if len(vector) != 3:
            raise UnsupportedInputError("Siemens private diffusion direction requires three values")
        initial.diffusion_vector = tuple(float(F32(v)) for v in vector)  # type: ignore[assignment]
    if 0x00191014 in ds:
        position = private_vector(ds, 0x00191014)
        if len(position) != 3:
            raise UnsupportedInputError("Siemens private table position requires three values")
        initial.table_position = (float(F32(position[0])), float(F32(position[1])), -float(F32(position[2])))
    if 0x00191029 in ds:
        times = private_vector(ds, 0x00191029)
        if 0 < len(times) <= 1024:
            initial.mosaic_slices = len(times)
            initial.slice_times = tuple(float(F32(t)) for t in times)
            check_slice_times(initial, is_3d)
    state = parse_csa(value, is_3d=is_3d, initial=initial)
    if state.mosaic_slices < 1 and 0x0019100A in ds:
        from ..dicom.numeric import int_value

        count = int_value(ds, 0x0019100A)
        if count > 1:
            state.mosaic_slices = count
    state.multiband = max(state.multiband, pat_factors(ds)[1])
    # readDICOMv post-processing: Siemens Trio 2004A's impossible b-vector
    # marks b=0 even when a positive B_value was present in the CSA tag.
    if all(v < -1 for v in state.diffusion_vector):
        state.b_value = 0.0
    return state
