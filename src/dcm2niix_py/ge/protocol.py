"""GE private protocol block and pulse names from pinned dcm2niix.

Sources: console/nii_dicom.cpp::readDICOMv and
console/nii_dicom_batch.cpp::geProtocolBlock, reportProtocolBlockGE at commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt. Python zlib replaces raw miniz inflation;
source byte framing, key parsing and unchecked gzip CRC behavior are retained.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np
from pydicom.dataset import Dataset

from ..dicom.numeric import int_value
from ..exceptions import UnsupportedInputError
from ..siemens.ascii import CSAAscii
from ..siemens.private import private_text

PROTOCOL_TAG = 0x0025101B
PARSED_TAGS = {PROTOCOL_TAG, 0x0019109C, 0x0019109E, 0x0043107C, 0x0043102F}
XML_WARNING = "New XML-based GE Protocol Block is not yet supported: please report issue on dcm2niix Github page"


@dataclass(frozen=True)
class GEProtocol:
    length: int = 0
    decoded: bool = False
    slice_order: int = -1
    view_order: int = 0
    multiband: int = 0
    slices: int = 0
    group_delay: float = 0
    options: str = ""
    sequence: str = ""
    xml: bool = False


def read_protocol(ds: Dataset) -> GEProtocol:
    if PROTOCOL_TAG not in ds:
        return GEProtocol()
    raw = ds[PROTOCOL_TAG].value
    if not isinstance(raw, bytes) or len(raw) < 2:
        raise UnsupportedInputError("GE protocol block requires its binary length prefix")
    length = int_value(ds, PROTOCOL_TAG)
    failed = GEProtocol(length=length)
    if length < 20:
        return failed
    if length > len(raw) - 4:
        raise UnsupportedInputError("GE protocol block length extends beyond its DICOM value")
    compressed = raw[4:4 + length]
    if compressed[:3] != b"\x1f\x8b\x08":
        return failed
    position = 10
    for flag in (8, 16):
        if compressed[3] & flag:
            end = compressed.find(b"\0", position)
            if end < 0:
                return failed
            position = end + 1
    size = struct.unpack_from("<I", compressed, length - 4)[0]
    try:
        decoder = zlib.decompressobj(-15)
        payload = decoder.decompress(compressed[position:-8], size + 1)
        if not decoder.eof or len(payload) > size:
            return failed
    except zlib.error:
        return failed
    if len(payload) != size or len(payload) < 2:
        raise UnsupportedInputError("GE protocol declared size leaves source allocation bytes undefined")
    fields = CSAAscii(payload, True)
    options = fields.string("IOPT")
    sequence = fields.string("PSEQ")
    if len(sequence) > 65 or len(options) > 2999:
        raise UnsupportedInputError("GE protocol string exceeds its source destination buffer")
    delay = fields.number("DELACQNOAV")
    if "MPh" in options:
        if fields.string("DELACQ") == "Minimum":
            delay = 0
        if "MPhVar" in options:
            delay = -1
    return GEProtocol(length, True, fields.integer("\nSLICEORDER", -1), fields.integer("VIEWORDER"),
                      fields.integer("MBACCEL"), fields.integer("NOSLC"), delay, options,
                      sequence, payload.startswith(b"<?"))


def pulse_name(ds: Dataset) -> str:
    return private_text(ds, 0x0019109C) if 0x0019109C in ds else str(ds.get("PulseSequenceName", ""))


def internal_name(ds: Dataset) -> str:
    return private_text(ds, 0x0019109E)


def epi_version(ds: Dataset) -> int:
    pulse = pulse_name(ds) if 0x0019109C in ds else ""
    version = 3 if "epi_pepolar" in pulse else 2 if "epi2" in pulse else 1 if "epiRT" in pulse else 0 if "epi" in pulse else -1
    internal = internal_name(ds)
    if internal == "EPI" and version < 3 and version != 1:
        version = 0
    if 0x0043107C in ds:
        version = 1
    return version


def private_delay(ds: Dataset) -> float:
    if 0x0043107C not in ds:
        return 0
    value = ds[0x0043107C].value
    if isinstance(value, bytes):
        if len(value) != 4:
            raise UnsupportedInputError("GE group delay must contain one float32")
        endian = ">" if str(ds.file_meta.TransferSyntaxUID) == "1.2.840.10008.1.2.2" else "<"
        value = struct.unpack(endian + "f", value)[0]
    return float(np.float32(float(np.float32(value)) * 1000.0))


def repetition_time(ds: Dataset) -> float:
    """readDICOMv's post-parse GE sample rate, before protocol-derived updates."""
    tr = np.float32(ds.get("RepetitionTime", 0))
    delay = private_delay(ds)
    return float(np.float32(tr + np.float32(delay))) if delay > 0 else float(tr)


def procedure_description(ds: Dataset, original: str) -> str:
    protocol = read_protocol(ds)
    if len(original) > 65 and protocol.length >= 19:
        raise UnsupportedInputError("GE procedure description subtraction underflows the source append bound")
    return original + protocol.sequence[:max(0, 65 - len(original))]


def validate_ge(ds: Dataset) -> None:
    from .diffusion import validate_diffusion
    from .private import validate_private

    validate_private(ds)
    validate_diffusion(ds)
    read_protocol(ds)
    pulse = pulse_name(ds)
    from .fieldmap import is_ge_classic

    if (epi_version(ds) >= 3
            or any(part in pulse.lower() for part in ("asl", "loopingstar", "tof"))
            or ("b0map" in pulse.lower() and not is_ge_classic(ds))):
        raise UnsupportedInputError("GE research, diffusion, perfusion or direct fieldmap sequence is not yet implemented")
    if not np.isfinite(private_delay(ds)):
        raise UnsupportedInputError("nonfinite GE group delay is not supported")
