"""Scoped Siemens CSA series ASCII parsing and acquisition metadata.

Ports console/nii_dicom_batch.cpp::phoenixOffsetCSASeriesHeader, readKey,
readKeyN1, readKeyFloat, readKeyFloatNan, readKeyStrLen, siemensCsaAscii,
rescueProtocolName and nii_SaveBIDSX at 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt. Byte searching uses Python's implementation;
the bundled upstream platform-specific memmem implementation is not ported.
"""

from __future__ import annotations

import math
import re
import struct
import sys
from dataclasses import dataclass

import numpy as np
from pydicom.dataset import Dataset

from ..exceptions import UnsupportedInputError

CSA_SERIES = 0x00291020


def find_key(payload: bytes, key: bytes) -> int:
    """Return the byte offset using the upstream platform's memmem semantics."""
    if not key and (sys.platform in ("darwin", "win32") or sys.platform.startswith("sunos")):
        return -1
    return payload.find(key)


def phoenix_offset(payload: bytes) -> int:
    """Return source start-of-item offset, preserving the non-SV10 return 1."""
    if len(payload) < 36:
        return 0
    if payload[:4] != b"SV10":
        return 1
    count = struct.unpack_from("<I", payload, 8)[0]
    if payload[12] != 77 or count < 1:
        return 0
    position = 16
    for _ in range(count):
        if position + 84 > len(payload):
            raise UnsupportedInputError("truncated Siemens CSA series tag")
        name, _, _, _, items, _ = struct.unpack_from("<64si4siii", payload, position)
        position += 84
        if items < 0 or items > 128:
            raise UnsupportedInputError("unsupported Siemens CSA series item count")
        if name.split(b"\0", 1)[0] == b"MrPhoenixProtocol":
            return position
        for _ in range(items):
            if position + 16 > len(payload):
                raise UnsupportedInputError("truncated Siemens CSA series item")
            length = struct.unpack_from("<i", payload, position + 4)[0]
            if length < 0:
                raise UnsupportedInputError("negative Siemens CSA series item length")
            position += 16 + ((length + 3) // 4) * 4
            if position > len(payload):
                raise UnsupportedInputError("truncated Siemens CSA series value")
    return 0


@dataclass(frozen=True)
class CSAAscii:
    body: bytes
    has_begin: bool

    def tail(self, key: str) -> bytes | None:
        position = find_key(self.body, key.encode("ascii"))
        if position < 0:
            return None
        start = position + len(key)
        end = self.body.find(b"\n", start)
        if end < 0:
            raise UnsupportedInputError("unterminated Siemens ASCII key line")
        return self.body[start:end]

    def integer(self, key: str, missing: int = 0) -> int:
        tail = self.tail(key)
        if tail is None:
            return missing
        # readKey concatenates every decimal digit: it does not parse a number
        # or hexadecimal value, and ignores sign and punctuation.
        digits = bytes(value for value in tail if 48 <= value <= 57)
        value = int(digits or b"0")
        if value > 2147483647:
            raise UnsupportedInputError("Siemens ASCII integer overflow has no portable C result")
        return value

    def number(self, key: str, missing: float = 0) -> float:
        tail = self.tail(key)
        if tail is None:
            return missing
        filtered = bytes(value for value in tail if 48 <= value <= 57 or value in (45, 46))
        if not filtered:
            return missing
        if len(filtered) >= 64:
            raise UnsupportedInputError("oversized Siemens ASCII numeric value")
        match = re.match(rb"-?(?:\d+(?:\.\d*)?|\.\d+)", filtered)
        value = float(np.float32(float(match[0]) if match else 0))
        if not math.isfinite(value):
            raise UnsupportedInputError("nonfinite Siemens ASCII numeric value")
        return value

    def string(self, key: str) -> str:
        tail = self.tail(key)
        if tail is None:
            return ""
        quoted = False
        output = bytearray()
        for value in tail:
            if quoted and value != 34:
                output.append(value)
            if value == 34:
                if output:
                    break
                quoted = True
        if len(output) >= 1024 or any(value < 32 or value > 126 for value in output):
            raise UnsupportedInputError("Siemens ASCII strings require bounded printable ASCII")
        return output.decode("ascii")


def parse_ascii(payload: bytes) -> CSAAscii:
    start = phoenix_offset(payload)
    trimmed = payload[start:] if 0 < start < len(payload) else payload
    begin = find_key(trimmed, b"### ASCCONV BEGIN")
    if begin < 0:
        return CSAAscii(b"", False)
    trimmed = trimmed[begin:]
    end = find_key(trimmed, b"### ASCCONV END")
    if end >= 0:
        trimmed = trimmed[:end]
    return CSAAscii(trimmed, True)


def read_ascii(ds: Dataset) -> CSAAscii | None:
    if CSA_SERIES not in ds:
        return getattr(ds, "_dcm2niix_xa_ascii", None)
    value = ds[CSA_SERIES].value
    if not isinstance(value, bytes):
        raise UnsupportedInputError("Siemens CSA series header must be binary")
    return parse_ascii(value)


def rescue_protocol_name(ds: Dataset) -> None:
    """saveDcm2NiiCore rescues only the first instance after grouping."""
    from ..dicom.reader import manufacturer, protocol_name

    if manufacturer(ds) == "Siemens" and not protocol_name(ds):
        state = read_ascii(ds)
        if state is not None:
            ds._dcm2niix_rescued_protocol_name = state.string("tProtocolName")[:65]


def validate_ascii(ds: Dataset, state: CSAAscii) -> None:
    """Guard branches beyond standard single-contrast acquisition metadata."""
    from .structural import is_b1map, is_structural

    structural = is_structural(ds)
    b1map = is_b1map(ds)
    from .asl import sequence as asl_sequence

    details = state.string("tSequenceFileName").lower()
    if any(word in details for word in ("asl", "fairest", "fwf", "b1map", "mp2rage",
                                       "wip925", "trufi", "ep_seg_fid", "tof", "scout")
           if not (structural and word in ("mp2rage", "wip925"))
           and not (word in ("asl", "fairest") and asl_sequence(state))
           and not (b1map and word == "b1map")):
        raise UnsupportedInputError("Siemens CSA pulse sequence requires unported metadata branches")
    if not structural and state.integer("lInvContrasts") > 1:
        raise UnsupportedInputError("Siemens CSA multiple inversion contrasts are unported")
    if not structural and state.number("alTI[1]") > 0 and state.integer("lInvContrasts") != 1:
        raise UnsupportedInputError("Siemens CSA dual inversion times are unported")


def metadata_warnings(slices: list[Dataset] | tuple[Dataset, ...]) -> list[str]:
    """nii_SaveBIDSX's local-copy reverse-numbering warning.

    The source assigns protocolSliceNumber1 on a by-value TDICOMdata after
    sliceTimingCore and never uses that assignment for image/timing geometry.
    Reproduce the diagnostic without changing stored voxels or times.
    """
    from .csa import read_csa
    from .timing import corrected_csa

    ds = slices[0]
    state = read_ascii(ds)
    image = read_csa(ds)
    if state is None or image is None or image.mosaic_slices < 2:
        return []
    if state.integer("sSliceArray.ucImageNumb") <= 0:
        return []
    current, _ = corrected_csa(slices)
    assert current is not None
    times = list(current.slice_times)
    if not times and current.multiband <= 1:
        times = rescue_slice_times(state, current.mosaic_slices, float(ds.get("RepetitionTime", 0) or 0))
    # reverseSliceTiming clears the flag before the all-equal timing test.
    cleared = (bool(times) and times[0] >= 0 and current.mosaic_slices <= 1023
               and str(ds.get("MRAcquisitionType", "")) != "3D")
    if current.protocol_slice_number < 2 or cleared:
        return ["Assuming mosaics saved in reverse order due to 'sSliceArray.ucImageNumb'"]
    return []


def acquisition_metadata(state: CSAAscii, *, diffusion: bool, mt_known: bool) -> dict:
    """nii_SaveBIDSX's standard CSA acquisition section, in source order."""
    values: dict = {}
    def positive(name: str, value: float) -> None:
        if value > 0:
            values[name] = value

    averages = state.number("dAveragesDouble")
    if averages > 1:
        values["AveragesDouble"] = averages
    partial = state.integer("sKSpace.ucPhasePartialFourier")
    if partial > 0:
        values["PartialFourier"] = {1: .5, 2: .625, 4: .75, 8: .875}.get(partial, 1.0)
    if state.integer("sKSpace.uc2DInterpolation") > 0:
        values["Interpolation2D"] = 1
    positive("BaseResolution", state.integer("sKSpace.lBaseResolution"))
    shims = []
    for axis in "XYZ":
        value = state.number(f"sGRADSPEC.asGPAData[0].lOffset{axis}")
        shims.append(value or state.number(f"sGRADSPEC.lOffset{axis}"))
    shims.extend(state.number(f"sGRADSPEC.alShimCurrent[{i}]") for i in range(5))
    if shims[0] != 0:
        values["ShimSetting"] = shims
    scheme = state.integer("sDiffusion.dsScheme")
    if scheme == 0:
        scheme = state.integer("ucReadOutMode")
        if 1 <= scheme <= 2:
            scheme = 3 - scheme
    if diffusion and scheme in (1, 2):
        values["DiffusionScheme"] = "Bipolar" if scheme == 1 else "Monopolar"
    positive("DelayTime", state.number("lDelayTimeInTR") / 1000000.0)
    positive("TxRefAmp", state.number("sTXSPEC.asNucleusInfo[0].flReferenceAmplitude"))
    positive("PhaseResolution", state.number("sKSpace.dPhaseResolution"))
    positive("PhaseOversampling", state.number("sKSpace.dPhaseOversamplingForDialog"))
    positive("VendorReportedEchoSpacing", state.integer("sFastImaging.lEchoSpacing") / 1000000.0)
    for name, key in (("ReceiveCoilName", "sCoilElementID.tCoilID"),
                      ("ReceiveCoilActiveElements", "sCoilSelectMeas.sCoilStringForConversion"),
                      ("PulseSequenceDetails", "tSequenceFileName"),
                      ("WipMemBlock", "sWipMemBlock.tFree")):
        text = state.string(key)
        if text:
            values[name] = text
    positive("RefLinesPE", state.integer("sPat.lRefLinesPE"))
    combine = state.integer("ucCoilCombineMode", -1)
    if combine in (1, 2):
        values["CoilCombinationMethod"] = "Sum of Squares" if combine == 1 else "Adaptive Combine"
    if not mt_known and state.integer("sPrepPulses.ucMTC", -1) == 1:
        values["CSAMTState"] = True
    consistency = (state.string("sProtConsistencyInfo.tMeasuredBaselineString")
                   or state.string("sProtConsistencyInfo.tBaselineString"))
    if not consistency:
        version = state.integer("sProtConsistencyInfo.ulConvFromVersion")
        if version > 0:
            consistency = str(version)[:15]
    if consistency:
        values["ConsistencyInfo"] = consistency
    acceleration = state.integer("sPat.lAccelFactPE")
    mode = state.integer("sPat.ucPATMode", -1)
    if acceleration > 0 and mode in (1, 2):
        values["MatrixCoilMode"] = "SENSE" if mode == 1 else "GRAPPA"
    return values


def rescue_slice_times(state: CSAAscii, count: int, repetition_time: float) -> list[float]:
    """rescueSliceTimingSiemens's missing-time, non-multiband branch."""
    mode = state.integer("sSliceArray.ucMode", -1)
    if count < 2 or mode not in (1, 2, 4):
        return []
    tr = np.float32(float(np.float32(repetition_time)) / 1000.0)
    delay = np.float32(state.number("lDelayTimeInTR") / 1000000.0)
    acquisition = np.float32(tr - delay)
    times = [float(np.float32(float(np.float32(np.float32(i) * acquisition) / np.float32(count))
                             * 1000.0)) for i in range(count)]
    if mode == 2:
        times.reverse()
    elif mode == 4:
        odd, even = 0, (count + 1) // 2
        if count % 2 == 0:
            odd, even = even, 0
        ordered = []
        for i in range(count):
            if i % 2 == 0:
                ordered.append(times[odd])
                odd += 1
            else:
                ordered.append(times[even])
                even += 1
        times = ordered
    return times
