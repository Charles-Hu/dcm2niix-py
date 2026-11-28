"""Scalar GE software versions and EPI timing from pinned dcm2niix.

Ports console/nii_dicom_batch.cpp::readSoftwareVersionsGE, sliceTimeGE,
sliceTimingGE, reportProtocolBlockGE, sliceTimingCore at commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt. Diffusion cycling/research branches are guarded.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

from ..exceptions import UnsupportedInputError
from .private import decimal_value, multiband
from .protocol import (
    XML_WARNING,
    epi_version,
    internal_name,
    private_delay,
    read_protocol,
    repetition_time,
)

F32 = np.float32


def software_version(text: str) -> tuple[float, bool]:
    start = 0
    for marker in ("SIGNA_LX1", "MR Software release"):
        if marker in text:
            start = text.index(marker) + len(marker) + 1
            break
    else:
        start = text.rfind("\\") + 1
    version = text[start:start + 11]
    major = minor = release = 0
    match = re.match(r"..\s*([+-]?\d+)", version)
    if match:
        major = int(match[1])
        following = version[match.end():]
        match = re.match(r"\.\s*([+-]?\d+)", following)
        if match:
            minor = int(match[1])
            following = following[match.end():]
            match = re.match(r"_(..)(\s*[+-]?\d+)?", following)
            if match and match[1] != "EA" and match[2]:
                release = int(match[2])
    number = float(F32(F32(major) + F32(F32(0.1) * F32(minor))))
    return number, number >= 27.1 or (major == 27 and release >= 3)


def slice_times(spatial: int, mb: int, tr: float, interleaved: bool,
                version: float, modern: bool, delay: float) -> tuple[list[float], list[str]]:
    excitations = math.ceil(float(F32(F32(spatial) / F32(mb))))
    if mb > 1 and version < 26:
        return [], ["Unable to determine slice times for early GE HyperBand."]
    if mb > 1 and not modern and excitations % 2 == 0:
        excitations += 1
    step = F32(F32(F32(tr) - F32(delay)) / F32(excitations))
    times = []
    for i in range(excitations):
        index = i
        if interleaved:
            index = i // 2 if i % 2 == 0 else (excitations - 1) // 2 + (i + 1) // 2
        times.append(float(F32(F32(index) * step)))
    if mb > 1 and modern and interleaved and excitations > 2 and excitations % 2 == 0:
        times[-1], times[-3] = times[-3], times[-1]
    return [times[i % excitations] for i in range(spatial)], []


@dataclass
class GETiming:
    tr: float
    times: list[float] = field(default_factory=list)
    multiband: int = 0
    warnings: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)


def acquisition_timing(ds: Dataset, spatial: int, volumes: int, flip_z: bool = False, *,
                       cycling_override: int = -1, timer_slices: Sequence[Dataset] = ()) -> GETiming:
    result = GETiming(repetition_time(ds))
    result.multiband = multiband(ds)
    protocol = read_protocol(ds)
    if protocol.length < 19:
        result.warnings.append("Missing GE protocol data block (0025,101B)")
    elif protocol.xml:
        result.warnings.append(XML_WARNING)
    if spatial < 2 or volumes < 2 or str(ds.get("MRAcquisitionType", "")) == "3D":
        return result
    if spatial > 1023:
        raise UnsupportedInputError("GE slice timing beyond the source timing array is not supported")
    if protocol.length < 10:
        result.warnings.append("Unable to determine GE Slice timing, no Protocol Data Block GE (0025,101B): "
                               + str(ds.filename))
        return result
    raw_version = ds.get("SoftwareVersions", "")
    version_text = "\\".join(str(v) for v in raw_version) if isinstance(raw_version, (MultiValue, list, tuple)) else str(raw_version)
    if len(version_text) < 10:
        result.warnings.append("Unable to determine GE Slice timing, invalid SoftwareVersions (0018,1020): "
                               + str(ds.filename))
        return result
    version, modern = software_version(version_text)
    max_echo = decimal_value(ds, 0x001910A9)
    max_echo_int = math.floor(max_echo + 0.5) if max_echo >= 0 else math.ceil(max_echo - 0.5)
    if max_echo_int > 0 and internal_name(ds) != "EPI2":
        result.warnings.append(f"GE sequence with {max_echo_int} echoes. See issue 359")
    if protocol.length < 19:
        return result
    if not protocol.decoded:
        result.warnings.append("Unable to estimate slice times: issue decoding GE protocol block.")
        return result
    if protocol.xml:
        result.warnings.append(XML_WARNING)
    if protocol.slices != spatial:
        result.warnings.append(f"Missing DICOMs, number of slices estimated ({spatial}) differs from Protocol Block (0025,101B) report ({protocol.slices}).")
    result.multiband = max(result.multiband, 1, protocol.multiband)
    delay = float(F32(protocol.group_delay * 1000.0))
    stored_delay = private_delay(ds)
    interleaved = True
    if epi_version(ds) == 1 or "FMRI" in protocol.options:
        interleaved = protocol.slice_order != 0
        if abs(float(F32(F32(delay) - F32(stored_delay)))) > 0.0001:
            result.warnings.append("With epiRT (i.e. FMRI option), Group delay reported in private tag "
                                   f"(0043,107C = {stored_delay:g}) and Protocol Block (0025,101B = {delay:g}) differ.")
    elif epi_version(ds) == 0 or "MPh" in protocol.options:
        if delay > 0:
            result.tr = float(F32(F32(result.tr) + F32(delay)))
            stored_delay = delay
        if delay < -0.5:
            result.warnings.append("SliceTiming Unsupported: GE Multi-Phase EPI with Variable Delays")
            return result
    elif epi_version(ds) == 2 or internal_name(ds) == "EPI2" or "DIFF" in protocol.options:
        from .diffusion import cycling

        mode, _ = cycling(ds)
        if cycling_override >= 0:
            mode = cycling_override
        if mode in (0, 100):
            modern = False
        else:
            result.warnings.append({1: "Unable to compute slice times for GE Diffusion:Cycling",
                                    2: "Unable to compute slice times for GE Diffusion:2TR-Cycling",
                                    3: "Unable to compute slice times for GE Diffusion:3TR-Cyclin"}[mode])
            return result
    else:
        result.warnings.append("Unable to compute slice times for this GE dataset")
        return result
    result.times, messages = slice_times(spatial, result.multiband, result.tr, interleaved, version, modern, stored_delay)
    result.warnings.extend(messages)
    if timer_slices and len(result.times) == spatial:
        result.messages.extend(compare_rtia(timer_slices, spatial, result.times))
    if flip_z:
        result.times.reverse()
    if result.times and all(abs(float(F32(F32(t) - F32(result.times[0])))) <= 0.0001 for t in result.times):
        result.times = []
    return result


def compare_rtia(slices: Sequence[Dataset], spatial: int, calculated: Sequence[float]) -> list[str]:
    """sliceTimingGE_Testx0021x105E reads RTIA seconds from the second volume."""
    tag = 0x0021105E
    if decimal_value(slices[0], tag, -1) <= 0:
        return ["DICOM images do not report RTIA timer(0021,105E)"]
    seconds = [F32(decimal_value(ds, tag, -1)) for ds in slices[spatial:spatial * 2]]
    if len(seconds) != spatial or min(seconds) < 0:
        return []
    start = min(seconds)
    measured = [F32((value - start) * 1000.0) for value in seconds]
    error = max(abs(F32(a) - b) for a, b in zip(calculated, measured, strict=True))
    messages = [f"Slice Timing Error between calculated and RTIA timer(0021,105E): {error:g}ms"]
    if error >= 1:
        messages.extend(f"\t{a:g}\t{b:g}" for a, b in zip(calculated, measured, strict=True))
    return messages
