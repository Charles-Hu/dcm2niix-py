"""Classic MR component flags from the pinned readDICOMv branches.

Source console/nii_dicom.cpp::readDICOMv (kImageTypeTag,
kComplexImageComponent, kImageTypeGE), console/nii_dicom_batch.cpp::nii_SaveBIDSX
at 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt. Enhanced mixed frames and GE fieldmap-specific
private branches are handled elsewhere or explicitly rejected.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from pydicom.dataset import Dataset

from ..dicom.text import dcm_string, private_text_bytes


@dataclass(frozen=True)
class ComponentFlags:
    magnitude: bool = False
    phase: bool = False
    real: bool = False
    imaginary: bool = False
    phase_map_hz: bool = False


def image_type_text(ds: Dataset) -> str:
    return dcm_string(private_text_bytes(ds, 0x00080008), 66).replace("\\", "_")


def is_hz_image_type(image: str) -> bool:
    return len(image) > 5 and "B0" in image and "MAP" in image


def component_flags(ds: Dataset) -> ComponentFlags:
    image = image_type_text(ds)
    magnitude = (len(image) > 3 and "_M_" in image) or (len(image) > 11 and "_MAGNITUDE_" in image)
    phase = (len(image) > 3 and "_P_" in image) or (len(image) > 6 and "PHASE" in image)
    real = (len(image) > 3 and "_R_" in image) or (len(image) > 6 and "_REAL_" in image)
    imaginary = (len(image) > 3 and "_I_" in image) or (len(image) > 11 and "_IMAGINARY_" in image)
    hz = (is_hz_image_type(image) or getattr(ds, "_dcm2niix_par_fieldmap_hz", False)
          or getattr(ds, "_dcm2niix_philips_enhanced_fieldmap_hz", False))
    # Source does not clear accumulated isHas* flags; only its local frame
    # flags are reset by ComplexImageComponent. Conflicting declarations add.
    for component in getattr(ds, "_dcm2niix_enhanced_components", (str(ds.get("ComplexImageComponent", "")),)):
        if len(component) < 2:
            continue
        prefix = component[0] + component[1].upper()
        magnitude = magnitude or prefix == "MA"
        phase = phase or prefix == "PH"
        real = real or prefix == "RE"
        imaginary = imaginary or prefix == "IM"
    from ..dicom.reader import manufacturer
    if manufacturer(ds) == "GE" and 0x0043102F in ds:
        value = ds[0x0043102F].value
        if isinstance(value, bytes):
            endian = ">" if str(ds.file_meta.TransferSyntaxUID) == "1.2.840.10008.1.2.2" else "<"
            value = struct.unpack(endian + "h", value)[0]
        magnitude = magnitude or int(value) == 0
        phase = phase or int(value) == 1
        real = real or int(value) == 2
        imaginary = imaginary or int(value) == 3
    if manufacturer(ds) == "GE":
        from ..ge.fieldmap import component_override

        override = component_override(ds)
        if override is not None:
            real, hz = override, override
    if getattr(ds, "_dcm2niix_subgroup_no_magnitude", False):
        magnitude = False
        phase, real, imaginary = getattr(ds, "_dcm2niix_subgroup_component",
                                        (phase, real, imaginary))
    return ComponentFlags(magnitude, phase, real, imaginary, hz)


def echo_number(ds: Dataset) -> int:
    return int(ds.get("EchoNumbers", 0) or 0)


def is_multi_echo(ds: Dataset) -> bool:
    """Pipeline flag set when source isSameSet detects differing echoes."""
    return bool(getattr(ds, "_dcm2niix_multi_echo", False))


def expanded_image_type(ds: Dataset) -> list[str]:
    image = image_type_text(ds)
    if not image:
        return []
    values = [v for v in image.split("_") if v]
    flags = component_flags(ds)
    if flags.real and flags.phase_map_hz:
        if "_FIELDMAPHZ_" not in image:
            values.append("FIELDMAPHZ")
        return values
    for name, present in (("MAGNITUDE", flags.magnitude), ("PHASE", flags.phase),
                          ("REAL", flags.real), ("IMAGINARY", flags.imaginary)):
        if present and "_" + name + "_" not in image:
            values.append(name)
    return values
