"""Classic PET fields from readDICOMv/isSQ at upstream v1.0.20241211.

Source: console/nii_dicom.cpp, commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
Public isotope sequences follow physical traversal, including the implicit-VR
defined-length omission. The commented-out tracer-code branch remains omitted.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from pydicom.dataelem import DataElement
from pydicom.dataset import Dataset

from ..decoding.rle import PMSCT_PRIVATE_PIXEL, PMSCT_RLE1
from ..exceptions import UnsupportedInputError

CLASSIC_PET = "1.2.840.10008.5.1.4.1.1.128"
ISOTOPE_FIELDS = {
    0x00180031: "Radiopharmaceutical",
    0x00181074: "InjectedRadioactivity",
    0x00181075: "RadionuclideHalfLife",
    0x00181076: "RadionuclidePositronFraction",
}


def _ignored_ge_private(ds: Dataset, element: DataElement) -> bool:
    """Source readDICOMv private switch, qualified to observed GE PET exports.

    GEMS_PETD_01 block 0009,10xx has only the implemented dose/filter fields.
    ELSCINT1 remapping has two active branches, compression and icon, which stay
    excluded here. Unknown scalar cases fall through the C switch unchanged.
    Empty unknown sequences contain no nested public fields to process.
    """
    if str(ds.get("Manufacturer", ""))[:2].upper() != "GE":
        return False
    group, number = element.tag.group, element.tag.element
    if not 0x1000 <= number <= 0x10FF:
        return False
    creator = str(ds.get((group, 0x0010), DataElement((group, 0x0010), "LO", "")).value)
    if creator == "GEMS_PETD_01":
        if group == 0x0009 and element.VR != "SQ":
            return True
        if group in (0x0011, 0x0013) and number == 0x1001 and element.VR == "SQ":
            return all(not len(item) for item in element.value)
    if creator == "ELSCINT1" and element.VR != "SQ":
        return group in (0x07A1, 0x07A3, 0x07A5) and int(element.tag) not in (
            0x07A1100A,  # kPMSCT_RLE1: proprietary compressed image
            0x07A310CE,  # kElscintIcon: embedded icon
        )
    return False


def validate_classic_pet(ds: Dataset) -> None:
    if str(ds.SOPClassUID) != CLASSIC_PET or int(ds.get("NumberOfFrames", 1)) != 1:
        raise UnsupportedInputError("only classic single-frame PET storage is implemented")
    if (
        int(ds.get("SamplesPerPixel", 1)) != 1
        or ds.get("PhotometricInterpretation") != "MONOCHROME2"
    ):
        raise UnsupportedInputError("classic PET currently requires scalar MONOCHROME2 pixels")
    if any(
        name in ds
        for name in (
            "MRAcquisitionType",
            "SharedFunctionalGroupsSequence",
            "PerFrameFunctionalGroupsSequence",
        )
    ):
        raise UnsupportedInputError(
            "PET functional groups and MR acquisition attributes are unverified"
        )
    for element in ds.iterall():
        if (
            element.tag.is_private
            and element.tag.element >= 0x1000
            and int(element.tag) not in (0x0009103A, 0x0009108F, 0x2005100E)
            and not (int(element.tag) == int(PMSCT_PRIVATE_PIXEL, 16)
                     and ds.file_meta.TransferSyntaxUID == PMSCT_RLE1)
            and not _ignored_ge_private(ds, element)
        ):
            raise UnsupportedInputError(f"PET private tag {element.tag} is not yet implemented")
    for name in ("ActualFrameDuration", "FrameReferenceTime", "DecayFactor"):
        value = float(ds.get(name, -1))
        if not np.isfinite(value):
            raise UnsupportedInputError(f"nonfinite PET {name} is unverified")


def prepare_pet(ds: Dataset) -> None:
    """readDICOMv replaces internal imageNum with positive PET ImageIndex."""
    index = int(ds.get("ImageIndex", 0) or 0)
    if index > 0:
        ds.InstanceNumber = index


def isotope_fields(ds: Dataset) -> dict[str, str | float]:
    implicit = str(ds.file_meta.TransferSyntaxUID) == "1.2.840.10008.1.2"

    def walk(dataset: Dataset) -> Iterator[DataElement]:
        elements = list(dataset)
        if all(getattr(element, "file_tell", None) is not None for element in elements):
            elements.sort(key=lambda element: int(element.file_tell or 0))
        for element in elements:
            if element.VR != "SQ":
                yield element
            elif not implicit or element.is_undefined_length:
                for item in element.value:
                    yield from walk(item)

    fields: dict[str, str | float] = {}
    for element in walk(ds):
        name = ISOTOPE_FIELDS.get(int(element.tag))
        if name:
            fields[name] = (
                str(element.value)
                if name == "Radiopharmaceutical"
                else float(np.float32(element.value))
            )
    return fields
