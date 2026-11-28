"""Validated no-effect public Enhanced MR attributes in pinned readDICOMv.

Source console/nii_dicom.cpp::readDICOMv at
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
Listed scalar IDs have no source switch case; SpecificAbsorptionRateValue
does have kSARFD, whose case explicitly ignores it (issue 668). Unknown
nested children remain rejected instead of skipping arbitrary content.
"""

from pydicom.dataelem import DataElement

from ..exceptions import UnsupportedInputError

_CODE_FIELDS = {
    "CodeValue", "CodeMeaning", "CodingSchemeDesignator", "CodingSchemeVersion", "ContextUID",
}
_IGNORED_MACROS = {
    "ReferencedImageSequence": {"ReferencedSOPClassUID", "ReferencedSOPInstanceUID",
                                "ReferencedFrameNumber", "PurposeOfReferenceCodeSequence", *_CODE_FIELDS},
    "FrameAnatomySequence": {"AnatomicRegionSequence", "FrameLaterality", *_CODE_FIELDS},
    "FrameVOILUTSequence": {"WindowCenter", "WindowWidth", "WindowCenterWidthExplanation", "VOILUTFunction"},
    "MRSpatialSaturationSequence": {"SlabThickness", "SlabOrientation", "MidSlabPosition"},
    "MRMetaboliteMapSequence": {"MetaboliteMapDescription"},
}
_IGNORED_NESTED = {
    "OperatingModeSequence": {"OperatingModeType", "OperatingMode"},
    "SpecificAbsorptionRateSequence": {"SpecificAbsorptionRateDefinition", "SpecificAbsorptionRateValue"},
    "MultiCoilDefinitionSequence": {"MultiCoilElementName", "MultiCoilElementUsed"},
}
_IGNORED_SCALARS = {
    "BloodSignalNulling", "Tagging", "FlowCompensationDirection", "ParallelReductionFactorSecondInPlane",
    "GradientOutput", "GradientOutputType", "RFEchoTrainLength",
    "ReceiveCoilManufacturerName", "TransmitCoilManufacturerName",
}


def _validate_sequence(element: DataElement, fields: set[str]) -> None:
    if element.VR != "SQ":
        raise UnsupportedInputError(f"unverified ignored Enhanced MR sequence {element.tag}")
    for item in element.value:
        for child in item.iterall():
            if child.keyword in fields:
                continue
            # Philips inserts a second reference UID in this sequence.
            if element.keyword == "ReferencedImageSequence" and (
                (int(child.tag) == 0x20050014 and child.VR == "LO" and child.value == "Philips MR Imaging DD 005")
                or (int(child.tag) == 0x20051411 and child.VR == "UI" and child.private_creator == "Philips MR Imaging DD 005")
            ):
                continue
            raise UnsupportedInputError(f"unverified ignored Enhanced MR sequence {element.tag} child {child.tag}")


def ignored_macro(element: DataElement) -> bool:
    if element.keyword not in _IGNORED_MACROS:
        return False
    _validate_sequence(element, _IGNORED_MACROS[element.keyword])
    return True


def ignored_attribute(element: DataElement) -> bool:
    if element.keyword in _IGNORED_SCALARS:
        if element.VR == "SQ":
            raise UnsupportedInputError(f"invalid scalar Enhanced MR attribute {element.tag}")
        return True
    if element.keyword not in _IGNORED_NESTED:
        return False
    _validate_sequence(element, _IGNORED_NESTED[element.keyword])
    return True
