"""Scalar Enhanced CT/MR paths of readDICOMx, compareTDCMdim[Rev] and nii_reorderSlicesX.

Source: console/nii_dicom.cpp at 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

import math
import struct
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
from pydicom.datadict import tag_for_keyword
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import (
    EnhancedCTImageStorage,
    EnhancedMRImageStorage,
    LegacyConvertedEnhancedCTImageStorage,
    LegacyConvertedEnhancedMRImageStorage,
    ParametricMapStorage,
)
from pydicom.valuerep import DT

from ..decoding.encapsulation import sof3_stack_frames
from ..decoding.floating import FLOAT_WIDTHS, pixel_keyword
from ..decoding.jpeg_lossless import JPEG_LOSSLESS
from ..exceptions import ConversionError, UnsupportedInputError
from ..mr.components import component_flags, image_type_text, is_hz_image_type
from ..philips import acquisition as philips
from ..philips import asl as philips_asl
from ..scaling.philips import ScalingState, _ordered_elements, read_scaling, update_scaling
from ..scaling.volume import ScalingPlan
from ..siemens import xa
from .enhanced_admission import ignored_attribute, ignored_macro
from .enhanced_diffusion import Gradient, read_gradients
from .numeric import MR_ACQUISITION_INTEGERS, binary_bytes, int_value, string_int_value
from .private_creators import creator_block

ENHANCED_CT = str(EnhancedCTImageStorage)
PARAMETRIC_MAP = str(ParametricMapStorage)
ENHANCED_CT_SOPS = frozenset({ENHANCED_CT, str(LegacyConvertedEnhancedCTImageStorage)})
ENHANCED_MR_SOPS = frozenset(
    {str(EnhancedMRImageStorage), str(LegacyConvertedEnhancedMRImageStorage)}
)
_SPATIAL_POINTERS = {0x00209057, 0x00200032}
_TIME_POINTER = 0x00209128
_PM_MACROS = {
    "ParametricMapFrameTypeSequence": {"FrameType"},
    "FrameVOILUTSequence": {
        "WindowCenter",
        "WindowWidth",
        "WindowCenterWidthExplanation",
        "VOILUTFunction",
    },
    "DerivationImageSequence": {"SourceImageSequence", "DerivationCodeSequence"},
}
_PM_CODE_FIELDS = {
    "CodeValue",
    "CodeMeaning",
    "CodingSchemeDesignator",
    "CodingSchemeVersion",
    "ValueType",
    "ConceptNameCodeSequence",
    "ConceptCodeSequence",
    "PurposeOfReferenceCodeSequence",
    "ReferencedSOPClassUID",
    "ReferencedSOPInstanceUID",
    "ReferencedFrameNumber",
}
_MACROS = {
    "RealWorldValueMappingSequence": {
        "RealWorldValueSlope",
        "RealWorldValueIntercept",
        "RealWorldValueFirstValueMapped",
        "RealWorldValueLastValueMapped",
        "DoubleFloatRealWorldValueFirstValueMapped",
        "DoubleFloatRealWorldValueLastValueMapped",
        "MeasurementUnitsCodeSequence",
        "LUTLabel",
        "LUTExplanation",
    },
    "ConversionSourceAttributesSequence": {"ReferencedSOPClassUID", "ReferencedSOPInstanceUID"},
    "UnassignedSharedConvertedAttributesSequence": {
        "WindowCenter",
        "WindowWidth",
        "VOILUTFunction",
    },
    "UnassignedPerFrameConvertedAttributesSequence": {
        "WindowCenter",
        "WindowWidth",
        "VOILUTFunction",
    },
    "PlanePositionSequence": {"ImagePositionPatient"},
    "PlaneOrientationSequence": {"ImageOrientationPatient"},
    "PixelMeasuresSequence": {"PixelSpacing", "SliceThickness", "SpacingBetweenSlices"},
    "PixelValueTransformationSequence": {"RescaleSlope", "RescaleIntercept", "RescaleType"},
    "FrameContentSequence": {
        "StackID",
        "InStackPositionNumber",
        "TemporalPositionIndex",
        "DimensionIndexValues",
        "FrameAcquisitionNumber",
        "FrameAcquisitionDateTime",
        "FrameReferenceDateTime",
        "FrameAcquisitionDuration",
    },
    "CTImageFrameTypeSequence": {
        "FrameType",
        "PixelPresentation",
        "VolumetricProperties",
        "VolumeBasedCalculationTechnique",
    },
    "CTAcquisitionTypeSequence": {
        "AcquisitionType",
        "TubeAngle",
        "ConstantVolumeFlag",
        "FluoroscopyFlag",
    },
    "CTAcquisitionDetailsSequence": {
        "RotationDirection",
        "RevolutionTime",
        "SingleCollimationWidth",
        "TotalCollimationWidth",
        "TableHeight",
        "DataCollectionDiameter",
        "GantryDetectorTilt",
    },
    "CTTableDynamicsSequence": {"TableSpeed", "TableFeedPerRotation", "SpiralPitchFactor"},
    "CTReconstructionSequence": {
        "ReconstructionAlgorithm",
        "ConvolutionKernel",
        "ConvolutionKernelGroup",
        "ReconstructionDiameter",
        "ReconstructionFieldOfView",
        "ReconstructionPixelSpacing",
        "ReconstructionTargetCenterPatient",
        "ImageFilter",
        "ReconstructionAngle",
    },
    "CTExposureSequence": {
        "ExposureTimeInms",
        "XRayTubeCurrentInmA",
        "ExposureInmAs",
        "CTDIvol",
        "ExposureModulationType",
    },
    "CTXRayDetailsSequence": {
        "KVP",
        "FocalSpots",
        "FilterType",
        "FilterMaterial",
        "CalciumScoringMassFactorPatient",
    },
}

_MR_MACROS = {
    "MRModifierSequence": {
        "InversionRecovery",
        "InversionTimes",
        "FlowCompensation",
        "Spoiling",
        "T2Preparation",
        "BloodSignalNulling",
        "SpectrallySelectedSuppression",
        "SpectrallySelectedExcitation",
        "SpatialPresaturation",
        "Tagging",
        "ParallelAcquisition",
        "ParallelAcquisitionTechnique",
        "ParallelReductionFactorInPlane",
        "ParallelReductionFactorOutOfPlane",
        "PartialFourier",
        "PartialFourierDirection",
    },
    "MRImagingModifierSequence": {
        "MagnetizationTransfer",
        "PixelBandwidth",
        "TransmitterFrequency",
    },
    "MRImageFrameTypeSequence": {
        "FrameType",
        "PixelPresentation",
        "VolumetricProperties",
        "VolumeBasedCalculationTechnique",
        "ComplexImageComponent",
        "AcquisitionContrast",
    },
    "MRTimingAndRelatedParametersSequence": {
        "RepetitionTime",
        "FlipAngle",
        "EchoTrainLength",
        "RFEchoTrainLength",
        "GradientEchoTrainLength",
    },
    "MREchoSequence": {"EchoTime", "EffectiveEchoTime"},
    "MRAveragesSequence": {"NumberOfAverages"},
    "MRFOVGeometrySequence": {
        "InPlanePhaseEncodingDirection",
        "PercentSampling",
        "PercentPhaseFieldOfView",
        "MRAcquisitionFrequencyEncodingSteps",
        "MRAcquisitionPhaseEncodingStepsInPlane",
        "MRAcquisitionPhaseEncodingStepsOutOfPlane",
    },
    "MRReceiveCoilSequence": {"ReceiveCoilName", "ReceiveCoilType", "QuadratureReceiveCoil"},
    "MRTransmitCoilSequence": {"TransmitCoilName", "TransmitCoilType"},
}
_MR_FIELDS = set().union(*_MR_MACROS.values())


class InvalidEnhancedImage(ConversionError):
    """readDICOMx marks this input invalid and the directory scan continues."""

    def __init__(self, message: str, warnings: list[str]):
        super().__init__(message)
        self.warnings = warnings


class EnhancedSeries(list[Dataset]):
    """Data-bearing frames in upstream output order, with one physical source."""

    def __init__(
        self,
        frames: list[Dataset],
        source: Path,
        spatial_count: int,
        frame_states: tuple[ScalingState, ...],
        header_state: ScalingState,
        geometry_count: int | None = None,
    ):
        super().__init__(frames)
        self.source_path = source
        self.source_paths = [source]
        self.spatial_count = spatial_count
        self.geometry_count = geometry_count or spatial_count
        if self.geometry_count == spatial_count and spatial_count > 1:
            self.slice_spacing = _slice_spacing(frames[:spatial_count])
        else:
            self.slice_spacing = float(frames[0].get("SpacingBetweenSlices", 0) or frames[0].SliceThickness)
        self._frame_states = frame_states
        self._header_state = header_state
        self.warnings: list[str] = []
        self.messages: list[str] = []
        self.diffusion_gradients: tuple[Gradient, ...] = ()

    def scaling_plan(self) -> ScalingPlan:
        # readDICOMx compares its reordered per-frame float arrays directly.
        # Classic intensityScaleVaries instead uses FLT_EPSILON.
        states = self._frame_states
        first = states[0]
        varies = any(
            s.rescale_slope != first.rescale_slope
            or s.rescale_intercept != first.rescale_intercept
            or s.scale_slope != first.scale_slope
            for s in states[1:]
        )
        # nii_iVaries uses the header slope/intercept for every voxel if
        # the reordered first slope is zero. readDICOMx leaves that header
        # state at the final transformation encountered in the disk stream.
        if varies and first.rescale_slope == 0:
            states = (self._header_state,) * len(self)
        # isScaleVariesEnh disables PhilipsPrecise and the four private
        # precise-scaling fields in nii_SaveBIDSX. RWV fields are retained.
        output_header_state = (
            replace(self._header_state, scale_slope=0.0) if varies else self._header_state
        )
        return ScalingPlan(
            states, varies, output_header_state, native_float=pixel_keyword(self[0]) in FLOAT_WIDTHS
        )

    def output_groups(self) -> list["EnhancedSeries"]:
        """saveDcm2Nii selects volumes by TE, scale, complex component and trigger."""
        first = self[0]
        if not getattr(first, "_dcm2niix_subgroup_no_magnitude", False):
            return [self]
        labelled = bool(philips_asl.label_type(first))
        spatial = self.spatial_count
        groups: list[list[int]] = []
        echo_numbers: dict[float, int] = {}
        memberships: dict[int, list[int]] = {}
        for start in range(0, len(self), spatial):
            state = self._frame_states[start]
            trigger = np.float32(self[start].get("TriggerTime", 0))
            echo = float(np.float32(self[start].get("EchoTime", 0)))
            echo_numbers.setdefault(echo, len(echo_numbers) + 1)
            component = _local_component(self[start])
            selected = None
            for origin, indices in memberships.items():
                template = self._frame_states[origin]
                difference = abs(float(trigger - np.float32(self[origin].get("TriggerTime", 0))))
                if (labelled or difference <= 0.0001) and (
                    state.rescale_slope == template.rescale_slope
                    and state.rescale_intercept == template.rescale_intercept
                    and echo == float(np.float32(self[origin].get("EchoTime", 0)))
                    and component == _local_component(self[origin])
                ):
                    selected = indices
            if selected is None:
                selected = []
                groups.append(selected)
            selected.extend(range(start, start + spatial))
            memberships[start] = selected
        varies = self.scaling_plan().varies
        outputs: list[EnhancedSeries] = []
        for indices in groups:
            frames = [self[i] for i in indices]
            frames[0]._dcm2niix_subgroup_no_magnitude = True
            frames[0]._dcm2niix_subgroup_component = _local_component(frames[0])
            frames[0]._dcm2niix_multi_echo = (len(echo_numbers) > 1 or
                                               getattr(first, "_dcm2niix_multi_echo", False))
            frames[0].EchoNumbers = echo_numbers[float(np.float32(frames[0].get("EchoTime", 0)))]
            states = tuple(self._frame_states[i] for i in indices)
            header = states[0] if varies else self._header_state
            group = EnhancedSeries(frames, self.source_path, spatial, states, header, self.geometry_count)
            if not outputs and self.diffusion_gradients:
                group.diffusion_gradients = tuple(self.diffusion_gradients[i // spatial]
                                                  for i in indices[::spatial])
                if len(group.diffusion_gradients) == 1:
                    frames[0]._dcm2niix_subgroup_all_b0 = group.diffusion_gradients[0][0] <= 6
            elif self.diffusion_gradients:
                from .filters import is_derived

                # saveDcm2Nii clears CSA.numDti for subsequent components.
                # nii_saveDTI retains its all-B0 export for marked, nonderived DWI.
                if not is_derived(frames[0]):
                    group.diffusion_gradients = ((0.0, 0.0, 0.0, 0.0),) * (len(indices) // spatial)
                    frames[0]._dcm2niix_subgroup_all_b0 = True
            outputs.append(group)
        scaling_warning = "Intensity scale/slope using 0028,1053 and 0028,1052"
        outputs[0].warnings.extend(w for w in self.warnings if w != scaling_warning)
        for output in outputs:
            state = output._frame_states[0]
            if state.rwv_slope and state.rescale_slope and output.scaling_plan().varies:
                output.warnings.append(scaling_warning)
        outputs[0].messages.extend(self.messages)
        return outputs


EnhancedCTSeries = EnhancedSeries


def _local_component(ds: Dataset) -> tuple[bool, bool, bool]:
    value = str(ds.get("ComplexImageComponent", ""))
    if len(value) >= 2:
        prefix = value[0] + value[1].upper()
        return prefix == "PH", prefix == "RE", prefix == "IM"
    flags = component_flags(ds)
    return flags.phase, flags.real, flags.imaginary


def stack_xa_volumes(volumes: list[EnhancedSeries]) -> EnhancedSeries:
    """saveDcm2NiiCore stacks one complete, physically ordered 3D image per file."""
    first = volumes[0]
    if len(volumes) == 1:
        first[0]._dcm2niix_xa_multiband = xa.timing(first, first.spatial_count, False)[1]
        return first
    positions = [frame.ImagePositionPatient for frame in first]
    for volume in volumes:
        if (
            volume.spatial_count != len(first) or len(volume) != len(first)
            or positions != [frame.ImagePositionPatient for frame in volume]
            or volume._frame_states != first._frame_states
            or any(volume[0].get(key) != first[0].get(key) for key in (
                "PixelSpacing", "ImageOrientationPatient", "BitsAllocated", "BitsStored",
                "PixelRepresentation", "Rows", "Columns", "SpacingBetweenSlices", "RepetitionTime",
            ))
        ):
            raise UnsupportedInputError("unverified geometry or scaling across Siemens XA20 volumes")
    output = EnhancedSeries(
        [frame for volume in volumes for frame in volume], first.source_path, first.spatial_count,
        tuple(state for volume in volumes for state in volume._frame_states), first._header_state,
    )
    output.source_paths = [volume.source_path for volume in volumes]
    output.diffusion_gradients = tuple(direction for volume in volumes for direction in volume.diffusion_gradients)
    output[0]._dcm2niix_xa_multiband = xa.timing(output, output.spatial_count, False)[1]
    return output


def _slice_spacing(volume: list[Dataset]) -> float:
    first = volume[0]
    if getattr(first, "_dcm2niix_xa_multiframe", False):
        # Each file is already a 3D volume. The source keeps its declared
        # spacing, including oblique coordinates rounded in DS on disk.
        from .grouping import nominal_slice_spacing

        return float(nominal_slice_spacing(first))
    positions = np.asarray([f.ImagePositionPatient for f in volume], dtype=np.float64)
    orientation = np.asarray(first.ImageOrientationPatient, dtype=np.float64)
    normal = np.cross(orientation[:3], orientation[3:])
    # Restrict admission to the regular, unsheared geometry checked against
    # the reference. This tolerance is solely a scope check on the input.
    steps = np.diff(positions, axis=0)
    if np.max(np.abs(steps - steps[0])) > 1e-5 or np.max(np.abs(np.cross(steps, normal))) > 1e-5:
        raise UnsupportedInputError("nonuniform or sheared Enhanced CT geometry is unverified")
    declared = np.float32(first.get("SpacingBetweenSlices", 0))
    if declared > 0:
        return float(declared)
    spacing = np.float32(first.SliceThickness)
    if str(first.get("Manufacturer", ""))[:2].upper() in ("PH", "CA", "BR") and max(
        int(f.get("InStackPositionNumber", 0)) for f in volume
    ) == len(volume):
        # readDICOMx rounds coordinate subtraction to float, sums squared
        # differences in double, then assigns the square root back to float.
        delta = positions[0].astype(np.float32) - positions[-1].astype(np.float32)
        distance = np.float32(math.sqrt(sum(float(v) ** 2 for v in delta)))
        measured = distance / np.float32(len(volume) - 1)
        if measured > 0 and abs(float(measured - spacing)) > 0.0001:
            spacing = measured
    return float(spacing)


def _group_fields(group: Dataset, implicit: bool, mr: bool, pm: bool = False,
                  philips_mr: bool = False, siemens_xa: bool = False, *, endian: str = "<") -> dict:
    fields = {}
    for macro in group:
        if siemens_xa and macro.keyword == "MRArterialSpinLabelingSequence":
            continue
        if siemens_xa and (xa.declared(macro) or int(macro.tag) in (xa.SHARED, xa.FRAME)):
            continue
        if philips_mr and macro.tag.is_private_creator and creator_block(macro.tag.group, macro.value) == 0x14:
            continue
        if philips_mr and int(macro.tag) in (philips.SHARED, philips.FRAME):
            # isSQ explicitly recognizes (2005,140F) for Philips, including
            # defined-length implicit-VR sequences (nii_dicom.cpp:3875).
            if implicit and not macro.is_undefined_length and int(macro.tag) != philips.FRAME:
                raise UnsupportedInputError("defined-length implicit Philips private functional group is unverified")
            item = philips.private_group(macro)
            asl_item = bool(philips_asl.label_type(item)) or (
                philips_asl.LABEL in item and "PERFUSION" in str(item.get("ImageType", ""))
            )
            if any(el.tag.is_private and el.tag.element >= 0x1000 and not philips.private_admitted(el, asl=asl_item) for el in item):
                raise UnsupportedInputError("unverified Philips private enhanced acquisition fields")
            fields.update(philips.public_fields(item))
            if asl_item:
                for key in ("TemporalPositionIdentifier", "TriggerTime"):
                    if key in item:
                        fields[key] = item[key].value
            continue
        if philips_mr and macro.keyword == "CardiacSynchronizationSequence":
            if macro.VR != "SQ" or len(macro.value) != 1 or any(
                child.keyword not in ("NominalCardiacTriggerDelayTime", "RRIntervalTimeNominal")
                for child in macro.value[0]
            ):
                raise UnsupportedInputError("unverified Philips cardiac synchronization fields")
            if "NominalCardiacTriggerDelayTime" in macro.value[0]:
                fields["TriggerTime"] = macro.value[0].NominalCardiacTriggerDelayTime
            continue
        if mr and ignored_macro(macro):
            continue
        if mr and macro.keyword == "MRDiffusionSequence":
            fields[macro.keyword] = macro.value
            continue
        if macro.keyword.startswith("CT") and mr:
            raise UnsupportedInputError(
                f"unexpected CT functional group in Enhanced MR {macro.tag}"
            )
        accepted = (
            _MR_MACROS.get(macro.keyword)
            if mr and macro.keyword in _MR_MACROS
            else _MACROS.get(macro.keyword)
        )
        if pm and macro.keyword in _PM_MACROS:
            accepted = _PM_MACROS[macro.keyword]
        if pm and macro.keyword == "RealWorldValueMappingSequence":
            accepted = _MACROS[macro.keyword] | {"QuantityDefinitionSequence"}
        if accepted is None or macro.VR != "SQ" or len(macro.value) != 1:
            raise UnsupportedInputError(f"unverified Enhanced CT functional group {macro.tag}")
        # The CT acquisition/reconstruction items have no entries in the
        # source's isSQ table. Undefined-length containers are still traversed.
        if (
            implicit
            and (
                macro.keyword.startswith("CT")
                or macro.keyword
                in (
                    "RealWorldValueMappingSequence",
                    "ConversionSourceAttributesSequence",
                    "UnassignedSharedConvertedAttributesSequence",
                    "UnassignedPerFrameConvertedAttributesSequence",
                )
            )
            and not macro.is_undefined_length
        ):
            continue
        for element in macro.value[0]:
            if siemens_xa and macro.keyword == "MRImageFrameTypeSequence" and (
                xa.declared(element) or int(element.tag) in (0x00211159, 0x00211177, 0x00211178, 0x00211179)
            ):
                continue
            if mr and ignored_attribute(element):
                continue
            if element.keyword not in accepted:
                raise UnsupportedInputError(
                    f"unverified Enhanced CT functional group tag {element.tag}"
                )
            if element.keyword in (
                "QuantityDefinitionSequence",
                "SourceImageSequence",
                "DerivationCodeSequence",
            ):
                if any(
                    e.keyword not in _PM_CODE_FIELDS
                    for item in element.value
                    for e in item.iterall()
                ):
                    raise UnsupportedInputError(
                        "unverified Parametric Map code or source-image attributes"
                    )
                continue
            if element.keyword == "MeasurementUnitsCodeSequence" and (
                len(element.value) != 1
                or any(
                    unit.keyword
                    not in (
                        "CodeValue",
                        "CodingSchemeDesignator",
                        "CodingSchemeVersion",
                        "CodeMeaning",
                        "ContextUID",
                    )
                    for unit in element.value[0]
                )
            ):
                raise UnsupportedInputError("unverified Enhanced CT real-world measurement units")
            if element.keyword == "DimensionIndexValues":
                raw, _ = binary_bytes(macro.value[0], element.tag, endian=endian)
                count = min(len(raw) // 4, 8)
                if count:
                    fields[element.keyword] = list(struct.unpack_from(f"{endian}{count}I", raw))
            else:
                fields[element.keyword] = element.value
    return fields


def _group_scaling(
    state: ScalingState, group: Dataset, implicit: bool, little_endian: bool
) -> tuple[ScalingState, ScalingState]:
    """Return index-snapshot and final global state from one functional group."""
    snapshot = None
    for macro in _ordered_elements(group):
        if macro.keyword == "RealWorldValueMappingSequence":
            if implicit and not macro.is_undefined_length:
                continue
            item = macro.value[0]
            for element in _ordered_elements(item):
                if (
                    implicit
                    and element.keyword == "MeasurementUnitsCodeSequence"
                    and element.is_undefined_length
                ):
                    # isSQ omits BOTH the mapping and its units sequence.
                    # readDICOMx bypasses each first Item header, then its
                    # ItemDelimitationTag decrements depth and records the
                    # current frame before the following mapping FD elements.
                    if element.value[0].is_undefined_length_sequence_item:
                        snapshot = state
                state = update_scaling(state, (element,), little_endian)
        elif macro.keyword == "PixelValueTransformationSequence":
            state = update_scaling(state, _ordered_elements(macro.value[0]), little_endian)
        elif state.is_philips and int(macro.tag) in (philips.SHARED, philips.FRAME):
            state = update_scaling(state, _ordered_elements(philips.private_group(macro)), little_endian)
    return snapshot or state, state


def _index_values(frame: Dataset) -> tuple[int, ...]:
    raw = frame.get("DimensionIndexValues")
    if raw is None:
        return ()
    if isinstance(raw, int):
        return (raw,)
    return tuple(int(v) for v in raw)


def _distance(delta: np.ndarray) -> float:
    return float(np.float32(math.sqrt(sum(float(x) ** 2 for x in delta))))


def _recover_stack_positions(frames: list[Dataset], warnings: list[str]) -> list[Dataset] | None:
    # readDICOMx issue 839. The wire-order position snapshots used by the
    # header survive the independent distance-based reordering of pixels.
    positions = np.asarray([f.ImagePositionPatient for f in frames], dtype=np.float32)
    first_pos = last_pos = None
    max_stack = 0
    warned = False
    for frame, pos in zip(frames, positions, strict=True):
        number = int(frame.get("InStackPositionNumber", 0))
        max_stack = max(max_stack, number)
        if number == 1:
            if first_pos is not None and not warned:
                distance = _distance(first_pos - pos)
                if distance > 0.0001:
                    warnings.append("repeats of first inStackPositionNumber are at different locations "
                                    f"(dx = {distance:g}mm; issue 839)")
                    warned = True
            first_pos = pos
        if number and number == max_stack:
            last_pos = pos
    if not warned or len(frames) < 3:
        return None
    # The warning requires two visits to stack position 1. The positive
    # running maximum also supplied an end-position snapshot.
    assert first_pos is not None and last_pos is not None
    furthest = max(range(len(frames)), key=lambda i: _distance(positions[i]))
    distances = [_distance(p - positions[furthest]) for p in positions]
    if any(i != furthest and d <= 0.0001 for i, d in enumerate(distances)):
        raise InvalidEnhancedImage("Multivolume file with invalid DimensionIndexValues (issue839)", warnings)
    ordered = [frames[i] for i in sorted(range(len(frames)), key=distances.__getitem__)]
    ordered[0]._dcm2niix_enhanced_origin = first_pos
    # verify_slice_dir discards a candidate end coordinate equal to origin.
    ordered[-1]._dcm2niix_enhanced_end = np.where(
        np.abs(last_pos - first_pos) <= np.finfo(np.float32).eps, np.nan, last_pos
    )
    return ordered


def _projected_frames(frames: list[Dataset], original: Dataset, shared: dict) -> tuple[list[Dataset], int]:
    """readDICOMx issue 372, with D048 recovery when frame time is identifiable."""
    if "ImageOrientationPatient" not in shared:
        raise UnsupportedInputError("Enhanced projected sorting requires a shared orientation")
    orient = np.asarray(shared["ImageOrientationPatient"], dtype=np.float32)
    normal = np.cross(orient[:3], orient[3:])
    locations = []
    for frame in frames:
        products = normal * np.asarray(frame.ImagePositionPatient, dtype=np.float32)
        locations.append(np.float32(np.float32(products[0] + products[1]) + products[2]))
    spatial = len(set(locations))
    order = list(range(len(frames)))
    times = [int(frame.get("TemporalPositionIndex", 0)) for frame in frames]
    if spatial == len(frames):
        # Zero denotes a missing temporal index. A single supplied label
        # is compatible with one complete spatial volume.
        if len({time for time in times if time > 0}) > 1:
            raise UnsupportedInputError("incomplete Enhanced projected temporal grid")
        order.sort(key=locations.__getitem__)
        return [frames[i] for i in order], spatial

    if len(set(times)) == 1 or 0 in times:
        # A reference or acquisition timestamp shared by a complete spatial
        # stack can label a volume. Per-slice timestamps alone cannot.
        recovered = None
        for keyword, kind in (("FrameReferenceDateTime", "reference"),
                              ("FrameAcquisitionDateTime", "acquisition")):
            raw = [frame.get(keyword) for frame in frames]
            if not all(raw):
                continue
            try:
                instants = [DT(value) for value in raw]
                distinct = sorted(set(instants))
            except (TypeError, ValueError):
                raise UnsupportedInputError(f"inconsistent Enhanced frame {kind} times") from None
            if len(distinct) > 1 and len(distinct) * spatial == len(frames):
                ranks = {value: rank for rank, value in enumerate(distinct, 1)}
                candidate = [ranks[value] for value in instants]
                if len(set(zip(candidate, locations, strict=True))) != len(frames):
                    # A timestamp repeated at the same slice can describe a
                    # slice acquisition across repetitions, not an entire volume.
                    continue
                if recovered is not None and recovered != candidate:
                    raise UnsupportedInputError("conflicting Enhanced temporal frame labels")
                recovered = candidate
        if recovered is not None:
            if 0 in times and any(times):
                # A partial temporal index must agree on volume membership
                # and ordering wherever the scanner supplied an index.
                pairs = sorted({(t, rank) for t, rank in zip(times, recovered, strict=True) if t})
                if any(t1 >= t2 or r1 >= r2 for (t1, r1), (t2, r2) in zip(pairs, pairs[1:])):
                    raise UnsupportedInputError("conflicting Enhanced temporal frame labels")
            times = recovered
        elif 0 in times and any(times):
            # A complete rectangular grid requires every known time exactly
            # once at each location. Fill a hole only if its label is unique.
            known_labels = set(times) - {0}
            if len(known_labels) * spatial < len(frames):
                # TemporalPositionIndex is a one-based ordinal. An explicit
                # volume count can identify a label absent from every slice.
                counts = set()
                if 0x00200105 in original:
                    counts.add(string_int_value(original, 0x00200105))
                philips = str(original.get("Manufacturer", "")).upper().startswith("PH")
                if philips and 0x20011081 in original:
                    counts.add(string_int_value(original, 0x20011081))
                count = len(known_labels) + 1
                if (counts == {count} and count * spatial == len(frames)
                        and 1 <= min(known_labels) <= max(known_labels) <= count):
                    known_labels = set(range(1, count + 1))
            if len(known_labels) * spatial == len(frames):
                at_location: dict[np.float32, list[int]] = {}
                for index, location in enumerate(locations):
                    at_location.setdefault(location, []).append(index)
                for indices in at_location.values():
                    missing = [i for i in indices if times[i] == 0]
                    unused = known_labels.difference(times[i] for i in indices)
                    if len(indices) == len(known_labels) and len(missing) == len(unused) == 1:
                        times[missing[0]] = unused.pop()
    if len(set(times)) > 1:
        order.sort(key=lambda i: (times[i], locations[i]))
        reference_positions = [frames[i].ImagePositionPatient for i in order[:spatial]]
        labels = sorted(set(times))
        if len(frames) != len(labels) * spatial:
            raise UnsupportedInputError("incomplete Enhanced projected temporal grid")
        for index, t in enumerate(labels):
            start = index * spatial
            volume = order[start:start + spatial]
            if (t <= 0 or any(times[i] != t for i in volume)
                    or [frames[i].ImagePositionPatient for i in volume] != reference_positions
                    or len({locations[i] for i in volume}) != spatial):
                raise UnsupportedInputError("incomplete Enhanced projected temporal grid")
        return [frames[i] for i in order], spatial

    # Without time labels none of the possible 4D permutations is established.
    # Do not present a declared series of volumes as a single spatial stack.
    stack = max(int(frame.get("InStackPositionNumber", 0)) for frame in frames)
    if 0x20011018 in original and str(original.get("Manufacturer", "")).upper().startswith("PH"):
        stack = max(stack, int_value(original, 0x20011018))
    if ((1 < stack < len(frames) and len(frames) % stack == 0)
            or string_int_value(original, 0x00200105) > 1
            or string_int_value(original, 0x20011081) > 1):
        raise UnsupportedInputError("repeated Enhanced stack has no distinct temporal labels")
    from .grouping import KNOWN_TIE_ORDER, _sort_datasets

    if not KNOWN_TIE_ORDER:
        raise UnsupportedInputError("Enhanced projected position ties need a qualified platform sort")
    _sort_datasets(order, locations.__getitem__)
    first = frames[order[0]]
    first._dcm2niix_projected_ties = True
    # Extrema use the first wire position, independent of qsort tie order.
    first._dcm2niix_enhanced_origin = frames[locations.index(min(locations))].ImagePositionPatient
    frames[order[-1]]._dcm2niix_enhanced_end = frames[locations.index(max(locations))].ImagePositionPatient
    return [frames[i] for i in order], len(frames)


def _ordered_frames(
    frames: list[Dataset], original: Dataset, shared: dict, messages: list[str], warnings: list[str]
) -> tuple[list[Dataset], int]:
    vendor = str(original.get("Manufacturer", ""))[:2].upper()
    if (
        vendor not in ("PH", "CA", "BR", "SI", "CP", "GE")
        and original.SOPClassUID != PARAMETRIC_MAP
    ):
        raise UnsupportedInputError("unverified Enhanced CT manufacturer")
    keys = [_index_values(frame) for frame in frames]
    if any(keys) and not all(keys):
        raise UnsupportedInputError("incomplete Enhanced CT dimension indices")
    indexed = vendor in ("PH", "CA", "BR") and all(keys)
    if not indexed:
        return _projected_frames(frames, original, shared)
    repaired = _recover_stack_positions(frames, warnings)
    if repaired is not None:
        return repaired, len(repaired)
    endian = ">" if str(original.file_meta.TransferSyntaxUID) == "1.2.840.10008.1.2.2" else "<"
    pointers = []
    for item in original.get("DimensionIndexSequence", [])[:8]:
        raw, _ = binary_bytes(item, 0x00209165, endian=endian)
        if len(raw) < 4:
            raise UnsupportedInputError("incomplete DimensionIndexPointer attribute tag")
        group, element = struct.unpack_from(endian + "HH", raw)
        pointers.append((group << 16) | element)
    original_pointer_count = len(pointers)
    asl_layout = vendor == "PH" and bool(philips_asl.label_type(frames[0]))
    perfusion_triggers = vendor == "PH" and philips_asl.perfusion_image(frames[0]) and 0x00209153 in pointers
    if asl_layout:
        if not all(len(key) == len(pointers) for key in keys) or set(pointers) - {
            0x00209056, 0x00209057, _TIME_POINTER, 0x00209153, philips_asl.LABEL, philips_asl.PHASE,
        } or len(pointers) < 2:
            raise UnsupportedInputError("unverified Philips ASL dimension pointers")
        keys = philips_asl.enhanced_indices(frames)
        pointers = [0x00209057, _TIME_POINTER]
    if all(len(key) == len(pointers) for key in keys):
        constant_pointers = {0x00209056}
        if vendor == "CA":
            constant_pointers.update(pointer for i, pointer in enumerate(pointers)
                                     if pointer == 0x00189082 and len({key[i] for key in keys}) == 1)
        keep = [i for i, pointer in enumerate(pointers) if pointer not in constant_pointers]
        if any(len({key[i] for key in keys}) > 1 for i in range(len(pointers)) if i not in keep):
            raise UnsupportedInputError("multiple enhanced spatial stacks are unverified")
        if vendor == "PH" and philips.VOLUME in pointers:
            if pointers != [0x00209056, 0x00209057, philips.VOLUME] or not all(
                philips.SLICE in frame and philips.VOLUME in frame for frame in frames
            ):
                raise UnsupportedInputError("incomplete Philips private diffusion indices")
            # Issue 546: readDICOMx explicitly replaces the advertised tuple
            # with (1, sliceNumberMrPhilips, philMRImageDiffVolumeNumber).
            keys = [(1, int(frame[philips.SLICE].value), int(frame[philips.VOLUME].value)) for frame in frames]
        pointers = [pointers[i] for i in keep]
        keys = [tuple(key[i] for i in keep) for key in keys]
    if not pointers or len(pointers) > 8 or any(len(key) != len(pointers) for key in keys):
        raise UnsupportedInputError("unverified Enhanced CT dimension index sequence")
    spatial = [i for i, pointer in enumerate(pointers) if pointer in _SPATIAL_POINTERS]
    if len(spatial) != 1:
        raise UnsupportedInputError(
            "only spatial and temporal Enhanced CT dimensions are supported"
        )
    s = spatial[0]
    if any(
        key[s] != frame.get("InStackPositionNumber")
        for key, frame in zip(keys, frames, strict=True)
    ):
        raise UnsupportedInputError("Enhanced CT slice index differs from in-stack position")
    spatial_count = max(key[s] for key in keys)
    if spatial_count < 2 or len(frames) % spatial_count:
        raise UnsupportedInputError("incomplete or repeated Enhanced CT frame indices")
    vary = [i for i in range(len(pointers)) if len({key[i] for key in keys}) > 1]
    if not vary:
        raise UnsupportedInputError("no varying Enhanced CT dimension")
    max_variable = max(vary)
    canon_repair = vendor == "CA" and len(vary) == 1 and len(frames) > spatial_count
    if canon_repair:
        if original_pointer_count != len(pointers):
            raise UnsupportedInputError("Canon temporal repair with discarded constant axes is unverified")
        messages.append(
            "Invalid enhanced DICOM created by Canon: Only single dimension in DimensionIndexValues "
            "(0020,9157) varies, for 4D file (e.g. BOTH space and time should vary)"
        )
        messages.append(f"{s} {max_variable}")
        # readDICOMx counts each spatial index 1 in the original file as a
        # new volume and rewrites the missing or constant temporal slot.
        volume = 0
        for i, key in enumerate(keys):
            if key[s] == 1:
                volume += 1
            keys[i] = (key[s], volume) if s == 0 else (volume, key[s])
        if s == 0:
            max_variable += 1
    if len(set(keys)) != len(frames):
        raise UnsupportedInputError("incomplete or repeated Enhanced CT frame indices")
    # The two qsort comparators differ in the direction in which fields
    # are visited. Each individual integer field is compared ascending.
    reverse_fields = s < max_variable
    perm = sorted(range(len(frames)), key=lambda i: keys[i][::-1] if reverse_fields else keys[i])
    ordered = [frames[i] for i in perm]
    positions = [tuple(frame.ImagePositionPatient) for frame in ordered[:spatial_count]]
    if len(set(positions)) != spatial_count:
        raise UnsupportedInputError("nonunique Enhanced CT spatial positions")
    for index, frame in enumerate(ordered):
        if (
            frame.InStackPositionNumber != 1 + index % spatial_count
            or tuple(frame.ImagePositionPatient) != positions[index % spatial_count]
        ):
            raise UnsupportedInputError("inconsistent Enhanced CT positions across volumes")
        if len(keys[0]) == 2 and (_TIME_POINTER in pointers or philips.VOLUME in pointers or perfusion_triggers):
            time = keys[perm[index]][1 - s]
            if time != 1 + index // spatial_count or (
                not canon_repair and not asl_layout and _TIME_POINTER in pointers and int(frame.get("TemporalPositionIndex", 0)) != time
            ):
                raise UnsupportedInputError("incomplete Enhanced CT temporal indices")
    return ordered, spatial_count


def expand_enhanced_ct(ds: Dataset) -> EnhancedSeries:
    """Read a regular single-file Enhanced CT or Legacy Converted Enhanced CT."""
    if str(ds.SOPClassUID) not in ENHANCED_CT_SOPS or ds.get("Modality") != "CT":
        raise UnsupportedInputError("expected Enhanced CT Image Storage")
    return _expand_enhanced(ds, mr=False)


def expand_enhanced_mr(ds: Dataset) -> EnhancedSeries:
    """Read the verified regular, scalar anatomical Enhanced MR branches."""
    if str(ds.SOPClassUID) not in ENHANCED_MR_SOPS or ds.get("Modality") != "MR":
        raise UnsupportedInputError("expected Enhanced MR Image Storage")
    return _expand_enhanced(ds, mr=True)


def expand_parametric_map(ds: Dataset) -> EnhancedSeries:
    if str(ds.SOPClassUID) != PARAMETRIC_MAP or ds.Modality not in ("CT", "MR", "OT"):
        raise UnsupportedInputError("unverified Parametric Map modality")
    if pixel_keyword(ds) not in FLOAT_WIDTHS:
        raise UnsupportedInputError("only floating Parametric Map images are verified")
    return _expand_enhanced(ds, mr=ds.Modality == "MR")


def _expand_enhanced(ds: Dataset, mr: bool) -> EnhancedSeries:
    transfer_syntax = str(ds.file_meta.TransferSyntaxUID)
    sof3 = transfer_syntax in JPEG_LOSSLESS
    pm = str(ds.SOPClassUID) == PARAMETRIC_MAP
    pixel_key = pixel_keyword(ds)
    if pixel_key is None:
        raise UnsupportedInputError("enhanced DICOM pixel data missing")
    if pixel_key in FLOAT_WIDTHS and (sof3 or int(ds.BitsAllocated) != FLOAT_WIDTHS[pixel_key]):
        raise UnsupportedInputError("enhanced floating pixel data requires matching native words")
    if (
        transfer_syntax
        not in (
            "1.2.840.10008.1.2",
            "1.2.840.10008.1.2.1",
            "1.2.840.10008.1.2.2",
        )
        and not sof3
    ):
        raise UnsupportedInputError("unverified Enhanced CT transfer syntax")
    if (int(ds.get("SamplesPerPixel", 1)), ds.get("PhotometricInterpretation")) != (
        1,
        "MONOCHROME2",
    ) or (pixel_key == "PixelData" and int(ds.BitsAllocated) not in (8, 16, 32)):
        raise UnsupportedInputError("only native scalar 8/16/32-bit Enhanced CT is supported")
    n = int(ds.get("NumberOfFrames", 1))
    groups = ds.get("PerFrameFunctionalGroupsSequence", [])
    shared_groups = ds.get("SharedFunctionalGroupsSequence", [])
    if not 2 <= n <= 32767 or len(groups) != n or len(shared_groups) != 1:
        raise UnsupportedInputError(
            "Enhanced CT requires one shared group and exactly one group per frame"
        )
    implicit = transfer_syntax == "1.2.840.10008.1.2"
    philips_mr = mr and str(ds.get("Manufacturer", ""))[:2].upper() == "PH"
    siemens_xa = mr and xa.supported_enhanced(ds)
    if siemens_xa and transfer_syntax != "1.2.840.10008.1.2.1":
        raise UnsupportedInputError("Siemens XA20 perfusion requires verified explicit little-endian input")
    endian = ">" if transfer_syntax == "1.2.840.10008.1.2.2" else "<"
    shared = _group_fields(shared_groups[0], implicit, mr, pm, philips_mr, siemens_xa, endian=endian)
    frame_size = int(ds.Rows) * int(ds.Columns) * (int(ds.BitsAllocated) // 8)
    length = frame_size * n
    payload = bytes(ds[pixel_key].value)
    if sof3:
        if int(ds.BitsAllocated) not in (8, 16):
            raise UnsupportedInputError("Enhanced CT SOF3 requires native 8/16-bit precision")
        pixel_frames = sof3_stack_frames(payload, n)
    else:
        if len(payload) != length and not (length % 2 and len(payload) == length + 1):
            raise ConversionError("Enhanced CT native pixel length does not match frame count")
        pixel_frames = [payload[i * frame_size : (i + 1) * frame_size] for i in range(n)]
    omit = {
        pixel_key,
        "SharedFunctionalGroupsSequence",
        "PerFrameFunctionalGroupsSequence",
        "DimensionOrganizationSequence",
        "DimensionIndexSequence",
        "NumberOfFrames",
    }
    template = FileDataset(
        str(ds.filename),
        {el.tag: el for el in ds if el.keyword not in omit},
        file_meta=ds.file_meta,
    )
    template.NumberOfFrames = 1
    template._dcm2niix_private_prepared = getattr(ds, "_dcm2niix_private_prepared", False)
    template._dcm2niix_source_frame_count = n
    if philips_mr:
        template._dcm2niix_enhanced_multiple_tr = philips.enhanced_multiple_tr(ds, endian)
    if siemens_xa:
        if "ImageOrientationPatient" in ds:
            raise UnsupportedInputError("Siemens XA top-level orientation ordering is unverified")
        first_macros = [element.keyword for element in _ordered_elements(groups[0])]
        if ("PlanePositionSequence" in first_macros and "PlaneOrientationSequence" in first_macros
            and first_macros.index("PlaneOrientationSequence") < first_macros.index("PlanePositionSequence")):
            raise UnsupportedInputError("Siemens XA orientation preceding the first position is unverified")
        xa.prepare_shared(template, shared_groups[0])
    from ..foreign.jnifti import pixel_offset

    template._dcm2niix_pixel_offset = pixel_offset(ds)
    frames: list[Dataset] = []
    kernel = template.get("ConvolutionKernel")
    little_endian = transfer_syntax != "1.2.840.10008.1.2.2"
    _, header_state = _group_scaling(
        read_scaling(template), shared_groups[0], implicit, little_endian
    )
    frame_states = {}
    echo = float(np.float32(shared.get("EchoTime", ds.get("EchoTime", 0))))
    if echo <= 0 and "EffectiveEchoTime" in shared:
        echo = float(np.float32(shared["EffectiveEchoTime"]))
    philips_fieldmap_hz = False
    scanning_sequence = shared.get("ScanningSequence", ds.get("ScanningSequence"))
    for index, group in enumerate(groups):
        local = _group_fields(group, implicit, mr, pm, philips_mr, siemens_xa, endian=endian)
        overlap = shared.keys() & local.keys()
        private_item = philips.private_group(group[philips.FRAME]) if philips_mr and philips.FRAME in group else None
        if overlap and not (
            private_item is not None and all(
                shared[key] == local[key]
                or (key in ("EchoTrainLength", "GradientEchoTrainLength") and key in private_item)
                for key in overlap
            )
        ):
            raise UnsupportedInputError(
                "overlapping shared and per-frame attributes are unverified"
            )
        frame = deepcopy(template)
        if siemens_xa:
            xa.prepare_frame(frame, group)
        if private_item is not None:
            # kImageTypeTag accumulates the Hz flag from later private frame
            # items. The reported ImageType remains the first one on the wire.
            if is_hz_image_type(image_type_text(private_item)):
                philips_fieldmap_hz = True
            if "ScanningSequence" in private_item:
                scanning_sequence = private_item.ScanningSequence
            # Both public echo train callbacks target one TDICOMdata field.
            # The Philips private frame can contain a later standard value.
            for element in _ordered_elements(private_item):
                if element.keyword == "EchoTrainLength":
                    frame._dcm2niix_echo_train_length = int(element.value)
                elif element.keyword == "GradientEchoTrainLength":
                    train = int_value(private_item, element.tag, endian=endian)
                    if train > 1:
                        frame._dcm2niix_echo_train_length = train
            for tag in (philips.SLICE, philips.VOLUME, 0x2001100B, philips_asl.LABEL, philips_asl.PHASE, philips_asl.DYNAMIC_TIME):
                if tag in private_item:
                    frame.add(private_item[tag])
        fields = shared | local
        if getattr(ds, "_dcm2niix_ignore_trigger_times", False):
            fields.pop("TriggerTime", None)
        if "GantryDetectorTilt" in fields and float(fields["GantryDetectorTilt"]) != 0:
            raise UnsupportedInputError("Enhanced CT gantry correction is unverified")
        if "ConvolutionKernel" in fields:
            kernel = fields["ConvolutionKernel"]
        for key, value in fields.items():
            field_tag = tag_for_keyword(key)
            if field_tag is not None and field_tag in MR_ACQUISITION_INTEGERS and not 0 <= value <= 65535:
                frame.add_new(field_tag, "SL", value)
            else:
                setattr(frame, key, value)
        if mr:
            # kTE overwrites the global value; kEffectiveTE only seeds it.
            # readDICOMx snapshots the global value at each per-frame item end.
            if "EchoTime" in local:
                echo = float(np.float32(local["EchoTime"]))
            if echo <= 0 and "EffectiveEchoTime" in local:
                echo = float(np.float32(local["EffectiveEchoTime"]))
            if echo or "EffectiveEchoTime" in fields or "EchoTime" in frame:
                frame.EchoTime = echo
        frame_state, header_state = _group_scaling(header_state, group, implicit, little_endian)
        frame.RescaleSlope, frame.RescaleIntercept = (
            frame_state.rescale_slope,
            frame_state.rescale_intercept,
        )
        frame_states[id(frame)] = frame_state
        required = (
            "ImagePositionPatient",
            "ImageOrientationPatient",
            "PixelSpacing",
            "SliceThickness",
        )
        if not all(key in frame for key in required):
            raise UnsupportedInputError("missing Enhanced CT geometry")
        setattr(frame, pixel_key, pixel_frames[index])
        frames.append(frame)
    # ConvolutionKernel is global in TDICOMdata. Nested CT reconstruction
    # items overwrite it as they are read, before frames are reordered.
    if kernel is not None:
        for entry in frames:
            entry.ConvolutionKernel = kernel
    if mr:
        for key in _MR_FIELDS - {"EchoTime", "EffectiveEchoTime", "ComplexImageComponent", "RepetitionTime", "FrameType"}:
            if any(entry.get(key) != frames[0].get(key) for entry in frames[1:]):
                raise UnsupportedInputError(f"varying Enhanced MR {key} is unverified")
        for entry in frames:
            if philips_fieldmap_hz:
                entry._dcm2niix_philips_enhanced_fieldmap_hz = True
                # saveDcm2Nii restores per-volume echoes and components, but
                # ScanningSequence is shared and retains its last wire value.
                if scanning_sequence is not None:
                    entry.ScanningSequence = scanning_sequence
            if "EffectiveEchoTime" in entry:
                del entry.EffectiveEchoTime
            if "InversionTimes" in entry:
                values = entry.InversionTimes
                first_ti = values[0] if entry["InversionTimes"].VM > 1 else values
                entry.InversionTime = float(np.float32(first_ti))
            if "TransmitterFrequency" in entry:
                from .numeric import double_value

                entry.ImagingFrequency = double_value(entry, 0x00189098)
    for key in (
        "ImageOrientationPatient",
        "PixelSpacing",
        "SliceThickness",
        "SpacingBetweenSlices",
    ):
        if any(frame.get(key) != frames[0].get(key) for frame in frames[1:]):
            raise UnsupportedInputError(f"varying Enhanced CT {key} is unverified")
    messages: list[str] = []
    sort_warnings: list[str] = []
    ordered, spatial_count = xa.ordered(frames, shared) if siemens_xa else _ordered_frames(frames, ds, shared, messages, sort_warnings)
    if sof3 and spatial_count != n:
        raise UnsupportedInputError("four-dimensional Enhanced CT SOF3 is unverified")
    states = tuple(frame_states[id(frame)] for frame in ordered)
    geometry_count = 1 if getattr(ordered[0], "_dcm2niix_projected_ties", False) else spatial_count
    if mr and len(ds.get("DimensionIndexSequence", [])) > 2 and not philips_asl.label_type(ordered[0]):
        # readDICOMx chooses numberOfDynamicScans from the temporal index span
        # before it considers maxInStackPositionNumber. Echo and time can both
        # vary, so the written z axis may include more than one physical stack.
        times = [int(f.get("TemporalPositionIndex", 0)) for f in frames]
        dynamics = max(times) - min(times) + 1
        if dynamics > 1 and n % dynamics == 0:
            spatial_count = n // dynamics
            geometry_count = min(geometry_count, spatial_count)
    result = EnhancedSeries(ordered, Path(str(ds.filename)), spatial_count, states, header_state, geometry_count)
    result.warnings.extend(sort_warnings)
    result.messages = messages
    if philips_mr and philips_asl.label_type(ordered[0]):
        result.warnings.extend(philips_asl.enhanced_header(ordered, spatial_count, frames[-1]))
    if mr and not siemens_xa and len(ordered) > spatial_count:
        last = frames[-1]
        volumes = ordered[::spatial_count]
        last_trigger = np.float32(last.get("TriggerTime", 0))
        last_component = _local_component(last)
        varied_echo = any(abs(np.float32(f.get("EchoTime", 0))) > 0.0001
                          and np.float32(f.EchoTime) != np.float32(last.get("EchoTime", 0))
                          for f in volumes)
        labelled = bool(philips_asl.label_type(ordered[0]))
        if varied_echo or any((not labelled and np.float32(f.get("TriggerTime", 0)) != last_trigger)
                              or _local_component(f) != last_component for f in volumes):
            ordered[0]._dcm2niix_subgroup_no_magnitude = True
            ordered[0]._dcm2niix_multi_echo = varied_echo
            warning = "Philips enhanced DICOMs (hint: export as classic DICOM)"
            if philips_mr and warning not in result.warnings:
                result.warnings.append(warning)
    if mr and not siemens_xa and not getattr(ordered[0], "_dcm2niix_subgroup_no_magnitude", False):
        # readDICOMx leaves the final wire-order scalar fields in TDICOMdata
        # and accumulates every ComplexImageComponent flag across the object.
        first = ordered[0]
        first._dcm2niix_enhanced_components = {
            str(frame.get("ComplexImageComponent", "")) for frame in frames
        }
        header_fields = ["EchoTime", "RepetitionTime"]
        if not philips_asl.label_type(first):
            header_fields.append("TriggerTime")
        for field in header_fields:
            if field in frames[-1]:
                setattr(first, field, frames[-1].get(field))
    if mr:
        result.diffusion_gradients = read_gradients(ordered, spatial_count, xa_source=ds if siemens_xa else None)
        if siemens_xa and result.diffusion_gradients:
            for xa_frame in ordered:
                xa_frame._dcm2niix_xa_diffusion = True
    if sof3:
        result.warnings.append(
            f"Compressed image stored as {n} fragments: if conversion fails decompress "
            f"with gdcmconv, Osirix, dcmdjpeg or dcmjp2k {ds.filename}"
        )
    if states[0].rwv_slope != 0 and states[0].rescale_slope != 0 and result.scaling_plan().varies:
        result.warnings.append("Intensity scale/slope using 0028,1053 and 0028,1052")
    return result
