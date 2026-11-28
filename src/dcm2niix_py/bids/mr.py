"""Scoped classic anatomical MR metadata ports from pinned dcm2niix.

Sources: console/nii_dicom.cpp::readDICOMv; console/nii_dicom_batch.cpp::
nii_SaveBIDSX, setBidsSiemens, setBidsPhilips, setBidsGE, sliceTimingSiemens2D,
checkSliceTiming, reverseSliceTiming, sliceTimingCore and dicomTimeToSec.
Commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE and
third_party_licenses/dcm2niix.txt. validate_classic_mr defines the admitted
acquisition and derived-image routes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue
from pydicom.uid import MRImageStorage

from .. import uih
from ..canon.diffusion import is_classic_canon_dwi, validate_canon_dwi
from ..dicom.enhanced import ENHANCED_MR_SOPS, PARAMETRIC_MAP
from ..dicom.numeric import binary_bytes, int_value
from ..dicom.reader import manufacturer
from ..dicom.timing import acquisition_datetime
from ..exceptions import UnsupportedInputError
from ..ge.diffusion import is_diffusion as ge_is_diffusion
from ..ge.diffusion import metadata as ge_diffusion_metadata
from ..ge.private import IGNORED_TAGS as GE_IGNORED_TAGS
from ..ge.private import PARSED_TAGS as GE_PRIVATE_TAGS
from ..ge.private import acceleration as ge_acceleration
from ..ge.private import metadata as ge_metadata
from ..ge.private import multiband as ge_multiband
from ..ge.private import phase_polarity
from ..ge.protocol import PARSED_TAGS as GE_PARSED_TAGS
from ..ge.protocol import internal_name, procedure_description, pulse_name, validate_ge
from ..ge.timing import acquisition_timing
from ..mr.components import component_flags, echo_number, expanded_image_type, is_multi_echo
from ..philips.acquisition import acquisition_metadata as philips_acquisition_metadata
from ..philips.acquisition import is_tr_array as philips_tr_array
from ..philips.acquisition import prepare_classic as prepare_philips_classic
from ..philips.acquisition import private_admitted as philips_private_admitted
from ..philips.asl import perfusion_image
from ..philips.diffusion import PRIVATE_TAGS as PHILIPS_DWI_TAGS
from ..philips.diffusion import (
    flagged_diffusion,
    is_classic_philips_dwi,
    pepolar_guess,
    validate_philips_dwi,
)
from ..scaling.philips import ScalingState
from ..siemens import xa
from ..siemens.ascii import acquisition_metadata, read_ascii, rescue_slice_times, validate_ascii
from ..siemens.classic import is_classic_csa, validate_classic_csa
from ..siemens.csa import read_csa
from ..siemens.mosaic import validate_mosaic
from ..siemens.private import (
    IGNORED_TAGS,
    PARSED_TAGS,
    coil_name,
    pat_factors,
    private_number,
    private_text,
    validate_private,
)
from .ct import RepeatedFields, ct_metadata


def _text(ds: Dataset, key: str) -> str:
    value = ds.get(key, "")
    if isinstance(value, (MultiValue, list, tuple)):
        return "\\".join(str(v) for v in value)
    return str(value)


def _enhanced_diffusion(ds: Dataset) -> bool:
    return str(ds.get("SOPClassUID", "")) in ENHANCED_MR_SOPS and (
        "MRDiffusionSequence" in ds or getattr(ds, "_dcm2niix_xa_diffusion", False)
    )


def is_secondary_anatomical(ds: Dataset) -> bool:
    # readDICOMv marks ordinary secondary MR as derived for -i y. With
    # default options it still follows the classic scalar conversion path.
    return (
        ds.get("SOPClassUID") == MRImageStorage
        and manufacturer(ds) == "Toshiba"
        and _text(ds, "ImageType").upper().split("\\") == ["DERIVED", "SECONDARY", "OTHER"]
        and _text(ds, "ScanningSequence") == "SE"
        and int(ds.get("SamplesPerPixel", 1)) == 1
    )


def validate_classic_mr(ds: Dataset) -> None:
    """Fail closed for MRI branches absent from this anatomical increment."""
    pm = str(ds.get("SOPClassUID", "")) == PARAMETRIC_MAP
    is_uih = manufacturer(ds) == "UIH"
    from ..dicom import public_diffusion

    classic_public_dwi = public_diffusion.classic_diffusion(ds)
    if classic_public_dwi:
        public_diffusion.gradient(ds)
    if is_uih:
        uih.validate(ds)
    if ds.get("Manufacturer") and not (pm or classic_public_dwi) and manufacturer(ds) not in ("Siemens", "GE", "Philips", "Canon", "Toshiba", "UIH"):
        raise UnsupportedInputError("this MR manufacturer's acquisition branches are not yet implemented")
    if str(ds.get("MRAcquisitionType", "") or "").upper() not in ("", "2D", "3D"):
        raise UnsupportedInputError("unverified classic MR acquisition type")
    # readDICOMv/nii_loadImgXL dispatch the same scalar decoder for CT and MR.
    # validate_slice performs transfer-syntax, precision and frame-count checks.
    if str(ds.file_meta.TransferSyntaxUID) not in (
        "1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2"
    ) and int(ds.get("SamplesPerPixel", 1)) != 1:
        raise UnsupportedInputError("compressed MR requires verified scalar pixels")
    for key in ("EchoTime", "RepetitionTime"):
        value = float(ds.get(key, 0) or 0)
        if not math.isfinite(value) or value < 0:
            raise UnsupportedInputError(f"unverified negative or nonfinite {key}")
    image_type = _text(ds, "ImageType").upper().split("\\")
    csa = read_csa(ds) if manufacturer(ds) == "Siemens" else None
    is_mosaic = csa is not None and csa.mosaic_slices > 1
    classic_csa = is_classic_csa(ds)
    enhanced_dwi = _enhanced_diffusion(ds)
    if csa is not None:
        if classic_csa:
            validate_classic_csa(ds, csa)
        elif not is_mosaic:
            raise UnsupportedInputError("Siemens CSA image metadata on non-mosaic MR is not yet implemented")
        else:
            validate_mosaic(ds, csa)
        validate_private(ds)
    ascii_state = read_ascii(ds)
    if ascii_state is not None:
        if manufacturer(ds) != "Siemens":
            raise UnsupportedInputError("CSA series metadata requires Siemens MR")
        validate_ascii(ds, ascii_state)
    philips_asl = perfusion_image(ds)
    if philips_asl and str(ds.get("SOPClassUID", "")) not in ENHANCED_MR_SOPS:
        prepare_philips_classic(ds)
    from ..siemens.structural import is_b1map, is_structural

    structural = is_structural(ds)
    b1map = is_b1map(ds)
    from ..ge.fieldmap import is_fieldmap

    ge_fieldmap = is_fieldmap(ds, component_flags(ds).phase_map_hz)
    philips_fieldmap = getattr(ds, "_dcm2niix_philips_enhanced_fieldmap_hz", False)
    siemens_xa = getattr(ds, "_dcm2niix_xa_multiframe", False)
    if ("DERIVED" in image_type and not (pm or structural or b1map or is_secondary_anatomical(ds))) or ("PERFUSION" in image_type and not (philips_asl or siemens_xa)) or any(v in image_type for v in (
        "LOCALIZER", "ADC", "TRACEW", "FA", "B0"
    ) if not (v == "B0" and ge_fieldmap)):
        raise UnsupportedInputError("advanced, complex, derived or localizer MR is not yet implemented")
    if "MOSAIC" in image_type and not is_mosaic:
        raise UnsupportedInputError("Siemens mosaic requires supported CSA image metadata")
    ge_epi = manufacturer(ds) == "GE"
    if ge_epi:
        validate_ge(ds)
    ge_dwi = ge_epi and ge_is_diffusion(ds)
    philips_dwi = is_classic_philips_dwi(ds)
    philips_acquisition = (philips_fieldmap or philips_asl or philips_dwi
                           or (enhanced_dwi and manufacturer(ds) == "Philips"))
    canon_dwi = is_classic_canon_dwi(ds)
    if philips_dwi:
        prepare_philips_classic(ds)
        validate_philips_dwi(ds)
    if canon_dwi:
        validate_canon_dwi(ds)
    siemens_epi = manufacturer(ds) == "Siemens" and csa is None and (
        siemens_xa or "ep2d_fid" in _text(ds, "SequenceName") or "_bold" in _text(ds, "SequenceName")
    )
    public_dwi = enhanced_dwi or philips_dwi or canon_dwi or classic_public_dwi
    if not (is_mosaic or classic_csa) and (("FMRI" in image_type and not ge_epi and not siemens_epi) or ("DIFFUSION" in image_type and not public_dwi and not ge_dwi)):
        raise UnsupportedInputError("non-mosaic diffusion/functional MR is not yet implemented")
    if not (is_mosaic or classic_csa or public_dwi or ge_epi or philips_asl or siemens_epi or is_uih) and ("EP" in _text(ds, "ScanningSequence") or _text(ds, "EchoPlanarPulseSequence").upper() == "YES"):
        raise UnsupportedInputError("EPI MR is not yet implemented")
    public_fields: tuple[str, ...] = () if ge_dwi else ("DiffusionBValue", "DiffusionGradientOrientation", "MRDiffusionSequence")
    if philips_asl and float(ds.get("DiffusionBValue", 0)) == 0 and not any(
        float(v) for v in ds.get("DiffusionGradientOrientation", [])
    ):
        public_fields = ("MRDiffusionSequence",)
    if not public_dwi and any(key in ds for key in public_fields):
        raise UnsupportedInputError("diffusion MR is not yet implemented")
    if not (public_dwi or is_mosaic or classic_csa or ge_dwi) and "DIFFUSION" in _text(ds, "AcquisitionContrast"):
        raise UnsupportedInputError("diffusion MR is not yet implemented")
    component = _text(ds, "ComplexImageComponent").upper()
    if component and component not in ("MAGNITUDE", "PHASE", "REAL", "IMAGINARY", "MIXED"):
        raise UnsupportedInputError("unknown MR component declaration is not yet implemented")
    if component == "MIXED":
        raise UnsupportedInputError("mixed MR components are not yet implemented")
    if component_flags(ds).phase_map_hz and not (ge_fieldmap or philips_fieldmap):
        raise UnsupportedInputError("MR direct fieldmap scaling branches are not yet implemented")
    if any(key in ds for key in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence",
                                "MRImageFrameTypeSequence")):
        raise UnsupportedInputError("enhanced MR metadata is not yet implemented")
    sequence = (_text(ds, "SequenceName") + " " + _text(ds, "PulseSequenceName")).lower()
    if structural:
        sequence = sequence.replace("mp2rage", "").replace("wip925", "")
    if b1map:
        sequence = sequence.replace("b1map", "")
    if ascii_state and "gre_field_mapping" in ascii_state.string("tSequenceFileName"):
        sequence = sequence.replace("fm2d", "")
    if ascii_state:
        from ..siemens.asl import sequence as asl_sequence

        asl = asl_sequence(ascii_state)
        if asl:
            sequence = sequence.replace(asl.lower(), "")
    if is_mosaic and any(word in sequence for word in ("asl", "trufi", "fl2d1", "haste",
                                                      "b1map", "b0map", "mp2rage", "wip925", "tof", "scout")):
        raise UnsupportedInputError("advanced mosaic pulse sequence is not yet implemented")
    if not is_mosaic and not classic_csa and not classic_public_dwi and not siemens_epi and any(word in sequence for word in ("ep2d", "epse", "epfid", "_diff", "resolve",
                                         "asl", "bold", "fm2d", "trufi", "fl2d1", "haste",
                                         "b1map", "b0map", "mp2rage", "wip925", "tof", "scout")):
        raise UnsupportedInputError("advanced MR pulse sequence is not yet implemented")
    for element in ds.iterall():
        if element.tag.is_private and element.tag.element >= 0x1000:
            if manufacturer(ds) == "Philips" and philips_tr_array(element):
                continue
            if is_uih and int(element.tag) in uih.PRIVATE_TAGS:
                continue
            if siemens_xa and xa.private_admitted(int(element.tag)):
                continue
            if (ds.get_item(element.tag) is element and int(element.tag) in {
                    "Philips": {0x20011013, 0x20011018, 0x20051063, 0x20051412, 0x20051110},
                    "Siemens": {0x00211175, 0x00211176} | ({0x0019100C, 0x0019100E} if classic_public_dwi else set()),
                    "GE": {0x004310CA},
            }.get(manufacturer(ds), ())):
                continue
            # (2005,1404) in a referenced procedure-step item has no readDICOMx
            # callback. This registered scalar can also occur without a Hz map.
            philips_scalar = element.tag == 0x20051404 and manufacturer(ds) == "Philips"
            if (philips_acquisition or philips_scalar) and philips_private_admitted(
                element, asl=philips_asl, fieldmap_3d=philips_fieldmap and ds.get("MRAcquisitionType") == "3D",
            ):
                continue
            if philips_dwi and int(element.tag) in PHILIPS_DWI_TAGS:
                continue
            if enhanced_dwi and manufacturer(ds) == "Philips" and int(element.tag) == 0x2001100B:
                continue
            if manufacturer(ds) == "GE" and int(element.tag) in GE_PARSED_TAGS | GE_PRIVATE_TAGS | GE_IGNORED_TAGS:
                continue
            if (is_mosaic or classic_csa) and int(element.tag) in IGNORED_TAGS | PARSED_TAGS:
                continue
            if int(element.tag) not in (0x2005100E, 0x00291010, 0x00291020):
                raise UnsupportedInputError(f"MR private acquisition tag {element.tag} is not yet implemented")
    unsupported = {"RectilinearPhaseEncodeReordering", "AcquisitionDuration", "EffectiveEchoTime"}
    if (not ds.get("AcquisitionDuration") or is_uih or siemens_xa or philips_acquisition
            or canon_dwi or (enhanced_dwi and manufacturer(ds) == "Canon")):
        unsupported.remove("AcquisitionDuration")
    if siemens_xa or manufacturer(ds) in ("GE", "Canon", "Toshiba", "Philips"):
        unsupported.remove("RectilinearPhaseEncodeReordering")
    if str(ds.get("SOPClassUID", "")) not in ENHANCED_MR_SOPS and not philips_dwi and not philips_asl:
        unsupported.update(("ParallelReductionFactorInPlane", "ParallelReductionFactorOutOfPlane",
                            "ParallelAcquisitionTechnique"))
    for key in ("ParallelReductionFactorInPlane", "ParallelReductionFactorOutOfPlane"):
        if not ds.get(key):
            unsupported.discard(key)
    if any(key in ds for key in unsupported):
        raise UnsupportedInputError("advanced MR acquisition attributes are not yet implemented")
    if "XA" in _text(ds, "SoftwareVersions") and manufacturer(ds) == "Siemens" and not siemens_xa:
        raise UnsupportedInputError("Siemens XA classic acquisition parsing is not yet implemented")
    if manufacturer(ds) == "Siemens" and any("AAHScout" in _text(ds, key)
                                              for key in ("ProtocolName", "SeriesDescription")):
        raise UnsupportedInputError("Siemens scout MR is not yet implemented")
    for key in ("MagneticFieldStrength", "InversionTime", "FlipAngle", "SAR",
                "NumberOfAverages", "PixelBandwidth", "PercentSampling", "PercentPhaseFieldOfView"):
        if key in ds and not math.isfinite(float(ds[key].value)):
            raise UnsupportedInputError(f"nonfinite MR attribute {key} is not yet implemented")


def _seconds(value: float) -> float:
    text = f"{value:+013.5f}"
    return int(text[:3]) * 3600 + int(text[3:5]) * 60 + float(text[5:])


def mr_slice_timing(slices: Sequence[Dataset], flip_z: bool = False, *,
                    spatial_slices: int | None = None, ge_diffusion_cycling: int = -1
                    ) -> tuple[list[float], int, list[str]]:
    """Classic Siemens acquisition-time branch, with source float32 casts."""
    tr = float(np.float32(slices[0].get("RepetitionTime", 0) or 0))
    if getattr(slices[0], "_dcm2niix_uih_grid", 0):
        raw_times = slices[0]._dcm2niix_uih_times
        if len(raw_times) < 2:
            return [], 0, []
        seconds = [np.float32(_seconds(float(np.float32(v)))) for v in raw_times]
        earliest = min(seconds)
        relative = [np.float32(v - earliest) for v in seconds]
        span = max(relative)
        if span == 0 or span > tr:
            raise UnsupportedInputError("UIH constant or implausible VFRAME timing requires source repair")
        if len(slices) > 1:
            other = np.asarray(slices[1]._dcm2niix_uih_times, dtype=np.float32)
            if len(other) != len(relative) or abs(float(span - (other.max() - other.min()))) > 0.0001:
                raise UnsupportedInputError("UIH first/second timing-range repair is not yet verified")
        times = [float(np.float32(_seconds(float(v)) * 1000.0)) / 1000.0 for v in relative]
        return (list(reversed(times)) if flip_z else times), 0, []
    if getattr(slices[0], "_dcm2niix_xa_multiframe", False):
        return xa.timing(slices, spatial_slices or len(slices), flip_z)
    # reportProtocolBlockGE is called by setBidsGE even for one slice.
    if manufacturer(slices[0]) == "GE":
        count = spatial_slices if spatial_slices is not None else len(slices)
        ge = acquisition_timing(slices[0], count, len(slices) // count, flip_z,
                                cycling_override=ge_diffusion_cycling)
        return [t / 1000.0 for t in ge.times], ge.multiband, ge.warnings
    csa = read_csa(slices[0])
    if csa is not None and (csa.mosaic_slices > 1 or csa.slice_times):
        from ..siemens.timing import corrected_csa

        expected_times = spatial_slices if spatial_slices is not None else len(slices)
        if csa.mosaic_slices < 2 and len(csa.slice_times) != expected_times:
            raise UnsupportedInputError("classic CSA slice-time count does not match spatial slices")
        csa, warnings = corrected_csa(slices, spatial_slices)
        assert csa is not None
        times = list(csa.slice_times)
        ascii_state = read_ascii(slices[0])
        if not times and ascii_state is not None and csa.multiband <= 1:
            times = rescue_slice_times(ascii_state, csa.mosaic_slices, tr)
        if csa.protocol_slice_number > 1:
            warnings.append("Weird CSA 'ProtocolSliceNumber' (System/Miscellaneous/ImageNumbering reversed): VALIDATE SLICETIMING AND BVECS")
            times.reverse()
        elif csa.mosaic_slices < 2 and flip_z:
            times.reverse()
        if _text(slices[0], "MRAcquisitionType").upper() == "3D":
            return [], csa.multiband, warnings
        if not times or all(abs(float(F32 - np.float32(times[0]))) <= 0.0001
                            for F32 in np.array(times, dtype=np.float32)):
            return [], csa.multiband, warnings
        return [time / 1000.0 for time in times], csa.multiband, warnings
    if _text(slices[0], "MRAcquisitionType").upper() == "3D":
        warnings = []
        if csa is not None and csa.protocol_slice_number > 1:
            warnings.append("Weird CSA 'ProtocolSliceNumber' (System/Miscellaneous/ImageNumbering reversed): VALIDATE SLICETIMING AND BVECS")
        return [], csa.multiband if csa is not None else 0, warnings
    count = spatial_slices if spatial_slices is not None else len(slices)
    if count < 2:
        return [], 0, []
    vendor = manufacturer(slices[0])
    if count > 1023 or vendor not in ("Siemens", "UIH"):
        return [], 0, []
    if vendor == "UIH" and (len(slices) < 2 * count or len(slices) % count):
        return [], 0, []
    raw = [np.float32(acquisition_datetime(ds)[1]) for ds in slices[:count]]
    multiband = (max(csa.multiband if csa is not None else 0, sum(int(t == raw[0]) for t in raw))
                 if vendor == "Siemens" else 0)
    seconds = [np.float32(_seconds(float(t))) for t in raw]
    # Source's midnight condition uses an accidentally minimum-updated maxT,
    # so never fires. Preserve this rather than adding a midnight correction.
    minimum = min(seconds)
    relative = [np.float32(t - minimum) for t in seconds]
    milliseconds = [np.float32(_seconds(float(t)) * 1000.0) for t in relative]
    warnings = []
    if csa is not None and csa.protocol_slice_number > 1:
        warnings.append("Weird CSA 'ProtocolSliceNumber' (System/Miscellaneous/ImageNumbering reversed): VALIDATE SLICETIMING AND BVECS")
    excessive_span = max(relative) > tr
    if excessive_span:
        warnings.append(f"Issue797: Check slice timing range 0..{max(relative):g}, TA= {max(relative):g}, TR={tr:g} ms)")
    if (excessive_span or max(relative) == min(relative)) and "SBRef" not in _text(slices[0], "SeriesDescription"):
        warnings.append(f"Siemens MoCo? Bogus slice timing (range -1..-1, TR={tr:g} seconds)")
    if flip_z:
        milliseconds.reverse()
    if all(abs(float(np.float32(v - milliseconds[0]))) <= 0.0001 for v in milliseconds):
        return [], multiband, warnings
    return [float(v) / 1000.0 for v in milliseconds], multiband, warnings


def _bids_guess(ds: Dataset, n_slices: int, multiband: int, *, frame_slices: int = 1) -> list[str] | None:
    vendor = manufacturer(ds)
    sequence = _text(ds, "SequenceName")
    pulse = _text(ds, "PulseSequenceName")
    scan = _text(ds, "ScanningSequence")
    variant = _text(ds, "SequenceVariant")
    te = float(np.float32(ds.get("EchoTime", 0)))
    modality = ""
    datatype = "anat"
    derived_pm = str(ds.get("SOPClassUID", "")) == PARAMETRIC_MAP and "DERIVED" in _text(ds, "ImageType")
    acq = ""
    direction_label = False
    flags = component_flags(ds)
    part_label = vendor == "Siemens" and flags.phase
    report_echo = True
    report_run = True
    local_multiecho = False
    structural = None
    derived_b1 = False
    csa = read_csa(ds)
    if vendor == "Siemens":
        sequence = sequence if len(sequence) >= 2 else pulse
        ascii_state = read_ascii(ds)
        details = ascii_state.string("tSequenceFileName") if ascii_state else ""
        if len(details) < 2:
            details = sequence
        if "b1map" in details:
            datatype, modality = "fmap", "TB1TFL"
            acq = "famp" if "FLIP ANGLE MAP" in _text(ds, "ImageType") else "anat"
            derived_b1 = "DERIVED" in _text(ds, "ImageType")
        elif "tfl" in details or "mp2rage" in details or "wip925" in details:
            from ..siemens.structural import structural_labels

            structural = structural_labels(ds)
            modality = structural.modality
        elif ((csa is not None and csa.b_value is not None) or "_diff" in details
              or "resolve" in details or "PtkSmsVB13ADwDualSpinEchoEpi" in details
              or "ep2d_stejskal_386" in details):
            datatype, modality, direction_label = "dwi", "dwi", True
            if "_SBRef" in _text(ds, "SeriesDescription"):
                modality = "sbref"
        elif any(token in details for token in ("fairest", "_asl", "_pasl", "pcasl", "PCASL")):
            datatype = "perf"
            modality = "m0scan" if "_m0" in _text(ds, "SeriesDescription") else "asl"
        elif "spcR" in pulse:
            modality = "T2w"
        elif "tse_vfl" in details:
            modality = "FLAIR" if "spcir" in details or "spcir" in sequence else "T2w"
        elif "tse" in details:
            report_echo = False
            if "tir" in sequence:
                modality = "FLAIR"
            if "tse2d" in sequence or "tse2d" in pulse:
                modality = "PDw" if te < 50 else "T2w"
        elif "gre_field_mapping" in details:
            datatype, modality = "fmap", ""
            report_echo, report_run, part_label = False, False, False
            if flags.phase:
                modality = "phasediff"
            if flags.magnitude:
                modality = f"magnitude{echo_number(ds)}"
        elif "gre" in details:
            part_label = True
            local_multiecho = echo_number(ds) > 1 or (ascii_state is not None and ascii_state.integer("lContrasts") > 1)
            modality = "MEGRE" if local_multiecho else "T2starw"
        elif "_bold" in details or "pace" in details or "FMRI" in _text(ds, "ImageType") or "ep2d_fid" in details:
            datatype, modality, direction_label = "func", "bold", True
        elif not derived_pm:
            return None
        for character in sequence:
            if character.isascii() and character.isalnum():
                acq += character
            if character.isascii() and character.isdigit():
                break
    elif vendor == "Philips":
        if n_slices < 4:
            datatype, modality = "discard", "localizer"
        elif "MP" in variant:
            modality = "T1w"
        elif (flagged_diffusion(ds) or _enhanced_diffusion(ds)) and "SK" in variant and "SE" in scan:
            datatype, modality = "dwi", "dwi"
        elif "PERFUSION" in _text(ds, "ImageType"):
            datatype, modality = "perf", "asl"
        elif pepolar_guess(ds, n_slices):
            datatype, modality, report_run = "fmap", "epi", False
        elif "SK" in variant and "SE" in scan:
            modality = "PDw" if te < 40 else "T2w"
        elif "SK" in variant and "IR" in scan:
            modality = "FLAIR"
        elif "SS" in variant and "GR" in scan:
            modality, part_label = "T2starw", True
        elif flags.phase_map_hz and "SS" in variant and "RM" in scan:
            datatype, modality = "fmap", "fieldmap" if flags.real else "magnitude"
            report_echo = False
        elif not derived_pm:
            return None
        acq = "".join(c for c in variant + scan + pulse if c.isascii() and c.isalnum())
        trigger = float(np.float32(ds.get("TriggerTime", 0)))
        if trigger > 1:
            acq += f"t{math.floor(trigger + 0.5)}"
    elif vendor == "GE":
        from ..ge.fieldmap import is_fieldmap

        pulse = internal_name(ds) or pulse_name(ds)
        procedure = procedure_description(ds, _text(ds, "PerformedProcedureStepDescription"))
        epgr = "EP\\GR" in scan or ("EP\\RM" in scan and "Gradient Echo" in procedure)
        epse = "EP\\SE" in scan or ("EP\\RM" in scan and "Spin Echo" in procedure)
        gradient = epgr or "GRE" in pulse or "Gradient Echo" in procedure
        if frame_slices < 2 and n_slices < 4:
            datatype, modality = "discard", "localizer"
        elif is_fieldmap(ds, flags.phase_map_hz):
            datatype, modality = "fmap", "fieldmap" if flags.phase_map_hz else "magnitude"
            report_echo, report_run = False, False
        elif is_multi_echo(ds) and not epgr and gradient:
            modality, part_label = "T2starw", True
        elif pulse == "EFGRE3D":
            modality = "T1w"
        elif "FSE" in pulse:
            modality = "FLAIR" if "IR" in scan else "PDw" if te < 40 else "T2w"
            report_echo = False
        elif (epse and not ge_is_diffusion(ds)) or ("fieldmap" in _text(ds, "SeriesDescription") and "EPI" in pulse):
            datatype, modality, direction_label = "fmap", "epi", True
        elif epgr:
            datatype, modality, direction_label = "func", "bold", True
        elif "EPI" in pulse and ge_is_diffusion(ds):
            datatype, modality, direction_label = "dwi", "dwi", True
        elif not derived_pm:
            return None
        if "EP\\SE" in scan or "EP\\RM" in scan:
            direction_label = True
        acq = "".join(c for c in pulse if c.isascii() and c.isalnum())
    else:
        return None
    factor = _in_plane_acceleration(ds)
    if factor > 1 and vendor in ("Siemens", "GE", "Philips"):
        acq += f"p{math.floor(factor * (10 if vendor == 'Philips' else 1) + 0.5)}"
    if multiband > 1:
        acq += f"m{multiband}"
    suffix = f"_acq-{acq}"
    if structural is not None and structural.reconstruction:
        suffix += "_rec-" + structural.reconstruction
    if direction_label:
        positive = xa.phase_positive(ds, csa.phase_positive if csa else -1)
        if vendor == "GE":
            if _text(ds, "InPlanePhaseEncodingDirection").upper().startswith("C"):
                suffix += "_dir-AP" if phase_polarity(ds) == 0 else "_dir-PA"
            else:
                suffix += "_dir-LR" if phase_polarity(ds) == 0 else "_dir-RL"
        elif _text(ds, "InPlanePhaseEncodingDirection").upper().startswith("C"):
            suffix += "_dir-AP" if positive else "_dir-PA"
        else:
            suffix += "_dir-RL" if positive else "_dir-LR"
    if report_run:
        suffix += f"_run-{int(ds.SeriesNumber)}"
    echo = echo_number(ds)
    if report_echo and (echo > 1 or local_multiecho or (is_multi_echo(ds) and echo > 0)):
        suffix += f"_echo-{echo}"
    if structural is not None and structural.inversion:
        suffix += f"_inv-{structural.inversion}"
    if part_label:
        if vendor == "GE" and flags.imaginary:
            suffix += "_part-imag"
        if vendor == "GE" and flags.real:
            suffix += "_part-real"
        if flags.phase:
            suffix += "_part-phase"
        if flags.magnitude:
            suffix += "_part-mag"
    if modality:
        suffix += "_" + modality
    return ["derived" if derived_pm or derived_b1 else datatype, suffix]


# nii_SaveBIDSX print order. Shared CT keys remain in their existing order.
_ORDER = """Modality MagneticFieldStrength ImagingFrequency Manufacturer InternalPulseSequenceName ManufacturersModelName
InstitutionName InstitutionalDepartmentName InstitutionAddress DeviceSerialNumber StationName
SeriesInstanceUID StudyInstanceUID ReferringPhysicianName StudyID PatientName PatientID AccessionNumber
PatientBirthDate PatientSex PatientSize PatientWeight PatientAge BodyPart PatientPosition
ProcedureStepDescription SoftwareVersions MRAcquisitionType StudyDescription SeriesDescription ProtocolName
ScanningSequence SequenceVariant ScanOptions SequenceName PulseSequenceName ImageType ImageTypeText
NonlinearGradientCorrection RawImage DeidentificationMethod SeriesNumber AcquisitionTime AcquisitionDateTime AcquisitionNumber ImageComments
ConversionComments TriggerDelayTime PhilipsRWVSlope PhilipsRWVIntercept PhilipsRescaleSlope
PhilipsRescaleIntercept PhilipsScaleSlope UsePhilipsFloatNotDisplayScaling Units ConvolutionKernel
ExposureTime XRayTubeCurrent XRayExposure SliceThickness SpacingBetweenSlices SAR TablePosition NumberOfAverages
EchoNumber GEEchoTime1 GEEchoTime2 EchoTime RepetitionTime MTState SpoilingState SpoilingType InversionTime FlipAngle
VariableFlipAngleFlag EchoTime1 EchoTime2 PhaseEncodingDirectionDisplayed PhaseEncodingPolarityGE GEShimSetting PrescanReuseString NumberOfDiffusionDirectionGE NumberOfDiffusionT2GE TensorFileNumberGE DiffGradientCyclingGE AveragesDouble SiemensASL PartialFourier Interpolation2D BaseResolution ShimSetting DiffusionScheme
DelayTime TxRefAmp PhaseResolution PhaseOversampling VendorReportedEchoSpacing ReceiveCoilName
ReceiveCoilActiveElements CoilString PulseSequenceDetails WipMemBlock RefLinesPE CoilCombinationMethod
CSAMTState ConsistencyInfo MatrixCoilMode RepetitionTimePreparation PostLabelingDelay ArterialSpinLabelingType NumberOfExcitations MultibandAccelerationFactor PercentPhaseFOV PercentSampling EchoTrainLength
PartialFourierDirection PartialFourierEnabled PhaseEncodingStepsNoPartialFourier PhaseEncodingSteps
FrequencyEncodingSteps PhaseEncodingStepsOutOfPlane AcquisitionMatrixPE ReconMatrixPE
BandwidthPerPixelPhaseEncode ParallelReductionFactorInPlane ParallelAcquisitionTechnique ParallelReductionFactorOutOfPlane CompressedSensingFactor DeepLearning DeepLearningDetails
WaterFatShift EstimatedEffectiveEchoSpacing EstimatedTotalReadoutTime EffectiveEchoSpacing DerivedVendorReportedEchoSpacing AcquisitionDuration TotalReadoutTime PixelBandwidth DwellTime
PhaseEncodingAxis PhaseEncodingDirection SliceTiming ImageOrientationPatientDICOM ImageOrientationText InPlanePhaseEncodingDirectionDICOM
BidsGuess ConversionSoftware ConversionSoftwareVersion""".split()


def _in_plane_acceleration(ds: Dataset) -> float:
    private = pat_factors(ds)[0] if manufacturer(ds) == "Siemens" else 0.0
    if manufacturer(ds) == "GE":
        private = ge_acceleration(ds)[0]
    if manufacturer(ds) == "UIH":
        private = uih.acceleration(ds)
    public = float(np.float32(ds.get("ParallelReductionFactorInPlane", 0)))
    return public if public > 1 and public > private else private


def mr_metadata(ds: Dataset, anonymize: bool = True, scaling: ScalingState | None = None,
                precise: bool = True, image_comments: str = "", *,
                slices: Sequence[Dataset] | None = None, flip_y: bool = True,
                flip_z: bool = False, spatial_slices: int | None = None, ge_diffusion_cycling: int = -1,
                asl_warnings: list[str] | None = None) -> dict:
    """Emit ordered standard MR fields and admitted Siemens CSA fields."""
    values = ct_metadata(ds, anonymize, scaling, precise, image_comments)
    csa = read_csa(ds)
    ascii_state = read_ascii(ds)
    if manufacturer(ds) == "Siemens" and coil_name(ds):
        values["CoilString"] = coil_name(ds)
    if manufacturer(ds) == "Siemens" and 0x0051100E in ds:
        values["ImageOrientationText"] = private_text(ds, 0x0051100E)
    if csa is not None and csa.table_position is not None:
        values["TablePosition"] = list(csa.table_position)
    if getattr(ds, "_dcm2niix_xa_multiframe", False):
        values.update(xa.metadata(ds))
    known_modality = not getattr(ds, "_dcm2niix_missing_modality", False)
    if known_modality:
        values["Modality"] = "MR"
    values.pop("BidsGuess", None)

    def number(key: str, attribute: str | None = None) -> None:
        value = float(np.float32(ds.get(attribute or key, 0)))
        if value > 0:
            values[key] = value

    number("MagneticFieldStrength")
    frequency = float(ds.get("ImagingFrequency", 0))
    if 0 < frequency < 9000000:
        values["ImagingFrequency"] = frequency
    if _text(ds, "MRAcquisitionType"):
        values["MRAcquisitionType"] = _text(ds, "MRAcquisitionType").upper()
    if _text(ds, "PulseSequenceName"):
        values["PulseSequenceName"] = _text(ds, "PulseSequenceName")
    if manufacturer(ds) == "GE":
        if internal_name(ds) in ("EPI", "EPI2"):
            values["InternalPulseSequenceName"] = internal_name(ds)
        if pulse_name(ds):
            values["PulseSequenceName"] = pulse_name(ds)
        description = procedure_description(ds, str(values.get("ProcedureStepDescription", "")))
        if description:
            values["ProcedureStepDescription"] = description
    image = _text(ds, "ImageType").replace("\\", "_")
    if image:
        values["ImageType"] = expanded_image_type(ds)
    else:
        values.pop("ImageType", None)
    if is_multi_echo(ds) and echo_number(ds) > 0:
        values["EchoNumber"] = echo_number(ds)
    if manufacturer(ds) not in ("GE", "Philips"):
        values.pop("TriggerDelayTime", None)
    mt = _text(ds, "MagnetizationTransfer").upper()
    if mt.startswith("OF"):
        values["MTState"] = True
    elif mt.startswith(("ON", "NO")):
        values["MTState"] = False
    spoiling = _text(ds, "Spoiling")
    # Source has duplicated strstr("RF") in its first condition: RF is COMBINED.
    if "RF" in spoiling:
        values.update(SpoilingState=True, SpoilingType="COMBINED")
    elif "GRADIENT" in spoiling:
        values.update(SpoilingState=True, SpoilingType="GRADIENT")
    elif not spoiling and "\\SP" in _text(ds, "SequenceVariant"):
        values["SpoilingState"] = True
    if _text(ds, "VariableFlipAngleFlag").upper().startswith("Y"):
        values["VariableFlipAngleFlag"] = True
    if ascii_state is not None:
        if component_flags(ds).phase:
            te0, te1 = ascii_state.number("alTE[0]"), ascii_state.number("alTE[1]")
            if te0 > 0 and te1 > 0:
                values["EchoTime1"], values["EchoTime2"] = te0 / 1000000.0, te1 / 1000000.0
        diffusion = (csa is not None and csa.b_value is not None) or (
            getattr(ds, "_dcm2niix_xa_multiframe", False) and _enhanced_diffusion(ds)
        )
        values.update(acquisition_metadata(ascii_state, diffusion=diffusion,
                                            mt_known="MTState" in values))
        if ascii_state.string("sCoilSelectMeas.sCoilStringForConversion") == coil_name(ds):
            values.pop("CoilString", None)
    timing, multiband, _ = mr_slice_timing(slices or [ds], flip_z, spatial_slices=spatial_slices,
                                          ge_diffusion_cycling=ge_diffusion_cycling)
    if manufacturer(ds) == "GE":
        count = spatial_slices if spatial_slices is not None else len(slices or [ds])
        ge = acquisition_timing(ds, count, len(slices or [ds]) // count, flip_z,
                                cycling_override=ge_diffusion_cycling)
        if ge.tr > 0:
            values["RepetitionTime"] = ge.tr / 1000.0
    if multiband > 1:
        values["MultibandAccelerationFactor"] = multiband
    # kPercentSampling falls through kPhaseFieldofView when the latter is absent.
    phase_fov = ds.get("PercentPhaseFieldOfView", ds.get("PercentSampling", 0))
    if float(phase_fov) > 0:
        values["PercentPhaseFOV"] = float(np.float32(phase_fov))
    number("PercentSampling")
    echo_train = int(ds.get("EchoTrainLength", 0))
    gradient_train = int_value(ds, 0x00189241) if 0x00189241 in ds else 0
    if gradient_train > 1:
        echo_train = gradient_train
    echo_train = getattr(ds, "_dcm2niix_echo_train_length", echo_train)
    if echo_train == 0 and manufacturer(ds) == "Philips" and 0x20011013 in ds:
        echo_train = int_value(ds, 0x20011013)
    if manufacturer(ds) == "UIH":
        if "gre_fsp" in _text(ds, "SequenceName"):
            echo_train = 0
        displayed = uih.text(ds, 0x00651005)
        if displayed:
            values["PhaseEncodingDirectionDisplayed"] = displayed
        duration = float(np.float32(ds.get("AcquisitionDuration", 0)))
        if duration > 0:
            values["TotalReadoutTime"] = duration / 1000.0
    if echo_train > 1:
        values["EchoTrainLength"] = echo_train
    direction = _text(ds, "PartialFourierDirection")
    if direction[:1] in ("P", "F", "S", "C"):
        values["PartialFourierDirection"] = {
            "P": "PHASE", "F": "FREQUENCY", "S": "SLICE_SELECT", "C": "COMBINATION"
        }[direction[0]]
    for key, attr in (("PhaseEncodingSteps", "NumberOfPhaseEncodingSteps"),
                      ("FrequencyEncodingSteps", "MRAcquisitionFrequencyEncodingSteps"),
                      ("PhaseEncodingStepsOutOfPlane", "MRAcquisitionPhaseEncodingStepsOutOfPlane")):
        if attr in ds:
            element = ds[attr]
            value = int_value(ds, element.tag) if attr.startswith("MRAcquisition") else int(element.value)
            if value > 0:
                values[key] = value
    if "MRAcquisitionPhaseEncodingStepsInPlane" in ds:
        steps = int_value(ds, ds["MRAcquisitionPhaseEncodingStepsInPlane"].tag)
        if steps > 0:
            values["PhaseEncodingSteps"] = steps
        else:
            values.pop("PhaseEncodingSteps", None)
    if manufacturer(ds) == "Philips" and "PhaseEncodingSteps" in values and (
        "PFF" in _text(ds, "ScanOptions") or _text(ds, "PartialFourier").startswith("Y")
    ):
        values["PartialFourierEnabled"] = "YES"
        values["PhaseEncodingStepsNoPartialFourier"] = values.pop("PhaseEncodingSteps")
    phase_lines = 0
    if "AcquisitionMatrix" in ds:
        data, endian = binary_bytes(ds, 0x00181310)
        if len(data) == 8:
            matrix = np.frombuffer(data, dtype=endian + "u2")
            phase_lines = int(matrix[2]) or int(matrix[3])
    if phase_lines < 1 and ascii_state is not None:
        phase_lines = ascii_state.integer("sKSpace.lPhaseEncodingLines")
    if phase_lines > 0:
        values["AcquisitionMatrixPE"] = phase_lines
    rc = _text(ds, "InPlanePhaseEncodingDirection")[:1].upper()
    recon = phase_lines
    grid = math.ceil(math.sqrt(csa.mosaic_slices)) if csa is not None and csa.mosaic_slices > 1 else 1
    columns, rows = int(ds.Columns) // grid, int(ds.Rows) // grid
    if getattr(ds, "_dcm2niix_uih_grid", 0):
        columns, rows, _ = uih.grid_shape(ds)
    if columns == rows or rc == "C":
        recon = rows
    elif rc == "R":
        recon = columns
    if recon > 0:
        values["ReconMatrixPE"] = recon
    if manufacturer(ds) == "Philips":
        values.update(philips_acquisition_metadata(ds, recon, echo_train))
        flags = component_flags(ds)
        if flags.phase_map_hz and flags.real:
            values["Units"] = "Hz"
    if rc in ("C", "R"):
        if values.get("MRAcquisitionType") != "3D":
            polarity = xa.phase_positive(ds, csa.phase_positive if csa else -1)
            if manufacturer(ds) == "UIH":
                polarity = uih.polarity(ds)
            if manufacturer(ds) == "GE" and phase_polarity(ds) >= 0:
                polarity = 1 if phase_polarity(ds) == 0 else 0
            if polarity < 0:
                values["PhaseEncodingAxis"] = "j" if rc == "C" else "i"
            else:
                axis = "j" if rc == "C" else "i"
                negative = (polarity == 0 and rc != "C") or (rc == "C" and polarity == int(flip_y))
                values["PhaseEncodingDirection"] = axis + ("-" if negative else "")
        values["InPlanePhaseEncodingDirectionDICOM"] = "COL" if rc == "C" else "ROW"
    if timing:
        values["SliceTiming"] = timing
    # setBids precedes sliceTimingCore, so the inferred simultaneous-slice
    # multiband count is absent from BidsGuess's acquisition suffix.
    acceleration = _in_plane_acceleration(ds)
    if ascii_state is not None and ascii_state.integer("sPat.lAccelFactPE") > 0:
        acceleration = ascii_state.integer("sPat.lAccelFactPE")
    bandwidth = private_number(ds, 0x00191028) if manufacturer(ds) == "Siemens" else 0.0
    if getattr(ds, "_dcm2niix_xa_multiframe", False) and xa.BANDWIDTH in ds:
        bandwidth = float(ds[xa.BANDWIDTH].value)
    if bandwidth == 0 and csa is not None:
        bandwidth = csa.bandwidth_per_pixel_phase
    if bandwidth > 0:
        values["BandwidthPerPixelPhaseEncode"] = bandwidth
        if recon > 0:
            effective = 1.0 / (bandwidth * recon)
            values["EffectiveEchoSpacing"] = effective
            factor = 1.0
            oversampling = ascii_state.number("sKSpace.dPhaseOversamplingForDialog") if ascii_state else 0
            if acceleration > 1:
                factor /= acceleration
            if oversampling > 0:
                factor *= 1.0 + oversampling
            derived = np.float32(bandwidth * factor * recon)
            values["DerivedVendorReportedEchoSpacing"] = float(np.float32(np.float32(1) / derived))
            values["TotalReadoutTime"] = effective * (recon - 1.0)
    technique = _text(ds, "ParallelAcquisitionTechnique")
    if acceleration > 1 and manufacturer(ds) == "Philips" and "CSENSE" in technique:
        values["CompressedSensingFactor"] = acceleration
    else:
        if acceleration > 1:
            values["ParallelReductionFactorInPlane"] = acceleration
        if technique:
            values["ParallelAcquisitionTechnique"] = technique
    if manufacturer(ds) != "Siemens":
        through_plane_public = float(np.float32(ds.get("ParallelReductionFactorOutOfPlane", 0)))
        if through_plane_public > 1:
            values["ParallelReductionFactorOutOfPlane"] = through_plane_public
    if manufacturer(ds) == "Siemens" and private_number(ds, 0x00191018) > 0:
        values["DwellTime"] = private_number(ds, 0x00191018) * 1E-9
    if ascii_state is not None:
        through_plane = ascii_state.integer("sPat.lAccelFact3D")
        total = ascii_state.number("sPat.dTotalAccelFact")
        if through_plane > 1:
            values["ParallelReductionFactorOutOfPlane"] = through_plane
        if ascii_state.integer("sPat.ucPATMode", -1) == 256 and total > max(1, acceleration * through_plane):
            values["CompressedSensingFactor"] = total
    if manufacturer(ds) == "GE":
        private_values = ge_metadata(ds, recon, phase_lines, acceleration if acceleration > 0 else 1)
        if "ShimSetting" in private_values:
            private_values["GEShimSetting"] = private_values.pop("ShimSetting")
        values.update(private_values)
        values.update(ge_diffusion_metadata(ds, ge_diffusion_cycling))
        from ..ge.fieldmap import metadata as fieldmap_metadata

        fieldmap_values = fieldmap_metadata(ds, component_flags(ds).phase_map_hz)
        if "GEEchoTime1" in fieldmap_values:
            values.pop("EchoTime", None)
        values.update(fieldmap_values)
    if manufacturer(ds) in ("Canon", "Toshiba") or getattr(ds, "_dcm2niix_xa_multiframe", False):
        number("AcquisitionDuration")
    initial_mb = ge_multiband(ds) if manufacturer(ds) == "GE" else csa.multiband if csa else 0
    guess = _bids_guess(
        ds, len(slices) if slices else 1, initial_mb,
        frame_slices=int(getattr(ds, "_dcm2niix_source_frame_count", 1)),
    )
    if guess and (known_modality or manufacturer(ds) == "GE"):
        values["BidsGuess"] = guess
    if not known_modality:
        for field in ("AcquisitionMatrixPE", "ReconMatrixPE", "MultibandAccelerationFactor", "TxRefAmp", "PhaseResolution"):
            values.pop(field, None)
    asl_pairs = []
    if ascii_state:
        from ..siemens import asl

        sequence = asl.sequence(ascii_state)
        if sequence:
            volumes = max(1, len(slices or [ds]) // (spatial_slices or 1))
            asl_pairs = asl.metadata(ds, ascii_state, sequence, volumes,
                                     asl_warnings if asl_warnings is not None else [])
            tr = float(np.float32(ds.get("RepetitionTime", 0) or 0))
            if tr and sequence in ("ep2d_pcasl", "tgse_pcasl", "to_ep2d_VEPCASL"):
                values["RepetitionTimePreparation"] = tr
    aliases = {"CSAMTState": "MTState", "GEShimSetting": "ShimSetting",
               "GEEchoTime1": "EchoTime1", "GEEchoTime2": "EchoTime2"}
    pairs = []
    for key in _ORDER:
        if key == "SiemensASL":
            pairs.extend(asl_pairs)
        elif key in values:
            pairs.append((aliases.get(key, key), values[key]))
    return RepeatedFields(pairs) if asl_pairs else dict(pairs)
