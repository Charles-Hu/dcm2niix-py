"""Subset port of nii_SaveBIDSX, json_Float and setBids.

Source console/nii_dicom_batch.cpp, commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
Output retains upstream ConversionSoftware fields for compatibility; the API
identifies this independent port. This is not a complete metadata parser.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

from ..constants import UPSTREAM_DATE
from ..dicom.filters import is_derived
from ..dicom.reader import manufacturer, protocol_name
from ..dicom.text import dcm_string, deidentification_method, json_string, private_text_bytes
from ..dicom.timing import acquisition_datetime
from ..mr.components import echo_number, expanded_image_type, image_type_text, is_multi_echo
from ..scaling.philips import ScalingState, read_scaling


def ct_metadata(
    ds: Dataset,
    anonymize: bool = True,
    scaling: ScalingState | None = None,
    precise: bool = True,
    image_comments: str = "",
) -> dict:
    modality = str(ds.get("Modality", ""))
    values: dict = {} if modality in ("", "OT", "DX", "XA", "RF", "MG", "IO") else {"Modality": modality if modality in ("CR", "US") else "CT"}

    def string(key: str, attribute: str | None = None, value: str | None = None) -> None:
        raw = ds.get(attribute or key, "") if value is None else value
        if isinstance(raw, (MultiValue, list, tuple)):
            raw = "\\".join(str(x) for x in raw)
        if str(raw):
            values[key] = str(raw)

    def number(key: str, attribute: str | None = None, divisor: float = 1) -> None:
        # Parsed DICOM values are float32; fprintf promotes them to double.
        value = float(np.float32(float(ds.get(attribute or key, 0)))) / divisor
        if value > 0:
            values[key] = float(format(value, ".6g"))

    number("MagneticFieldStrength")
    frequency = float(ds.get("ImagingFrequency", 0) or 0)
    if 0 < frequency < 9000000:
        values["ImagingFrequency"] = frequency
    string("Manufacturer", value=manufacturer(ds))
    for key, attribute in (
        ("ManufacturersModelName", "ManufacturerModelName"),
        ("InstitutionName", "InstitutionName"),
        ("InstitutionalDepartmentName", "InstitutionalDepartmentName"),
        ("InstitutionAddress", "InstitutionAddress"),
        ("DeviceSerialNumber", "DeviceSerialNumber"),
        ("StationName", "StationName"),
    ):
        string(key, attribute)
    if not anonymize:
        for name in (
            "SeriesInstanceUID",
            "StudyInstanceUID",
            "ReferringPhysicianName",
            "StudyID",
            "PatientName",
            "PatientID",
            "AccessionNumber",
        ):
            string(name)
        date = str(ds.get("PatientBirthDate", ""))
        if len(date) == 8:
            values["PatientBirthDate"] = f"{date[:4]}-{date[4:6]}-{date[6:8]}"
        string("PatientSex")
        number("PatientSize")
        number("PatientWeight")
        age = str(ds.get("PatientAge", ""))
        if age.endswith("Y"):
            values["PatientAge"] = int(age[:-1])
    if "QUADRUPED" in str(ds.get("AnatomicalOrientationType", "")):
        values["Quadruped"] = True
    for key, attribute in (
        ("BodyPart", "BodyPartExamined"),
        ("PatientPosition", "PatientPosition"),
        ("ProcedureStepDescription", "PerformedProcedureStepDescription"),
        ("SoftwareVersions", "SoftwareVersions"),
        ("StudyDescription", "StudyDescription"),
        ("SeriesDescription", "SeriesDescription"),
    ):
        string(key, attribute)
    string("ProtocolName", value=protocol_name(ds))
    for name in ("ScanningSequence", "SequenceVariant", "ScanOptions", "SequenceName"):
        string(name)
    image_type = image_type_text(ds)
    vendor = manufacturer(ds)
    type_text = ""
    if image_type:
        values["ImageType"] = expanded_image_type(ds)
    if vendor == "Siemens":
        type_text = dcm_string(private_text_bytes(ds, 0x00211175), 66).replace("\\", "_")
        if type_text:
            values["ImageTypeText"] = re.split("_+", type_text.rstrip("_"))
    if any(token in field for field in (image_type, type_text) for token in ("_DIS2D", "_DIS3D")):
        values["NonlinearGradientCorrection"] = True
    if any("_ND" in field for field in (image_type, type_text)):
        values["NonlinearGradientCorrection"] = False
    if is_derived(ds):
        values["RawImage"] = False
    method = deidentification_method(ds)
    if method:
        # The list serializer escapes quotes and controls. The source's json_StrList
        # writes these bytes literally and can produce an unreadable sidecar (D039).
        values["DeidentificationMethod"] = re.split(r"\\+", method.rstrip("\\"))
    if int(ds.SeriesNumber) > 0:
        values["SeriesNumber"] = int(ds.SeriesNumber)
    date_number, time = acquisition_datetime(ds)
    date = f"{int(date_number):08d}"
    if time > 0 and date_number > 0:
        # Exact upstream %+013.5f -> sscanf -> %02.6f, whose width is only 2.
        text = f"{time:012.5f}"
        stamp = f"{int(text[:2]):02d}:{int(text[2:4]):02d}:{float(text[4:]):02.6f}"
        values["AcquisitionTime"] = stamp
        if not anonymize:
            values["AcquisitionDateTime"] = f"{date[:4]}-{date[4:6]}-{date[6:8]}T{stamp}"
    if int(ds.get("AcquisitionNumber", 0)) > 0:
        values["AcquisitionNumber"] = int(ds.AcquisitionNumber)
    if image_comments != "\t":
        string("ImageComments")
        string("ConversionComments", value=image_comments)
    if manufacturer(ds) in ("Philips", "GE"):
        number("TriggerDelayTime", "TriggerTime")
    values.update((scaling or read_scaling(ds)).bids_fields(precise))
    if getattr(ds, "_dcm2niix_par_fieldmap_hz", False):
        values["Units"] = "Hz"
    string("ConvolutionKernel")
    number("ExposureTime", divisor=1000)
    number("XRayTubeCurrent")
    if "Exposure" in ds and np.float32(ds.get("EchoTime", 0) or 0) == 0:
        number("XRayExposure", "Exposure")
    else:
        number("SliceThickness")
        number("SpacingBetweenSlices")
    number("SAR")
    if float(ds.get("NumberOfAverages", 0)) > 1:
        number("NumberOfAverages")
    echo = echo_number(ds)
    if echo > 1 or (is_multi_echo(ds) and echo > 0):
        values["EchoNumber"] = echo
    number("EchoTime", divisor=1000)
    number("RepetitionTime", divisor=1000)
    number("InversionTime", divisor=1000)
    number("FlipAngle")
    string("CoilString", "ReceiveCoilName")
    deep = False
    details = b""
    if vendor == "Siemens":
        deep = any(token in field for field in (image_type, type_text)
                   for token in ("_DRB_", "_DRG_", "_DRS_"))
        details = private_text_bytes(ds, 0x00211176)
    elif vendor == "GE":
        details = private_text_bytes(ds, 0x004310CA)
        deep = len(details) >= 2
    elif vendor == "Philips":
        details = private_text_bytes(ds, 0x20051110)
        deep = "_AI" in dcm_string(details, 66)
    if deep:
        values["DeepLearning"] = True
        string("DeepLearningDetails", value=dcm_string(details, 256))
    number("PixelBandwidth")
    orientation = [float(format(float(np.float32(v)), ".6g")) for v in ds.ImageOrientationPatient]
    if getattr(ds, "_dcm2niix_report_orientation", True):
        values["ImageOrientationPatientDICOM"] = orientation
    if modality not in ("", "OT", "CR", "DX", "XA", "RF", "US", "MG", "IO"):
        values["BidsGuess"] = ["CT", "CT"]
    elif getattr(ds, "_dcm2niix_projection", False) and manufacturer(ds) == "GE":
        # setBidsGE has no modality guard, unlike Siemens/Philips.
        from .mr import _bids_guess

        guess = _bids_guess(ds, 1, 0, frame_slices=int(getattr(ds, "_dcm2niix_frame_count", 1)))
        if guess:
            values["BidsGuess"] = guess
    values["ConversionSoftware"] = "dcm2niix"
    values["ConversionSoftwareVersion"] = UPSTREAM_DATE
    return values


class RepeatedFields(dict):
    """Keep upstream's printed member order and the last-value mapping for API clients."""

    def __init__(self, pairs: list[tuple[str, object]]):
        super().__init__(pairs)
        self._pairs = pairs

    def source_items(self):
        last_index = {key: index for index, (key, _) in enumerate(self._pairs)}
        entries = [(key, self[key] if index == last_index[key] else value)
                   for index, (key, value) in enumerate(self._pairs) if key in self]
        entries.extend((key, value) for key, value in self.items() if key not in last_index)
        return entries


def serialize_metadata(values: dict) -> bytes:
    """Port CT fprintf layout including native C text-mode newlines."""
    from ..ge.diffusion import OverriddenCycling

    lines = ["{"]
    entries = values.source_items() if isinstance(values, RepeatedFields) else list(values.items())
    for i, (key, value) in enumerate(entries):
        if isinstance(value, OverriddenCycling):
            lines.append('\t"DiffGradientCyclingGE": "OVERRIDE",')
        suffix = "," if i < len(entries) - 1 else ""
        if key == "FrameTimesStart" and any(time < 0 for time in value):
            # nii_SaveBIDSX prints its comma before testing the negative
            # volume sentinel. Preserve the resulting trailing comma.
            stop = next(i for i, time in enumerate(value) if time < 0)
            encoded = "[\n" + ",\n".join("\t\t" + format(x, ".6g") for x in value[:stop])
            encoded += (",\n" if stop else "") + "\t]"
        elif (key == "PostLabelingDelay" and isinstance(value, list)) or key in (
            "AcquisitionVoxelSize",
            "InitialPostLabelDelay",
            "ImageOrientationPatientDICOM",
            "SliceTiming",
            "FrameTimesStart",
            "TablePosition",
            "ShimSetting",
            "DecayFactor",
            "FrameDuration",
            "FrameReferenceTime",
            "ReconMethodParameterValues",
        ):
            encoded = "[\n" + ",\n".join("\t\t" + format(x, ".6g") for x in value) + "\t]"
        elif key == "BidsGuess":
            encoded = json.dumps(value, separators=(",", ":"))
        elif key == "ImagingFrequency":
            encoded = format(value, ".10g")
        elif key in ("InjectedRadioactivity", "DoseCalibrationFactor"):
            encoded = format(value, ".8g")
        elif isinstance(value, str):
            encoded = json_string(value)
        elif isinstance(value, float):
            encoded = format(value, ".6g")
        else:
            encoded = json.dumps(value, ensure_ascii=False)
        lines.append(f'\t"{key}": {encoded}{suffix}')
    lines.append("}")
    return ("\n".join(lines) + "\n").replace("\n", os.linesep).encode("utf-8")


def write_metadata(path: Path, values: dict) -> None:
    path.write_bytes(serialize_metadata(values))
