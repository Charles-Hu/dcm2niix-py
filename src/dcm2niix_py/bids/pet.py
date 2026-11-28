"""Classic PET nii_SaveBIDSX/setBids source branches, without unit corrections.

Source: console/nii_dicom_batch.cpp, commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
Reconstruction strings, substring searches and float32 parsing preserve source
quirks. TracerRadionuclide parsing is commented out in the pinned upstream.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

from ..dicom.layout import VolumeTiming, same_position
from ..dicom.pet import isotope_fields
from ..dicom.reader import manufacturer
from ..dicom.timing import acquisition_datetime
from ..exceptions import UnsupportedInputError
from ..scaling.philips import ScalingState
from .ct import ct_metadata


def reconstruction_fields(method: str) -> dict:
    specific = (
        ("PSF+TOF3i21s", "Point-Spread Function + Time Of Flight"),
        ("PSF TOF 3D OSEM", "Point-Spread Function 3D Time Of Flight"),
        ("OP-OSEM", "Ordinary Poisson - Ordered Subset Expectation Maximization"),
        (
            "OSEM3D-OP-PSF",
            "Ordinary Poisson 3D Ordered Subset Expectation Maximization + Point-Spread Function",
        ),
        ("LOR-RAMLA", "Line Of Response - Row Action Maximum Likelihood"),
        ("3D-RAMLA", "3D Row Action Maximum Likelihood"),
        ("3DRP", "3DRP"),
        ("3D Kinahan-Rogers", "3D Kinahan-Rogers"),
    )
    name = next((value for token, value in specific if token in method), "")
    if not name:
        parts = []
        if "OSEM" in method:
            parts.append("Ordered Subset Expectation Maximization")
        elif "OS" in method:
            parts.append("Ordered Subset")
        for token, value in (
            ("LOR", "Line Of Response"),
            ("RAMLA", "Row Action Maximum Likelihood"),
            ("OP", "Ordinary Poisson"),
            ("PSF", "Point-Spread Function modelling"),
            ("TOF", "Time Of Flight"),
            ("TF", "Time Of Flight"),
            ("VPHD", "VUE Point HD"),
            ("VPFX", "VUE Point HD using Time Of Flight"),
            ("Q.Clear", "VUE Point HD with regularization (smoothing)"),
            ("BLOB", "3D spherically symmetric basis function"),
            ("FilteredBackProjection", "Filtered Back Projection"),
            ("3DRP", "3D Kinahan-Rogers"),
        ):
            if token in method:
                parts.append(value)
        name = " ".join(parts)
    fields: dict = {"ReconMethodName": name} if name else {}
    ends_s = method.endswith("s")
    iterations = max(
        (i for i in range(1, 33) if (f"{i}i" if ends_s else f"i{i}") in method), default=0
    )
    subsets = max(
        (i for i in range(1, 32) if (f"{i}s" if ends_s else f"s{i}") in method), default=0
    )
    if subsets > 0 and iterations > 0:
        fields["ReconMethodParameterLabels"] = ["subsets", "iterations"]
        fields["ReconMethodParameterValues"] = [subsets, iterations]
    return fields


def pet_metadata(
    ds: Dataset,
    anonymize: bool = True,
    scaling: ScalingState | None = None,
    precise: bool = True,
    image_comments: str = "",
    *,
    slices: Sequence[Dataset] | None = None,
    spatial_slices: int | None = None,
    timing: VolumeTiming | None = None,
) -> dict:
    slices = slices if slices is not None else [ds]
    spatial = spatial_slices or len(slices)
    volumes = len(slices) // spatial
    timing = timing or VolumeTiming()
    base = ct_metadata(ds, anonymize, scaling, precise, image_comments)
    base["Modality"], base["BidsGuess"] = "PT", ["PET", "PET"]
    pet: dict = {}
    isotope = isotope_fields(ds)
    for name in ("Radiopharmaceutical", "RadionuclidePositronFraction", "InjectedRadioactivity"):
        value = isotope.get(name, "" if name == "Radiopharmaceutical" else 0)
        if isinstance(value, str) and value or isinstance(value, float) and value > 0:
            pet[name] = value
    if "InjectedRadioactivity" in pet:
        pet["InjectedRadioactivityUnits"] = "MBq"
    if manufacturer(ds) == "GE" and 0x0009103A in ds:
        value = float(np.float32(ds[0x0009103A].value))
        if value > 0:
            pet["InjectedVolume"] = value
    half_life = isotope.get("RadionuclideHalfLife", 0)
    if isinstance(half_life, float) and half_life > 0:
        pet["RadionuclideHalfLife"] = half_life
    dose = float(np.float32(ds.get("DoseCalibrationFactor", 0)))
    if dose > 0:
        pet["DoseCalibrationFactor"] = dose
    for name in (
        "ConvolutionKernel",
        "Units",
        "DecayCorrection",
        "AttenuationCorrectionMethod",
        "ReconstructionMethod",
    ):
        raw = ds.get(name, "")
        value = (
            "\\".join(str(item) for item in raw)
            if isinstance(raw, (MultiValue, list, tuple))
            else str(raw)
        )
        if value:
            pet[name] = value
    pet.update(reconstruction_fields(pet.get("ReconstructionMethod", "")))
    scatter = float(np.float32(ds.get("ScatterFractionFactor", 0)))
    if scatter > 0:
        pet["ScatterFraction"] = scatter
    first_positions = [item for item in slices if same_position(ds, item)]
    decay = [float(np.float32(item.get("DecayFactor", 0))) for item in first_positions]
    first_decay = float(np.float32(ds.get("DecayFactor", 0)))
    if timing.onsets is not None and decay and decay[0] >= 0:
        pet["DecayFactor"] = decay
    elif first_decay > 0:
        pet["DecayFactor"] = [first_decay]
    if timing.onsets is not None and volumes > 1:
        pet["FrameTimesStart"] = timing.onsets
    elif first_decay > 0 and volumes == 1:
        pet["FrameTimesStart"] = [0]
    duration = [float(np.float32(item.get("ActualFrameDuration", -1))) for item in first_positions]
    references = [float(np.float32(item.get("FrameReferenceTime", -1))) for item in first_positions]
    if len(slices) > 1 and duration and duration[0] >= 0:
        if any(value < 0 for value in duration):
            raise UnsupportedInputError(
                "partially missing PET frame durations produce unverified malformed source JSON"
            )
        tr = float(np.float32(ds.get("RepetitionTime", 0)))
        pet["FrameDuration"] = [
            (tr if abs(value) <= 0.0001 and tr > 0 else value) / 1000.0 for value in duration
        ]
        base.pop("RepetitionTime", None)
    if volumes > 1 and references and references[0] >= 0 and any(value != references[0] for value in references):
        if any(value < 0 for value in references):
            raise UnsupportedInputError(
                "partially missing PET reference times produce unverified malformed source JSON"
            )
        pet["FrameReferenceTime"] = [value / 1000.0 for value in references]
    if manufacturer(ds) == "GE" and 0x0009108F in ds:
        size = float(np.float32(ds[0x0009108F].value))
        if not np.isnan(size):
            pet["ReconFilterSize"] = size
    acquisition = acquisition_datetime(ds)[1]
    if acquisition > 0:
        clock = int(acquisition)
        pet["TimeZero"] = f"{clock // 10000:02d}:{clock // 100 % 100:02d}:{clock % 100:02d}"
    # Isotope/timing output precedes CT exposure and MRI geometry metadata.
    before = {
        "ConvolutionKernel",
        "ExposureTime",
        "XRayTubeCurrent",
        "XRayExposure",
        "SliceThickness",
        "SpacingBetweenSlices",
        "SAR",
        "NumberOfAverages",
        "EchoNumber",
        "EchoTime",
        "RepetitionTime",
        "InversionTime",
        "FlipAngle",
        "CoilString",
        "PixelBandwidth",
        "ImageOrientationPatientDICOM",
    }
    result: dict = {}
    inserted = False
    for key, value in base.items():
        if not inserted and key in before:
            result.update(pet)
            inserted = True
        if key != "ConvolutionKernel":
            result[key] = value
    if timing.original_repetition_key and timing.original_repetition_seconds > 0:
        key = timing.original_repetition_key
        # Place the prior TR after the optional current TR/EchoTime, before TI.
        reordered: dict = {}
        inserted = False
        for name, value in result.items():
            if not inserted and name in (
                "InversionTime",
                "FlipAngle",
                "CoilString",
                "PixelBandwidth",
                "ImageOrientationPatientDICOM",
            ):
                reordered[key] = timing.original_repetition_seconds
                inserted = True
            reordered[name] = value
        result = reordered
    return result
