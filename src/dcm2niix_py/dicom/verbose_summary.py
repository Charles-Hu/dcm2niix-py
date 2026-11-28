"""Header summary printed by console/nii_dicom.cpp::readDICOMx before frame sorting.

Source commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause, see NOTICE.
"""

from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset

from ..exceptions import UnsupportedInputError
from ..foreign.jnifti import pixel_offset
from ..ge import diffusion as ge_diffusion
from ..ge.private import binary_value, locations_in_acquisition
from ..mr.components import component_flags, echo_number
from ..philips import diffusion as philips_diffusion
from ..siemens.csa import CSAState, read_csa
from ..siemens.private import coil_name, private_number, private_vector
from .grouping import crc32_text
from .identifiers import signed32
from .numeric import string_int_value
from .reader import manufacturer


def _numbers(values, separator: str) -> str:
    return separator.join(f"{float(np.float32(v)):g}" for v in values)


def _macro(group: Dataset, key: str) -> Dataset:
    items = group.get(key)
    return items[0] if items else Dataset()


def _geometry(ds: Dataset, vendor: str):
    position = ds.get("ImagePositionPatient")
    orientation = ds.get("ImageOrientationPatient", ds.get("ImageOrientation", (0,) * 6))
    measures = ds
    end = None
    highest = 0
    for group in (*ds.get("SharedFunctionalGroupsSequence", []), *ds.get("PerFrameFunctionalGroupsSequence", [])):
        plane = _macro(group, "PlanePositionSequence").get("ImagePositionPatient")
        if position is None:
            position = plane
        orientation = _macro(group, "PlaneOrientationSequence").get("ImageOrientationPatient", orientation)
        if "PixelMeasuresSequence" in group:
            measures = _macro(group, "PixelMeasuresSequence")
        content = _macro(group, "FrameContentSequence")
        index = int(content.get("InStackPositionNumber", 0))
        if (vendor in ("Philips", "Canon", "Hitachi", "Bruker", "") and index > 0
                and plane is not None and "DimensionIndexValues" in content):
            if index == 1:
                position = plane
            if index >= highest:
                highest, end = index, plane
    if position is None:
        position = (float("nan"),) * 3
    return position, end, orientation, measures


def _diffusion(ds: Dataset, vendor: str, csa: CSAState | None):
    if csa is not None and csa.b_value is not None:
        return True, (csa.b_value, *csa.diffusion_vector)
    if vendor == "Siemens" and 0x0019100C in ds:
        vector = private_vector(ds, 0x0019100E) if 0x0019100E in ds else [0.0] * 3
        b = private_number(ds, 0x0019100C)
        return True, (0 if all(v < -1 for v in vector) else b, *vector)
    if vendor == "GE" and 0x00431039 in ds:
        return True, ge_diffusion.gradient(ds)
    if vendor == "UIH" and 0x00651009 in ds:
        from ..uih import diffusion_vector

        return True, diffusion_vector(ds)
    if vendor == "Philips" or "DiffusionBValue" in ds:
        return philips_diffusion.gradient(ds)
    return False, (0, 0, 0, 0)


def _acquisition(ds: Dataset, vendor: str, measures: Dataset) -> list[str]:
    offset = pixel_offset(ds)
    cols, rows = int(ds.get("Columns", 1)), int(ds.get("Rows", 1))
    frames = frame_count = int(ds.get("NumberOfFrames", 1) or 1)
    volumes = 1
    locations = int(ds.get("NumberOfSlices", 0) or 0)
    private = 0
    if vendor == "GE":
        locations, _ = locations_in_acquisition(ds)
    elif vendor == "Philips" and 0x20011018 in ds:
        private = int(binary_value(ds, 0x20011018, "H"))
        locations = locations or private
    if frames > 1:
        groups = (*ds.get("SharedFunctionalGroupsSequence", []), *ds.get("PerFrameFunctionalGroupsSequence", []))
        content = [ds, *(_macro(group, "FrameContentSequence") for group in groups)]
        temporal = [int(item.TemporalPositionIndex) for item in content if "TemporalPositionIndex" in item]
        dynamic = string_int_value(ds, 0x20011081)
        if dynamic < 1 and temporal:
            dynamic = max(temporal) - min(temporal) + 1
        if private > 0 and frames % private == 0:
            volumes, frames = frames // private, private
        elif dynamic > 1 and frames % dynamic == 0:
            volumes, frames = dynamic, frames // dynamic
        if volumes < 2 and vendor in ("Philips", "Canon", "Hitachi", "Bruker", ""):
            stack = max(int(item.get("InStackPositionNumber", 0)) for item in content)
            if stack > 1 and frames % stack == 0:
                volumes, frames = frames // stack, stack
        if private > 0 and frame_count % private:
            volumes, frames = frames // private, private
    spacing_y, spacing_x = measures.get("PixelSpacing", (1, 1))
    dz = np.float32(measures.get("SpacingBetweenSlices", 0) or 0)
    if dz <= 0:
        dz = np.float32(measures.get("SliceThickness", 1) or 0)
    if dz < np.finfo(np.float32).eps:
        dz = np.float32(1)
    mm = _numbers((spacing_x, spacing_y, dz), "x")
    valid = offset > 144 and cols > 1 and rows > 1 and ds.get("PhotometricInterpretation") != "PALETTE COLOR"
    csa = read_csa(ds) if vendor == "Siemens" else None
    coil = coil_name(ds) if vendor == "Siemens" else str(ds.get("ReceiveCoilName", ""))
    if not coil and csa is not None and csa.coil_number > 0:
        coil = str(csa.coil_number)
    crc = signed32(crc32_text(coil))
    flags = component_flags(ds)
    dti, vector = _diffusion(ds, vendor, csa)
    image = int(ds.get("InstanceNumber", 1) or 0)
    if ds.get("Modality") == "PT" and int(ds.get("ImageIndex", 0) or 0) > 0:
        image = int(ds.ImageIndex)
    te = ds.get("EchoTime", 0) or ds.get("EffectiveEchoTime", 0) or ds.get("Exposure", 0) or 0
    tr = np.float32(ds.get("RepetitionTime", 0) or 0)
    if vendor == "GE":
        delay = np.float32(binary_value(ds, 0x0043107C, "f") * 1000)
        if delay > 0:
            tr += delay
    is3d = str(ds.get("MRAcquisitionType", ""))[:2].upper() == "3D"
    little = ds.file_meta.get("TransferSyntaxUID") != "1.2.840.10008.1.2.2"
    line = (
        f" acq {int(ds.get('AcquisitionNumber', 0) or 0)} img {image} ser {int(ds.get('SeriesNumber', -1) or 0)} "
        f"dim {cols}x{rows}x{frames}x{volumes} mm {mm} offset {offset} loc {locations} valid {int(valid)} "
        f"ph {int(flags.phase)} mag {int(flags.magnitude)} nDTI {int(dti)} 3d {int(is3d)} "
        f"bits {int(ds.get('BitsAllocated', 0) or 0)} littleEndian {int(little)} "
        f"echo {echo_number(ds)} coilCRC {crc} TE {_numbers((te,), '')} TR {_numbers((tr,), '')}"
    )
    if vector[0] > 0:
        return [line, " DWI bxyz " + _numbers(vector, " ")]
    return [line]


def verbose_summary(ds: Dataset, path: Path) -> list[str]:
    """Describe source header state at the point preceding dimension-index sorting."""
    lines = [f"DICOM file: {path}"]
    vendor = manufacturer(ds)
    position, end, orientation, measures = _geometry(ds, vendor)
    lines.append(" patient position (0020,0032)\t" + _numbers(position, "\t"))
    if end is not None:
        lines.append(" patient position end (0020,0032)\t" + _numbers(end, "\t"))
    lines.append(" orient (0020,0037)\t" + _numbers(orientation, "\t"))
    # Enhanced MR can accumulate timing, coil and diffusion state from private
    # or per-frame macros. Keep the known geometry while these fields are unqualified.
    if ("PerFrameFunctionalGroupsSequence" in ds and ds.get("Modality") != "CT"
            or ds.get("Modality") not in ("CT", "MR", "PT")):
        return lines
    try:
        lines.extend(_acquisition(ds, vendor, measures))
    except UnsupportedInputError:
        # A diagnostic-only, unqualified private callback must not block conversion.
        pass
    return lines
