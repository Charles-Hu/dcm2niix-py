"""Classic image date/time paths of readDICOMv in console/nii_dicom.cpp.

Upstream 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55, Chris Rorden 2014–2021,
BSD-3-Clause. See NOTICE. DICOM DT values retain local clock time, including
when a timezone suffix is present, matching the C parser's numeric prefix.
"""

import re

import numpy as np
from pydicom.dataset import Dataset


def atof_text(value: object) -> float:
    text = str(getattr(value, "original_string", value))
    match = re.match(r"\s*([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)", text)
    return float(match[1]) if match else 0.0


def acquisition_datetime(ds: Dataset) -> tuple[float, float]:
    date = atof_text(ds.get("AcquisitionDate", ""))
    time = atof_text(ds.get("AcquisitionTime", ""))
    value = ds.get("AcquisitionDateTime", "")
    combined = str(getattr(value, "original_string", value))
    eps = np.finfo(np.float32).eps
    if len(combined) > 13 and abs(np.float32(time)) <= eps and abs(np.float32(date)) <= eps:
        date = atof_text(combined[:8])
        time = atof_text(combined[8:])
    return date, time
