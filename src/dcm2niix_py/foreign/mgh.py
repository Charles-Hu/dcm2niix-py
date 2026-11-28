"""nii_saveMGH, writeMghGz and nii_uint16toFloat32 from nii_dicom_batch.cpp.

Source dcm2niix 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55, Chris Rorden
2014–2021, BSD-3-Clause. Packing follows the measured release build.
"""

import struct
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
from pydicom.dataset import Dataset

from .._platform import MACOS_ARM64
from ..exceptions import ConversionError
from ..nifti.miniz import gzip_nifti


def convert_uint16(voxels: np.ndarray, header: nib.Nifti1Header) -> np.ndarray:
    if int(header["datatype"]) != 512:
        return voxels
    data = np.empty(voxels.shape, dtype=np.float32)
    slope, intercept = header["scl_slope"], header["scl_inter"]
    for index in np.ndindex(voxels.shape):
        data[index] = np.float32(slope * voxels[index]) + intercept
    header.set_data_dtype("float32")
    header["scl_slope"], header["scl_inter"] = 1, 1
    return data


def write_mgh(
    base: Path,
    header: nib.Nifti1Header,
    voxels: np.ndarray,
    ds: Dataset,
    compress: bool,
    level: int,
    warnings: list[str],
) -> Path:
    datatype = int(header["datatype"])
    code = {2: 0, 4: 4, 8: 1, 16: 3}.get(datatype)
    if code is None:
        raise ConversionError(f"MGH format does not support NIfTI datatype {datatype}")
    dims = header["dim"]
    spacing = np.array(header["pixdim"][1:4], dtype=np.float32)
    spacing[spacing <= 0] = 1
    rows = [header[name] for name in ("srow_x", "srow_y", "srow_z")]
    direction = [row[axis] / spacing[axis] for axis in range(3) for row in rows]
    half = [np.float32(float(dims[k]) * 0.5) for k in (1, 2, 3)]
    center = [row[0] * half[0] + row[1] * half[1] + row[2] * half[2] + row[3] for row in rows]
    # nii_saveMGH swaps header, samples and footer under __LITTLE_ENDIAN__.
    # The pinned arm64 macOS slice takes this branch; the measured Windows
    # and Linux x86-64 binaries emit little-endian values.
    endian = ">" if MACOS_ARM64 else "<"
    packed = struct.pack(
        endian + "7ih15f194x",
        1,
        *dims[1:4],
        max(1, int(dims[4])),
        code,
        0,
        1,
        *spacing,
        *direction,
        *center,
    )
    data = voxels.astype(header.get_data_dtype().newbyteorder(endian), copy=False).tobytes(order="F")
    te = np.float32(ds.get("EchoTime", 0) or 0)
    if te == 0 and "Exposure" in ds:
        te = np.float32(ds.Exposure or 0)
    footer = struct.pack(
        endian + "4f",
        float(ds.get("RepetitionTime", 0) or 0),
        float(ds.get("FlipAngle", 0) or 0),
        te,
        float(ds.get("InversionTime", 0) or 0),
    )
    if compress and len(data) >= 2147483647:
        warnings.append("Saving huge image uncompressed (many GZip tools have 2 Gb limit).")
        compress = False
    path = Path(str(base) + (".mgz" if compress else ".mgh"))
    if compress:
        # writeMghGz calls Z_FINISH before passing the footer. The CRC does
        # include the footer, while total_in and the DEFLATE stream omit it.
        body = packed + data
        compressed = gzip_nifti(body, level, header_size=len(packed))
        crc = zlib.crc32(footer, zlib.crc32(body))
        path.write_bytes(compressed[:-8] + struct.pack("<II", crc, len(body)))
    else:
        path.write_bytes(packed + data + footer)
    return path
