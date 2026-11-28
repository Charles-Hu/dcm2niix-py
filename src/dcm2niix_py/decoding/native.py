"""Single-frame, scalar integer branches of console/nii_dicom.cpp.

Source functions are headerDcm2Nii, nii_loadImgCore, nii_loadImgXL,
conv1bit16bit and conv12bit16bit.

The mask and range passes port nii_mask12bit, int12toint16, nii_scale16bitSigned,
nii_scale16bitUnsigned, nii_check16bitUnsigned and nii_storeIntegerScaleFactor
from console/nii_dicom_batch.cpp. Target commit for both source files:
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

import struct

import nibabel as nib
import numpy as np
from pydicom.dataset import Dataset

from ..exceptions import ConversionError, UnsupportedInputError
from .charls_openjpeg import JPEG_2000, JPEG_LS, decode_scalar_frame
from .color import assemble_rgb
from .encapsulation import single_fragment
from .floating import FLOAT_WIDTHS, assemble_float, pixel_keyword
from .jpeg_baseline import JPEG_BASELINE, baseline_file_tail, decode_jpeg_baseline
from .jpeg_lossless import JPEG_LOSSLESS, decode_jpeg_lossless
from .rle import PMSCT_PRIVATE_PIXEL, PMSCT_RLE1, RLE_LOSSLESS, decode_pmsct, decode_rle


def _unpack_native(payload: bytes, count: int, allocated: int) -> bytes:
    """conv1bit16bit / conv12bit16bit. Both expand into the source buffer backwards."""
    if allocated == 1:
        expanded = bytearray(count)
        expanded[: len(payload)] = payload
        for i in range(count - 1, -1, -1):
            expanded[i] = (expanded[i >> 3] >> (i % 8)) & 1
    else:
        expanded = bytearray(2 * count)
        expanded[: len(payload)] = payload
        for i in range(count - 1, -1, -1):
            offset = (3 * i) // 2
            if i % 2 == 0:
                value = (expanded[offset + 1] + (expanded[offset] << 8)) >> 4
            else:
                # This word uses both bytes without a 12-bit mask in the source.
                value = expanded[offset] + (expanded[offset + 1] << 8)
            expanded[2 * i] = value & 0xFF
            expanded[2 * i + 1] = value >> 8
    return bytes(expanded)


def assemble(
    slices: list[Dataset], warnings: list[str] | None = None, *, bids_only: bool = False
) -> np.ndarray:
    """Load the probe image alone for BIDS-only, otherwise the entire stack."""
    first = slices[0]
    images = slices[:1] if bids_only else slices
    key = pixel_keyword(first)
    integer_keys = ("PixelData", PMSCT_PRIVATE_PIXEL)
    accepted_keys = integer_keys if key in integer_keys else (key,)
    if any(pixel_keyword(ds) not in accepted_keys for ds in images[1:]):
        raise UnsupportedInputError("mixed integer and floating pixel data elements are unverified")
    if key in FLOAT_WIDTHS:
        return assemble_float(images, key)
    if int(first.get("SamplesPerPixel", 1)) == 3:
        return assemble_rgb(images)
    allocated = int(first.BitsAllocated)
    signed = bool(first.PixelRepresentation)
    stored = int(first.BitsStored)
    # headerDcm2Nii makes this choice even for signed eight-bit or unsigned
    # 32-bit input. The original reads the stored bits with the chosen dtype.
    dtype: np.dtype
    if allocated in (1, 8):
        dtype, word = np.dtype("u1"), "B"
    elif allocated == 12:
        dtype, word = np.dtype("<i2"), "h"
    elif allocated == 16:
        dtype, word = (np.dtype("<i2"), "h") if signed or 0 < stored < 16 else (np.dtype("<u2"), "H")
    elif allocated == 32:
        dtype, word = np.dtype("<i4"), "i"
    else:
        raise UnsupportedInputError(f"native integer pixel width {allocated} is not implemented")
    data = np.empty((int(first.Columns), int(first.Rows), len(images)), dtype=dtype)
    warning = "Support for images that allocate 1 bits is experimental"
    if allocated == 1 and warnings is not None and len(images) > 1:
        # saveDcm2NiiCore probes the first image, then reloads the whole stack.
        warnings.append(warning)
    for z, ds in enumerate(images):
        count = int(ds.Rows) * int(ds.Columns)
        syntax = str(ds.file_meta.TransferSyntaxUID)
        payload = bytes(ds[pixel_keyword(ds) or "PixelData"].value)
        if syntax == RLE_LOSSLESS:
            payload = decode_rle(payload, count, allocated)
        elif syntax == PMSCT_RLE1:
            if PMSCT_PRIVATE_PIXEL not in ds:
                payload = bytes(single_fragment(payload, "PMSCT_RLE1"))
            payload = decode_pmsct(payload, count, allocated, str(ds.filename))
        elif syntax in JPEG_LOSSLESS:
            payload = decode_jpeg_lossless(payload, int(ds.Rows), int(ds.Columns), allocated)
        elif syntax == JPEG_BASELINE:
            payload = decode_jpeg_baseline(
                payload, int(ds.Rows), int(ds.Columns), tail=baseline_file_tail(ds)
            )
        elif syntax in JPEG_LS or syntax in JPEG_2000:
            payload = decode_scalar_frame(
                syntax, payload, int(ds.Rows), int(ds.Columns), allocated, filename=ds.filename
            )
        expected = (allocated * count + 7) // 8
        # DICOM pads an odd-length value field to an even length. Upstream
        # reads exactly the image size; the pad byte is not a sample.
        if getattr(ds, "_dcm2niix_default_dimensions", False) and syntax in (
            "1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2"
        ):
            # Direct file conversion reads the byte count from header dimensions.
            payload = payload[:expected]
        if len(payload) != expected and not (expected % 2 and len(payload) == expected + 1):
            raise ConversionError(f"pixel payload length {len(payload)} != expected {expected}")
        endian = ">" if syntax == "1.2.840.10008.1.2.2" else "<"
        payload = payload[:expected]
        if allocated in (1, 12):
            payload = _unpack_native(payload, count, allocated)
        if allocated == 1 and warnings is not None:
            warnings.append(warning)
        values = struct.iter_unpack(endian + word, payload)
        for y in range(int(ds.Rows)):
            for x in range(int(ds.Columns)):
                data[x, y, z] = next(values)[0]
    return data


def apply_integer_range(
    voxels: np.ndarray,
    header: nib.Nifti1Header,
    first: Dataset,
    mode: str = "o",
    messages: list[str] | None = None,
) -> np.ndarray:
    """Perform the post-PhilipsPrecise passes from saveDcm2NiiCore.

    The twelve-bit pass always runs for a 12-stored/16-allocated INT16 image.
    Upstream does not apply this pass to other widths or to converted FLOAT32
    data. Return the resulting array (including possible signed reinterpretation).
    """
    if mode not in ("o", "n", "y"):
        raise ValueError("integer range must be o, n or y")
    if voxels.dtype not in (np.dtype("<i2"), np.dtype("<u2")):
        return voxels
    if int(first.BitsAllocated) == 16 and int(first.BitsStored) == 12 and voxels.dtype.kind == "i":
        signed = bool(first.PixelRepresentation)
        for index in np.ndindex(voxels.shape):
            word = int(voxels[index])
            voxels[index] = (word & 4095) - ((word & 2048) << 1) if signed else word & 4095
    if mode == "o" or (mode == "n" and voxels.dtype.kind == "i"):
        return voxels
    maximum = minimum = int(voxels.flat[0])
    for sample in voxels.flat:
        value = int(sample)
        if value > maximum:
            maximum = value
        if value < minimum:
            minimum = value
    if mode == "n":
        if maximum <= 32767:
            header.set_data_dtype(np.dtype("<i2"))
            if messages is not None:
                messages.append(
                    "UINT16->INT16 Future release will change default. github.com/rordenlab/dcm2niix/issues/338"
                )
            return voxels.view("<i2")
        return voxels
    # The C source divides by max16 even before substituting abs(min16).
    # A maximum of zero has no defined C result.
    if maximum == 0:
        raise UnsupportedInputError(
            "16-bit maximum of zero under -l y has no defined upstream scale"
        )
    if voxels.dtype.kind == "i":
        denominator = max(maximum, abs(minimum))
        target = 32000
    else:
        denominator = maximum
        target = 64000
    scale = target // denominator
    if scale < 2:
        return voxels
    header["scl_slope"] = np.float32(header["scl_slope"]) / np.float32(scale)
    for index in np.ndindex(voxels.shape):
        voxels[index] = int(voxels[index]) * scale
    if messages is not None:
        if voxels.dtype.kind == "i":
            messages.append(f"Maximizing 16-bit range: raw {minimum}..{maximum} is{scale}")
        else:
            messages.append(f"Maximizing 16-bit range: raw max {maximum} is{scale}")
    description = bytes(header["descrip"]).split(b"\0", 1)[0] + f" is{scale}".encode("ascii")
    if len(description) < 80:
        header["descrip"] = description
    return voxels
