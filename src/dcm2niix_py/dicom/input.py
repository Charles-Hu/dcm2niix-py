"""File recognition from isDICOMfile and transfer selection from readDICOMv.

Source: console/nii_dicom.cpp and console/nii_dicom_batch.cpp (nii_loadDirCore,
is_fileexists and is_fileNotDir), dcm2niix v1.0.20241211, commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

if sys.platform == "win32":
    from pathlib import WindowsPath as _NativePath
else:
    from pathlib import PosixPath as _NativePath

from pydicom.dataset import Dataset
from pydicom.filereader import read_file_meta_info
from pydicom.uid import (
    DeflatedExplicitVRLittleEndian,
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
)

from ..decoding.charls_openjpeg import JPEG_2000, JPEG_LS
from ..decoding.rle import PMSCT_RLE1, RLE_LOSSLESS
from ..exceptions import ConversionError, UnsupportedInputError
from .filters import media_storage_flags
from .numeric import prepare_image_integers
from .paths import readable
from .private_creators import read_image_dataset

# readDICOMx: both opts2Prefs and the metadata-only readDICOM wrapper enable
# OpenJPEG in the pinned release builds. An unsupported UID stops header parsing
# before the instance number. This also affects metadata-only rename.
_RELEASE_SYNTAXES = {
    ExplicitVRLittleEndian, ExplicitVRBigEndian, ImplicitVRLittleEndian,
    "1.2.840.10008.1.2.4.50", "1.2.840.10008.1.2.4.51",
    "1.2.840.10008.1.2.4.57", "1.2.840.10008.1.2.4.70",
    PMSCT_RLE1, RLE_LOSSLESS, *JPEG_2000, *JPEG_LS,
}


@dataclass
class InputScan:
    candidates: int = 0
    from_list: bool = False
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    verbose_messages: list[str] = field(default_factory=list)


class _FileListPath(_NativePath):
    """Keep the supplied name for fopen, listing and the %b filename token."""

    listed_name: str

    def __str__(self) -> str:
        # Derived paths (e.g. parent) use pathlib's ordinary spelling.
        if hasattr(self, "listed_name"):
            return self.listed_name
        return super().__str__()


def read_file_list(path: Path) -> list[Path]:
    """nii_loadDirCore text input. Relative entries use the process working directory."""
    files: list[Path] = []
    with path.open("rb") as stream:
        if os.name == "nt":
            import msvcrt

            msvcrt.setmode(stream.fileno(), os.O_TEXT)
        while line := stream.readline(2047):
            # nii_loadDirCore checks CR at strlen()-2 even on the last line.
            raw = line.partition(b"\0")[0]
            raw = raw[:-2] if raw[-2:-1] == b"\r" else raw.removesuffix(b"\n")
            name = raw.decode("mbcs", errors="replace") if os.name == "nt" else os.fsdecode(raw)
            # fopen/stat receive the original spelling. Path would erase a
            # trailing slash or '/.' and accept a regular file as a directory.
            if not os.path.isfile(name) or not readable(name):
                raise ConversionError(f"Problem with file '{name}'")
            candidate = _FileListPath(name)
            candidate.listed_name = name
            files.append(candidate)
    limit = 24000 if os.name == "nt" else 96000
    if len(files) >= limit:
        raise ConversionError(f"Too many file names in '{path}'")
    return files


def detect_file(prefix: bytes) -> int:
    """Return 0 for unrecognized, 1 for a Part 10 prefix, 2 for a raw candidate."""
    if len(prefix) < 256:
        return 0
    if prefix[128:132] == b"DICM":
        return 1
    if prefix[:2] == b"\x08\x00" and prefix[3] == 0:
        return 2
    return 0


def read_candidate(path: Path, scan: InputScan) -> Dataset | None:
    """Select the pinned source's framing and transfer syntax before admission."""
    try:
        with path.open("rb") as stream:
            prefix = stream.read(256)
    except OSError:
        return None  # isDICOMfile returns zero when its initial fopen fails.
    kind = detect_file(prefix)
    if not kind:
        return None
    scan.candidates += 1
    scan.files.append(path)
    if kind == 2:
        # readDICOMv initially assumes implicit LE for these objects and uses
        # the first putative element length to detect a raw explicit stream.
        implicit = int.from_bytes(prefix[4:8], "little") <= path.stat().st_size
        ds = read_image_dataset(path, force=True)
        if ds.original_encoding != (implicit, True):
            raise UnsupportedInputError("ambiguous raw DICOM encoding is unverified")
        ds.file_meta.TransferSyntaxUID = (
            ImplicitVRLittleEndian if implicit else ExplicitVRLittleEndian
        )
        prepare_image_integers(ds)
        return ds
    if prefix[132:136] != b"\x02\x00\x00\x00":
        scan.messages.append(
            f"DICOM appears corrupt: first group:element should be 0x0002:0x0000 '{path}'"
        )
    meta = read_file_meta_info(path)
    syntax = meta.get("TransferSyntaxUID", "")
    if syntax == DeflatedExplicitVRLittleEndian:
        scan.warnings.append(
            f"Unsupported transfer syntax '{syntax}' (inflate files with 'dcmconv +te gz.dcm raw.dcm' "
            "or 'gdcmconv -w gz.dcm raw.dcm)'"
        )
        return None
    if syntax and syntax not in _RELEASE_SYNTAXES:
        scan.warnings.append(
            f"Unsupported transfer syntax '{syntax}' (see www.nitrc.org/plugins/mwiki/index.php/dcm2nii:MainPage)"
        )
        return None
    ds = read_image_dataset(path)
    if media_storage_flags(ds).raw:
        scan.messages.append(f"Skipping non-image DICOM: {path}")
    if not syntax:
        # Without a Transfer Syntax callback the Part 10 path stays explicit LE.
        if ds.original_encoding != (False, True):
            raise UnsupportedInputError(
                "Part 10 image without an explicit little-endian syntax is unverified"
            )
        if "TransferSyntaxUID" in meta:
            scan.warnings.append("Missing transfer syntax: assuming default (1.2.840.10008.1.2)")
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    prepare_image_integers(ds)
    return ds
