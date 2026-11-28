"""Port of is_exe, findpathof and readFindPigz in console/nii_dicom_batch.cpp.

dcm2niix 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55, BSD-3-Clause.
setDefaultOpts clears the discovered path before parsing conversion options.
"""

import os
import stat
import sys
from collections.abc import Iterator
from pathlib import Path


def _is_executable(path: Path) -> bool:
    try:
        mode = path.stat().st_mode
    except OSError:
        return False
    return stat.S_ISREG(mode) and bool(mode & 0o111)


def find_pigz(argv0: str, executable: str) -> Path | None:
    exe_dir = Path(argv0).parent
    candidates: Iterator[Path]
    if os.name == "nt":
        candidates = (folder / "pigz.exe" for folder in (Path.cwd(), exe_dir, Path(executable).parent))
    else:
        names = ("pigz", "pigz_mricron", "pigz_afni")
        search = [Path(part) for part in os.environ.get("PATH", "").split(":") if part]
        paths = [folder / name for name in names for folder in search]
        paths.extend(folder / name for name in names for folder in (Path("/usr/local/bin"), Path("/usr/bin"), exe_dir))
        candidates = iter(paths)
    return next((candidate for candidate in candidates if _is_executable(candidate)), None)


def compression_advice() -> str | None:
    # The startup read of isVerbose precedes initialization. The release PE
    # prints the missing-pigz tip. The qualified Linux ELF suppresses it.
    if find_pigz(sys.argv[0], sys.executable) is None and os.name == "nt":
        expected = Path(sys.executable).parent / "pigz.exe"
        return f"Compression will be faster with {expected} in the same folder as the executable"
    return None
