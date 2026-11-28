"""Filesystem behavior of console/tinydir.h, nii_dicom.cpp and nii_dicom_batch.cpp.

dcm2niix 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55, BSD-3-Clause.
tinydir is copyright Cong Xu and contributors, BSD-2-Clause.
"""

import errno
import os
import stat
from collections.abc import Iterator
from itertools import islice
from pathlib import Path


def extension(path: Path) -> str:
    """isExt compares the final dot and suffix, including a leading dot."""
    _, dot, suffix = str(path).rpartition(".")
    return dot + suffix.lower() if dot else ""


def is_dicomdir(name: str) -> bool:
    return name.isascii() and name.lower() == "dicomdir"


def basename(path: str | Path, capacity: int) -> str:
    # nii_createFilename later cleans individual bytes with cleanISO8859.
    raw = str(path).encode("mbcs", "replace") if os.name == "nt" else os.fsencode(path)
    separator = max(raw.rfind(b"/"), raw.rfind(b"\\"))
    if separator < 0:
        return raw.decode("latin-1")
    return raw[separator + 1 : separator + capacity].decode("latin-1")


def is_directory(path: str | Path, follow_link: bool = True) -> bool:
    if not path:
        return False
    try:
        return stat.S_ISDIR(os.stat(path, follow_symlinks=follow_link or os.name == "nt").st_mode)
    except OSError:
        return False


def drop_trailing_separator(path: str) -> str:
    return path[:-1] if len(path) > 1 and path[-1] in "/\\" else path


def directory_spelling(path: str | Path) -> str:
    """dropFilenameFromPath and dropTrailingFileSep, before pathlib normalizes the name."""
    raw = str(path)
    if os.path.isfile(raw):
        separator = raw.rfind("/") if "/" in raw else raw.rfind("\\")
        parent = raw[:separator] if separator >= 0 else ""
        raw = parent or os.getcwd()
    return drop_trailing_separator(raw)


def readable(path: str | Path) -> bool:
    """Match is_fileexists' fopen probe, including readable POSIX directories."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    os.close(fd)
    return True


def _tinydir_bytes(path: str) -> bytes:
    return path.encode("mbcs", "replace") if os.name == "nt" else os.fsencode(path)


def _tinydir_items(scan: Iterator[os.DirEntry[str]]) -> Iterator[os.DirEntry[str]]:
    # POSIX tinydir_next treats a null readdir result as end of directory,
    # including an I/O error. FindNextFile on Windows distinguishes the two.
    try:
        yield from scan
    except OSError:
        if os.name == "nt":
            raise


def entries(directory: Path, *, ordered: bool = False, messages: list[str] | None = None) -> Iterator[tuple[Path, bool]]:
    """Yield regular files and directories, following stat as tinydir_readfile does."""
    directory_bytes = len(_tinydir_bytes(str(directory)))
    extra = 2 if os.name == "nt" else 0
    if directory_bytes + extra >= 4096:
        # tinydir_open fails before initialization. searchDirForDICOM ignores
        # that return value. Propagate the defined failure to the converter.
        raise OSError(errno.ENAMETOOLONG, os.strerror(errno.ENAMETOOLONG), str(directory))
    if ordered:
        with os.scandir(directory) as scan:
            count = sum(1 for _ in _tinydir_items(scan))
        # scandir omits the two dot entries, which tinydir_readfile also checks.
        if directory_bytes + 3 + extra >= 4096 and directory.parent != directory:
            raise OSError(errno.ENAMETOOLONG, os.strerror(errno.ENAMETOOLONG), str(directory))
    records = []
    seen = 0
    try:
        with os.scandir(directory) as scan:
            for item in islice(_tinydir_items(scan), count) if ordered else scan:
                seen += 1
                if ordered:
                    name_bytes = len(_tinydir_bytes(item.name))
                    if name_bytes >= 256 or directory_bytes + 1 + name_bytes + extra >= 4096:
                        raise OSError(errno.ENAMETOOLONG, os.strerror(errno.ENAMETOOLONG), item.path)
                try:
                    info = item.stat()
                except OSError:
                    if ordered:
                        raise
                    continue
                is_directory = stat.S_ISDIR(info.st_mode)
                if not is_directory and not stat.S_ISREG(info.st_mode):
                    continue
                if os.name == "nt" and not is_directory:
                    excluded = (stat.FILE_ATTRIBUTE_DEVICE | stat.FILE_ATTRIBUTE_ENCRYPTED
                                | stat.FILE_ATTRIBUTE_OFFLINE | stat.FILE_ATTRIBUTE_TEMPORARY
                                | stat.FILE_ATTRIBUTE_INTEGRITY_STREAM | stat.FILE_ATTRIBUTE_NO_SCRUB_DATA)
                    if info.st_file_attributes & excluded:
                        continue
                record = Path(item.path), is_directory
                if ordered:
                    records.append(record)
                else:
                    yield record
    except OSError:
        if ordered:
            raise
        return
    if ordered:
        if messages is not None:
            # scandir omits the dot entries kept by tinydir. FindFirstFile omits
            # them at drive roots.
            dots = 0 if os.name == "nt" and directory.resolve().parent == directory.resolve() else 2
            total = seen + dots
            messages.append(f"Found {total} items in {directory}" if total else f"No files in {directory}")
        def sort_key(record: tuple[Path, bool]) -> tuple[bool, bytes]:
            path, is_directory = record
            return not is_directory, _tinydir_bytes(path.name)

        yield from sorted(records, key=sort_key)
