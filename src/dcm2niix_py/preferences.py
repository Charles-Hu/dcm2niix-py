"""readIniFile/saveIniFile from nii_dicom_batch.cpp, commit 98ecd0bec9a1.

Copyright 2014–2021 Chris Rorden and contributors, BSD-3-Clause. See NOTICE.
"""

import os
import re
import sys
from pathlib import Path

from .options import ConversionOptions

REG_PATH = r"Software\dcm2nii"
RANGES = ("n", "y", "o")


def _apply(values: dict, key: str, value: str | int) -> None:
    if key == "filename":
        values["filename"] = str(value)
        return
    number = re.match(r"\s*([+-]?[0-9]+)", str(value))
    code = int(number[1][:10]) if number else 0
    if key == "isGZ":
        values["compress"] = bool(code)
    elif key == "isBIDS":
        values["bids"] = bool(code)
    elif key == "isMaximize16BitRange" and code in (0, 1, 2):
        values["integer_range"] = RANGES[code]


def _read_unix(path: Path) -> dict:
    values: dict = {}
    try:
        data = path.read_bytes()
    except OSError:
        return values
    position = 0
    while match := re.match(rb"([^=]+)=([^\n]+)\s*", data[position:]):
        _apply(values, os.fsdecode(match[1]), os.fsdecode(match[2]))
        position += match.end()
    return values


def _save_unix(path: Path, opts: ConversionOptions) -> None:
    body = (f"isGZ={int(opts.compress)}\nisMaximize16BitRange={RANGES.index(opts.integer_range)}\n"
            f"isBIDS={int(opts.bids)}\nfilename={opts.filename}\n")
    try:
        path.write_bytes(os.fsencode(body))
    except OSError:
        return
    print(f"Saving defaults file {path}")


def _read_registry(registry) -> dict:
    values: dict = {}
    try:
        with registry.OpenKey(registry.HKEY_CURRENT_USER, REG_PATH, 0, registry.KEY_QUERY_VALUE) as handle:
            for key in ("isGZ", "isMaximize16BitRange", "filename"):
                try:
                    value, kind = registry.QueryValueEx(handle, key)
                except OSError:
                    continue
                if kind == (registry.REG_SZ if key == "filename" else registry.REG_DWORD):
                    _apply(values, key, value)
    except OSError:
        pass
    return values


def _save_registry(registry, opts: ConversionOptions) -> None:
    # The original opens an existing key. A fresh profile with no such key stays empty.
    try:
        with registry.OpenKey(registry.HKEY_CURRENT_USER, REG_PATH, 0, registry.KEY_SET_VALUE) as handle:
            print("Saving defaults to registry")
            for name, kind, value in (("isGZ", registry.REG_DWORD, int(opts.compress)),
                                      ("isMaximize16BitRange", registry.REG_DWORD, RANGES.index(opts.integer_range)),
                                      ("filename", registry.REG_SZ, opts.filename)):
                try:
                    registry.SetValueEx(handle, name, 0, kind, value)
                except OSError:
                    continue
    except OSError:
        pass


def read_defaults() -> dict:
    if sys.platform == "win32":
        import winreg
        return _read_registry(winreg)
    return _read_unix(Path.home() / ".dcm2nii.ini")


def save_defaults(opts: ConversionOptions) -> None:
    if sys.platform == "win32":
        import winreg
        _save_registry(winreg, opts)
    else:
        _save_unix(Path.home() / ".dcm2nii.ini", opts)
