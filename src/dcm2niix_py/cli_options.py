"""Ordered option handling in console/main_console.cpp, upstream 98ecd0bec9a1.

Copyright 2014–2021 Chris Rorden and contributors, BSD-3-Clause. See NOTICE.
"""

import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .constants import UPSTREAM_TAG
from .preferences import read_defaults

XML = ('<?xml version=1.0 encoding=utf-8?>\n<executable>\n<title>dcm2niix</title>\n'
       '<description>DICOM importer</description>\n  <parameters>\n'
       '    At least one parameter\n  </parameters>\n</executable>')


@dataclass
class Command:
    options: dict[str, Any] = field(default_factory=dict)
    output: str | None = None
    inputs: list[str] = field(default_factory=list)
    exit_code: int | None = None
    help_requested: bool = False
    xml_requested: bool = False
    save_defaults: bool = False
    filename_specified: bool = False
    factory_reset: bool = False


def _series(options: dict, text: str, emit: Callable[[str], None]) -> None:
    match = re.match(r"\s*[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?|inf(?:inity)?|nan)", text, re.I)
    number = float(match[0]) if match else 0.0
    current = options.setdefault("series_numbers", [])
    if number < 0:
        options["series_numbers"] = [number]
    elif len(current) < 16 and not any(value < 0 for value in current):
        current.append(number)
    else:
        emit(f"Warning: too many series specified, ignoring -n {text}")


def _value(command: Command, key: str, raw: str, emit: Callable[[str], None]) -> None:
    options = command.options
    first = raw[:1].lower()
    enabled = first not in ("n", "0")
    switches = {"a": "adjacent", "ba": "anonymize", "i": "ignore_derived",
                "p": "philips_precise", "s": "single_file", "t": "text_report"}
    strings = {"f": "filename", "bi": "bids_subject", "bv": "bids_session", "c": "comment"}
    if key in switches:
        options[switches[key]] = enabled
    elif key in strings:
        options[strings[key]] = raw
        if key == "f":
            command.filename_specified = True
    elif key == "o":
        command.output = raw
    elif key == "n":
        _series(options, raw, emit)
    elif key == "d":
        number = re.match(r"[0-9]+", raw)
        if number:
            options["depth"] = min(int(number[0][:10]), 2**31 - 1)
    elif key == "b":
        options["bids"] = enabled and first != "i"
        if first in ("o", "i"):
            options["bids_only"] = True
    elif key == "e":
        formats = {"y": "nrrd", "1": "nrrd", "o": "mgh", "2": "mgh",
                   "j": "jnii", "3": "jnii", "b": "bnii", "4": "bnii"}
        if first in formats:
            options["output_format"] = formats[first]
    elif key == "l":
        options["integer_range"] = "o" if first == "o" else ("y" if enabled else "n")
    elif key == "m":
        modes = {"n": 0, "0": 0, "y": 1, "1": 1, "2": 2}
        if first in modes:
            options["merge"] = modes[first]
        if first == "o":
            options["merge_dynamic"] = False
        if first == "2":
            options["ignore_series_uid"] = True
            emit("Advanced feature: '-m 2' ignores Series Instance UID.")
    elif key == "q" and first in ("y", "l"):
        options["search_only"] = first
    elif key == "r" and first == "y":
        options["rename"] = True
    elif key == "w" and first in ("0", "1", "2"):
        options["conflict"] = int(first)
    elif key == "x":
        options["crop"] = enabled and first != "i"
        if first == "i":
            options["rotate_3d"] = False
    elif key == "y" and first in ("y", "n"):
        if options.get("flip_y", True) != (first == "y"):
            emit("Advanced feature: You are flipping the default order of rows in your image.")
        options["flip_y"] = first == "y"
    elif key == "z":
        options["compress"] = enabled and first != "3"
        if raw.startswith("o"):
            options["piped_gzip"] = True
        if first == "3":
            options["split_3d"] = True
    elif key == "--big-endian":
        if sys.byteorder == "little" and first == "y":
            options["byte_order"] = "big"
            emit("NIfTI data will be big-endian (byte-swapped)")
        if sys.byteorder == "big" and first == "n":
            options["byte_order"] = "little"
            emit("NIfTI data will be little-endian")
    elif key == "--progress":
        options["progress"] = 2 if first == "2" else int(enabled)
    elif key == "--diffCyclingModeGE" and first in ("0", "1", "2", "3"):
        mode = int(first)
        options["ge_diffusion_cycling"] = mode
        name = ("OFF", "All-TR", "2-TR", "3-TR")[mode]
        emit(f"undocumented '--diffCyclingModeGE {mode}' cycling {name}")
    elif key == "j" and first in ("y", "1"):
        options["ge_test_slice_timer"] = True
        emit("undocumented '-j y' compares GE slice timing from 0021,105E")
    elif key == "v":
        options["verbosity"] = 2 if first in ("h", "2") else int(enabled)


def parse_console(tokens: list[str], *, emit: Callable[[str], None] = print) -> Command:
    command = Command(options=read_defaults())
    reset = False
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if len(token) < 2 or not token.startswith("-"):
            command.inputs.append(token)
            continue
        command.inputs.clear()
        if token in ("--help", "-h"):
            command.help_requested = True
            continue
        if token in ("--version", "-v") and (token == "--version" or index == len(tokens)):
            emit(UPSTREAM_TAG)
            command.exit_code = 3
            return command
        if token == "--port-version":
            from . import __version__
            emit(f"dcm2niix-py {__version__} (target {UPSTREAM_TAG})")
            command.exit_code = 0
            return command
        if token == "--xml":
            command.xml_requested = True
            emit(XML)
            command.exit_code = 0
            return command
        if token == "--terse":
            command.options["terse"] = True
            continue
        if token == "--ignore_trigger_times":
            command.options["ignore_trigger_times"] = True
            emit("ignore_trigger_times may have unintended consequences (issue 499)")
            continue
        level = re.match(r"-([1-9][0-9]*)", token)
        if level:
            command.options["compression_level"] = min(int(level[1][:3]), 11)
            continue
        key = token if token.startswith("--") else token[1]
        if key == "b" and len(token) >= 3:
            key = token[1:3]
            if key not in ("ba", "bi", "bv"):
                emit(f"Error: Unknown command line argument: '{token}'")
                continue
        long_options = ("--big-endian", "--progress", "--diffCyclingModeGE")
        if (key not in long_options and key not in (
            "a", "b", "ba", "bi", "bv", "c", "d", "e", "f", "g", "i", "j", "l",
            "m", "n", "o", "p", "q", "r", "s", "t", "v", "w", "x", "y", "z",
        )) or index == len(tokens):
            following = tokens[index] if index < len(tokens) else "(null)"
            emit(f" Error: invalid option '{token} {following}'")
            continue
        raw = tokens[index]
        index += 1
        if key not in (*long_options, "bi", "bv", "c", "d", "f", "n", "o"):
            if raw and raw[0] not in "yYnNoOhHiIjlLJBb01234":
                emit(f" Error: invalid option '{token} {raw}'")
                command.exit_code = 0
                return command
        if key == "g":
            setting = raw[:1].lower()
            if setting == "y":
                command.save_defaults = True
            if setting in ("i", "o") and not reset:
                emit("Defaults ignored" if setting == "i" else "Defaults reset")
                command = Command(save_defaults=command.save_defaults or setting == "o",
                                  factory_reset=True)
                reset, index = True, 0
        else:
            _value(command, key, raw, emit)
        if command.exit_code is not None:
            return command
    return command
