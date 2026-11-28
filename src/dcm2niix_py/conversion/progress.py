"""reportProgress and nii_loadDirCore source stages at 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.

Copyright 2014–2021 Chris Rorden, BSD-3-Clause. Stage durations measure the
current implementation. Directory walks and each CLI input start separate runs.
"""

import math
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from ..dicom.input import detect_file
from ..dicom.paths import extension


class Progress:
    def __init__(self, level: int, emit: Callable[[str], None]):
        self.level = level
        self.emit = emit
        self.previous = -1
        self.total = 0
        self.converted = 0
        self.started = time.perf_counter() if os.name == "nt" else time.process_time()
        self.report(0)

    def report(self, fraction: float) -> None:
        percentage = math.floor(100.0 * float(np.float32(fraction)) + 0.5) // 5 * 5
        if percentage != self.previous:
            self.emit(f"Progress: {percentage / 100:g}")
        self.previous = percentage

    def stage(self, number: int, name: str) -> None:
        now = time.perf_counter() if os.name == "nt" else time.process_time()
        if self.level == 2:
            self.emit(f"Stage {number} ({name}) required {now - self.started:f} seconds.")
        self.started = now

    def headers(self, paths: list[Path], list_source: Path | None, query: str) -> Iterator[Path]:
        names = []
        par_text = set()
        for path in paths:
            if list_source is not None and extension(path) != ".par":
                names.append(path)
                continue
            try:
                with path.open("rb") as stream:
                    if detect_file(stream.read(256)):
                        names.append(path)
                    elif extension(path) == ".par":
                        names.append(path)
                        par_text.add(path)
            except OSError:
                continue
        self.total = len(names)
        if not self.total:
            yield from paths
            return
        if list_source is not None:
            self.emit(f"Found {self.total} files in '{list_source}'")
        self.emit(f"Found {self.total} DICOM file(s)")
        if query == "l":
            self.emit("List of DICOM file(s):")
            for name in names:
                self.emit(str(name))
            self.emit(f"End of list ({self.total} in total)")
        self.stage(1, "Count number of DICOMs")
        self.report(0.05)
        candidates = set(names)
        index = 0
        f32 = np.float32
        for path in paths:
            yield path
            if path in candidates:
                if path not in par_text:
                    self.report(float(f32(0.05) + f32(0.45) * f32(index) / f32(self.total)))
                index += 1
        self.stage(2, "Read DICOM headers, Convert 4D")

    def group(self, converted: int, early: bool) -> None:
        self.converted += converted
        if not early and self.total:
            self.report(float(np.float32(0.5) + np.float32(0.5) * np.float32(self.converted) / np.float32(self.total)))

    def finish(self) -> None:
        if self.total:
            self.stage(3, "Convert 2D and 3D images")
            self.report(1)
