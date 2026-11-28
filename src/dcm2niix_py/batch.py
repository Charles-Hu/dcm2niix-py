"""Optional source-qualified YAML batch frontend.

Source console/main_console_batch.cpp::{main,rmainbatch,showHelp,removePath},
dcm2niix 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. Chris Rorden (2014),
YAML batch support Benjamin Irving (2016), BSD-3-Clause; see NOTICE.
Scalar conversion follows yaml-cpp 0.7.0 (0579ae3d976091d7d664aa9d2527e0d0cff25763),
src/convert.cpp and include/yaml-cpp/node/impl.h; Jesse Beder, MIT.
PyYAML is an optional parser. Only safe-composed nodes are inspected; no YAML
object constructors, external converter or subprocess are used by this module.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .api import convert
from .cli import _print_results
from .constants import UPSTREAM_TAG
from .preferences import read_defaults

EXAMPLE = """Options:
   isGz:             false
   isFlipY:          false
   isVerbose:        false
   isCreateBIDS:     false
   isOnlySingleFile: false
Files:
   - in_dir:   /path/to/first/folder
     out_dir:  /path/to/output/folder
     filename: dcemri
   - in_dir:   /path/to/second/folder
     out_dir:  /path/to/output/folder
     filename: fa3"""
BOOL_FIELDS = (
    ("isCreateBIDS", "bids"),
    ("isOnlySingleFile", "single_file"),
    ("isFlipY", "flip_y"),
    ("isGz", "compress"),
)


class BatchConfigError(ValueError):
    """Invalid or explicitly unverified batch configuration."""


def _field(node: Any, name: str, *, required: bool = True) -> Any:
    if getattr(node, "id", None) != "mapping":
        raise BatchConfigError(f"expected a mapping containing {name}")
    # yaml-cpp's direct node lookup uses the first matching map entry. Composed
    # nodes also retain numeric scalar spelling, unlike Python object loading.
    for key, value in node.value:
        if key.id == "scalar" and key.value == name:
            return value
    if required:
        raise BatchConfigError(f"missing required field {name}")
    return None


def _boolean(node: Any, name: str) -> bool:
    if getattr(node, "id", None) != "scalar" or node.tag.endswith(":null"):
        raise BatchConfigError(f"{name} must be a boolean scalar")
    raw = node.value
    spellings = {
        "y": True,
        "yes": True,
        "true": True,
        "on": True,
        "n": False,
        "no": False,
        "false": False,
        "off": False,
    }
    lower = raw.lower()
    if lower not in spellings or raw not in (lower, lower.upper(), lower.capitalize()):
        raise BatchConfigError(f"{name} must be a boolean scalar")
    return spellings[lower]


def _string(node: Any, name: str) -> str:
    if getattr(node, "id", None) != "scalar":
        raise BatchConfigError(f"{name} must be a scalar string")
    raw = "null" if node.tag.endswith(":null") else node.value
    # strcpy copies through the first NUL; longer strings would overflow the
    # source's 512-byte TDCMopts buffers, so those unsafe cases remain guarded.
    value = raw.split("\0", 1)[0]
    if len(value.encode("utf-8")) >= 512:
        raise BatchConfigError(f"{name} exceeds the verified source buffer bound")
    return value


@dataclass(frozen=True)
class BatchJob:
    input_dir: str
    output_dir: str
    filename: str


@dataclass
class BatchPlan:
    options: dict[str, Any]
    file_nodes: list[Any]

    def jobs(self) -> Iterator[BatchJob]:
        # The original converts each entry before reading fields from the next.
        # A later malformed job must not erase completed earlier jobs.
        for node in self.file_nodes:
            yield BatchJob(
                *(_string(_field(node, key), key) for key in ("in_dir", "out_dir", "filename"))
            )


def load_config(path: Path) -> BatchPlan:
    try:
        import yaml
    except ImportError as exc:
        raise BatchConfigError("YAML batch support requires dcm2niix-py[batch]") from exc
    try:
        text = path.read_text(encoding="utf-8-sig")
        documents = yaml.compose_all(text, Loader=yaml.SafeLoader)
        try:
            root = next(documents, None)  # YAML::LoadFile returns the first document.
        finally:
            documents.close()
    except (yaml.YAMLError, UnicodeError, OSError, RecursionError) as exc:
        raise BatchConfigError(f"unable to parse batch YAML: {exc}") from exc
    defaults = dict(read_defaults())
    settings = _field(root, "Options")
    for source_name, option_name in BOOL_FIELDS:
        defaults[option_name] = _boolean(_field(settings, source_name), source_name)
    defaults["text_report"] = False
    # isVerbose is displayed by source help but never read; source forces zero.
    files = _field(root, "Files", required=False)
    if files is None or files.tag.endswith(":null"):
        return BatchPlan(defaults, [])
    if files.id != "sequence":
        raise BatchConfigError("Files must be a sequence of job mappings")
    return BatchPlan(defaults, files.value)


def show_help(program: str = "dcm2niibatch-py") -> None:
    name = program.replace("\\", "/").rsplit("/", 1)[-1]
    print(f"Usage: {name} <batch_config.yml>\n")
    print("The configuration file must be in yaml format as shown below\n")
    print("### START YAML FILE ###\n" + EXAMPLE + "\n### END YAML FILE ###")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    print(f"dcm2niibatch-py: independent Python port targeting dcm2niix {UPSTREAM_TAG}")
    if len(args) != 1 or not Path(args[0]).exists():
        print(
            " Please provide location of config file"
            if len(args) < 2
            else " Do not include additional inputs with a config file"
        )
        print()
        show_help()
        return 1
    print(f"yaml_path: {args[0]}")
    try:
        plan = load_config(Path(args[0]))
        for job in plan.jobs():
            started = time.process_time()
            options = dict(plan.options, filename=job.filename)
            result = convert(job.input_dir, job.output_dir or None, **options)
            _print_results(result)
            print(f"Conversion required {time.process_time() - started:.6f} seconds.")
            # rmainbatch discards nii_loadDir's status and returns EXIT_SUCCESS.
            # A failed job therefore does not stop later jobs or set batch exit.
    except BatchConfigError as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
