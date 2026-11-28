"""Console entry point for the Python port of dcm2niix 98ecd0bec9a1.

Copyright 2014–2021 Chris Rorden and contributors, BSD-3-Clause. See NOTICE.
"""

import os
import sys
import time
from pathlib import Path

from pydicom.dataset import Dataset

from ._platform import MACOS_ARM64
from .api import convert
from .cli_compression import compression_advice
from .cli_options import Command, parse_console
from .conversion.bids_name import BidsName
from .conversion.naming import BIDS_WARNING, filename
from .options import ConversionOptions
from .preferences import save_defaults

HELP = """dcm2niix-py [options] <DICOM folder, DICOM file or PAR/REC file>
  -o DIR       output directory
  -f TEMPLATE  filename pattern (default %f_%p_%t_%s)
  -z n/y/i/3   compression or split into numbered 3D outputs
  -1 to -11    compression level
  -b y/n/o/i   BIDS sidecar, no sidecar, only sidecar or input only
  -ba y/n      anonymize BIDS metadata
  -e n/y/o/j/b NIfTI, NRRD, MGH, JNIfTI or BJNIfTI
  -a y/n       convert adjacent DICOMs one directory at a time
  -d N         directory search depth (default 5)
  -s y/n       select only the specified DICOM file
  -q y/l/n     count, list or convert DICOMs
  -v n/y/2     DICOM summary or detailed tag trace (h also selects level 2)
  -m n/y/2/o   slice merging and series matching
  -p y/n       Philips precise scaling
  -l o/y/n     16-bit integer range mode
  -x y/n/i     crop or preserve 3D acquisition orientation
  -y y/n       flip voxel rows
  -i y/n       ignore derived, localizer and 2D images
  -n CRC       selected series, or -1 to list
  -r y/n       rename input DICOMs
  -t y/n       write legacy text including identifiers
  -w 0/1/2     skip, overwrite or suffix colliding output
  -c TEXT      conversion comment
  -g i/y/o     ignore, save or reset persistent defaults
  --big-endian y/n/o    set output byte order
  --ignore_trigger_times  ignore cardiac triggers for stacking
  --progress y/n/2      report progress, optionally with timings
  --terse               suppress filename postfixes
  --xml                 print Slicer module description
  --version             print targeted upstream version (exit 3)
  --port-version        print Python package version"""


def _example(command: Command) -> None:
    ds = Dataset()
    ds.PatientName, ds.PatientID, ds.AccessionNumber = "John_Doe", "ID123", "ID123"
    ds.ImageType, ds.ImageComments = "ORIGINAL", "imgComments"
    ds.StudyDate, ds.StudyTime = "19770703", "150928"
    ds.ProtocolName, ds.SeriesDescription, ds.SequenceName = "MPRAGE", "T1_mprage", "T1"
    # The C dummy uses lowercase text outside the DICOM CS character repertoire.
    ds.add_new(0x00180020, "LO", "tfl3d1_ns")
    ds.add_new(0x00180021, "LO", "tfl3d1_ns")
    ds.SeriesInstanceUID = ds.StudyInstanceUID = ""
    ds.SeriesNumber = ds.InstanceNumber = 1
    ds.__dict__["_dcm2niix_image_basename"] = ""
    opts = ConversionOptions(**command.options)
    warnings: list[str] = []
    messages: list[str] = []
    # main_console clears outdir for previews. Do not write boilerplate at the volume root.
    bids = BidsName(Path(), opts.bids_subject, opts.bids_session, [], messages, preview=True)
    name = filename(ds, opts.filename, Path("myFolder"), warnings, terse=opts.terse,
                    rename=opts.rename, bids_name=bids)
    subjects = iter(messages)
    for warning in warnings:
        print(f"Warning: {warning}")
        if warning == BIDS_WARNING:
            print(next(subjects))
    if messages:
        Path(name).parent.mkdir(parents=True, exist_ok=True)
    extensions = {"mgh": ("mgh", "mgz"), "nrrd": ("nrrd", "nhdr"),
                  "jnii": ("jnii", "jnii"), "bnii": ("bnii", "bnii"), "nifti": ("nii", "nii.gz")}
    name = name.replace("/", os.sep)
    print(f"Example output filename: '{name}.{extensions[opts.output_format][opts.compress]}'")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    advice = compression_advice()
    option_messages: list[str] = []
    command = parse_console(args, emit=option_messages.append)
    if advice:
        print(advice, file=sys.stderr if command.xml_requested else sys.stdout)
    if not args:
        print(HELP)
        return 0
    for message in option_messages:
        print(message)
    if command.exit_code is not None:
        return command.exit_code
    if command.help_requested:
        print(HELP)
        if args == ["--help"]:
            return 0
    if command.options.get("rename") and not command.filename_specified:
        template = os.sep.join(("%t", "%s_%p", "%4r_%o.dcm"))
        print(f"renaming without output filename, assuming '-f {template}'")
        command.options["filename"] = template
    # setDefaultOpts clears optsname. Unix saveIniFile then tries fopen("").
    if command.save_defaults and (os.name == "nt" or not command.factory_reset):
        save_defaults(ConversionOptions(**command.options))
    if not command.inputs:
        _example(command)
        return 0
    if len(command.inputs) > 1:
        print(f"Warning: only processing last of {len(command.inputs)} input files "
              "(recompile with 'myEnableMultipleInputs' to recursively process multiple files)")
    command.options["progress_sink"] = lambda message: print(message, flush=True)
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    result = convert(command.inputs[-1], command.output, **command.options)
    _print_results(result)
    if result.exit_code == 0 and command.options.get("search_only", "n") == "n":
        wall = time.perf_counter() - start_wall
        if os.name == "nt":
            print(f"Conversion required {wall:f} seconds.")
        else:
            print(f"Conversion required {wall:f} seconds ({time.process_time() - start_cpu:f} for core code).")
    return result.exit_code


def _print_results(result) -> None:
    for message in result.messages:
        print(message)
    for warning in result.warnings:
        print(f"Warning: {warning}")
    for error in result.errors:
        # console/print.h directs printError to stderr in the native Mac release.
        print(f"Error: {error}", file=sys.stderr if MACOS_ARM64 else sys.stdout)
    for series in result.series:
        if series.status == "success":
            print(f"Converted {len(series.input_files)} DICOMs (series {series.series_number})")
