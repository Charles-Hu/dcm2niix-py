"""nii_saveForeign format selection in dcm2niix 98ecd0bec9a1, BSD-3-Clause."""

from pathlib import Path

from ..options import ConversionOptions
from .jnifti import write_jnii
from .mgh import write_mgh
from .nrrd import write_nrrd


def write_foreign(base: Path, header, data, ds, options: ConversionOptions, warnings: list[str], vectors=None) -> list[Path]:
    if options.output_format in ("jnii", "bnii"):
        return [write_jnii(base, header, data, ds, options.compress, options.compression_level,
                           options.output_format == "bnii")]
    if options.output_format == "mgh":
        return [write_mgh(base, header, data, ds, options.compress, options.compression_level, warnings)]
    if options.output_format == "nrrd":
        return write_nrrd(base, header, data, ds, options.compress, options.compression_level, warnings, vectors)
    raise ValueError(f"unexpected alternate output format: {options.output_format}")
