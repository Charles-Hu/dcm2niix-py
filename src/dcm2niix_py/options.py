"""Subset of console/nii_dicom_batch.cpp:setDefaultOpts.

Upstream 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55.
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
"""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ConversionOptions:
    compress: bool = False
    bids: bool = True
    bids_only: bool = False
    anonymize: bool = True
    filename: str = "%f_%p_%t_%s"
    depth: int = 5
    conflict: int = 2
    compression_level: int = 6
    philips_precise: bool = True
    integer_range: str = "o"
    flip_y: bool = True
    byte_order: str = "native"
    comment: str | None = None
    single_file: bool = False
    rotate_3d: bool = True
    crop: bool = False
    terse: bool = False
    series_numbers: tuple[float, ...] = ()
    ignore_trigger_times: bool = False
    split_3d: bool = False
    output_format: str = "nifti"
    ignore_derived: bool = False
    adjacent: bool = False
    search_only: str = "n"
    rename: bool = False
    text_report: bool = False
    input_spelling: str = ""
    output_spelling: str = ""
    merge: int = 2
    merge_dynamic: bool = True
    ignore_series_uid: bool = False
    bids_subject: str = ""
    bids_session: str = ""
    progress: int = 0
    verbosity: int = 0
    progress_sink: Callable[[str], None] | None = None
    ge_diffusion_cycling: int = -1
    ge_test_slice_timer: bool = False
    piped_gzip: bool = False

    def __post_init__(self) -> None:
        if self.verbosity not in (0, 1, 2):
            raise ValueError("verbosity must be 0, 1 or 2")
        if self.ge_diffusion_cycling not in (-1, 0, 1, 2, 3):
            raise ValueError("GE diffusion cycling override must be -1, 0, 1, 2 or 3")
        if self.merge not in (0, 1, 2):
            raise ValueError("merge must be 0, 1 or 2")
        if self.progress not in (0, 1, 2):
            raise ValueError("progress must be 0, 1 or 2")
        if self.search_only not in ("n", "y", "l"):
            raise ValueError("search_only must be n, y or l")
        if self.output_format not in ("nifti", "mgh", "nrrd", "jnii", "bnii"):
            raise ValueError("output_format must be nifti, mgh, nrrd, jnii or bnii")
        if self.byte_order not in ("native", "little", "big"):
            raise ValueError("byte_order must be native, little or big")
        if self.comment is not None and not self.comment.isascii() and self.comment:
            raise ValueError("non-ASCII conversion comments have not been verified")
        if self.integer_range not in ("o", "y", "n"):
            raise ValueError("integer_range must be o, y or n")
        if not 0 <= self.depth <= 2**31 - 1:
            raise ValueError("directory search depth must be a nonnegative signed 32-bit integer")
        if self.conflict not in (0, 1, 2):
            raise ValueError("conflict must be 0, 1 or 2")
        if self.compression_level not in range(1, 12):
            raise ValueError("compression level must be 1..11")

    @property
    def image_comments(self) -> str:
        if self.comment is None:
            return ""
        return self.comment[:23] or "\t"
