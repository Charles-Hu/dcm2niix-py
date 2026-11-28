"""Explicit errors for the incomplete Stage I implementation."""


from pathlib import Path


class ConversionError(Exception):
    """Input cannot be converted by the currently implemented pipeline."""


class UnsupportedInputError(ConversionError):
    """An upstream branch has not yet been ported and verified."""


class JNIfTICompressionError(ConversionError):
    """zmat_run failure with the potentially incomplete nii_savebnii output."""

    def __init__(self, code: int):
        super().__init__(f"Failed to compress data stream, error code={code}, status code=0")
        self.partial_path: Path | None = None
