"""Restricted scalar V4.0–4.2 PAR/REC port; no external converter is used.

Source: console/nii_dicom.cpp::nii_readParRec and
console/nii_dicom_batch.cpp::convert_parRec and saveDcm2Nii, commit
98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55 (v1.0.20241211).
Copyright (c) 2014-2021 Chris Rorden. BSD-3-Clause; see NOTICE.
Matrix helpers derive from the public-domain nifti1_io_core.cpp (R. W. Cox/NIH).
Supports complete scalar V4.0–4.2 volumes with per-volume acquisition indices.
"""

from __future__ import annotations

import math
import re
import sys
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from ..bids.ct import ct_metadata
from ..dicom.grouping import CTSeries
from ..dicom.paths import extension as file_extension
from ..diffusion import DiffusionOutput, gradient_sidecars
from ..exceptions import ConversionError, UnsupportedInputError
from ..geometry.core import mat33_mul, reorder_columns, vect44mat44_mul
from ..scaling.philips import ScalingState, read_scaling
from ..scaling.volume import ScalingPlan

f32 = np.float32
_VolumeKey = tuple[int, tuple[int, ...]]


@dataclass(frozen=True)
class _AcquisitionDimensions:
    dynamics: int
    cardiac: int
    b_values: int
    gradients: int
    echoes: int
    labels: int

    @property
    def volume_count(self) -> int:
        return self.dynamics * self.cardiac * self.b_values * self.gradients * self.echoes * self.labels

    def volume_slot(self, row: np.ndarray, adc: bool) -> _VolumeKey:
        # nii_readParRec reserves sparse slots for b shells and derived maps
        # before applying echo, cardiac, ASL and finally image-type offsets.
        dyn, phase, label = int(row[2]), int(row[3]), max(1, int(row[48]))
        if (dyn != row[2] or phase != row[3] or int(row[48]) != row[48]
                or not (1 <= dyn <= self.dynamics and 1 <= phase <= self.cardiac and label <= self.labels)):
            raise UnsupportedInputError("PAR row is outside its declared acquisition dimensions")
        index = dyn - 1
        step = self.dynamics
        b_index, gradient = (max(0, int(v) - 1) for v in row[41:43])
        if self.b_values > 1:
            if (b_index >= self.b_values or gradient >= self.gradients or
                    any(int(v) != v for v in row[41:43])):
                raise UnsupportedInputError("PAR diffusion indices exceed declared dimensions")
            if adc:
                index += step * self.b_values * self.gradients + b_index
            else:
                index += step * gradient + b_index * self.gradients
            step *= (self.b_values + 1) * self.gradients
        echo = int(row[1])
        index += step * (echo - 1 + self.echoes * (phase - 1 + self.cardiac * (label - 1)))
        component = 1 if row[4] == 18 else int(row[4])
        # Acquisition axes from slowest to fastest. They also distinguish
        # volumes when the original integer stride maps two tuples to one slot.
        coordinates = (component, label, phase, echo, adc, b_index, gradient, dyn)
        return index + component * self.volume_count, coordinates


def _clean_text(text: str) -> str:
    """cleanStr's ASCII branch for the admitted PAR header encoding."""
    if len(text) > 65:
        raise UnsupportedInputError("PAR text exceeding the upstream fixed buffer is unverified")
    value = "".join("_" if char in " ,/\\%*\t\n\v\r\0" else char for char in text)
    value = re.sub("_+", "_", value).removesuffix("_")
    return value


class ParRecScalingPlan(ScalingPlan):
    def nifti_parameters(self, precise: bool = True) -> tuple[float, float]:
        # PhilipsPrecise returns immediately for isScaleVariesEnh.
        return (1.0, 0.0) if self.varies else super().nifti_parameters(precise)

    def information(self) -> list[str]:
        return (
            ["Saving as 32-bit float (slope, intercept or bits allocated varies)."]
            if self.varies
            else self.first.information()
        )


class ParRecSeries(CTSeries):
    def __init__(self, slices: list[Dataset], source_path: Path, rec_path: Path, spacing: float):
        super().__init__(slices)
        self.source_path = source_path
        self.rec_path = rec_path
        self.spatial_count = len(slices)
        self.slice_spacing = spacing
        self.header_scaling = read_scaling(slices[0])
        self.diffusion_gradients: list[list[np.float32]] = []

    def diffusion_sidecars(self, flip_y: bool, bids: bool) -> DiffusionOutput | None:
        if not self.diffusion_gradients:
            return None
        vectors = [direction.copy() for direction in self.diffusion_gradients]
        return gradient_sidecars(
            self[0], vectors, all_b0=False, threshold=6.0,
            negative_determinant=False, flip_y=flip_y, bids=bids, adc_mode="philips",
        )

    def scaling_plan(self) -> ScalingPlan:
        states = tuple(read_scaling(ds) for ds in self)
        first = states[0]
        varies = any(
            (state.rescale_slope, state.rescale_intercept, state.scale_slope)
            != (first.rescale_slope, first.rescale_intercept, first.scale_slope)
            for state in states[1:]
        )
        if varies and first.rescale_slope == 0:
            states = (self.header_scaling,) * len(states)
        return ParRecScalingPlan(states, varies, self.header_scaling)

    def metadata(self, *args, **kwargs) -> dict:
        values = ct_metadata(*args, **kwargs)
        values.pop("Modality", None)
        values.pop("BidsGuess", None)
        if self.scaling_plan().varies:
            for name in (
                "PhilipsRescaleSlope",
                "PhilipsRescaleIntercept",
                "PhilipsScaleSlope",
                "UsePhilipsFloatNotDisplayScaling",
            ):
                values.pop(name, None)
        return values

    def output_groups(self) -> list[ParRecSeries]:
        """saveDcm2Nii assigns an echo number to each distinct TE in sorted order."""
        spatial = self.spatial_count
        if len(self) == spatial:
            return [self]
        groups: list[list[int]] = []
        # isSameFloatGE compares every prior trigger. Two close values can
        # bridge groups, in which case saveDcm2Nii keeps the last match.
        previous: dict[tuple[float, str, float, float], list[tuple[np.float32, list[int]]]] = {}
        echo_numbers: dict[float, int] = {}
        for start in range(0, len(self), spatial):
            frame = self[start]
            te = float(frame.EchoTime)
            echo_numbers.setdefault(te, len(echo_numbers) + 1)
            key = (te, frame.ComplexImageComponent, frame.RescaleSlope, frame.RescaleIntercept)
            matches = previous.setdefault(key, [])
            trigger = f32(frame.TriggerTime)
            for prior, members in reversed(matches):
                if abs(float(trigger - prior)) <= 0.0001:
                    break
            else:
                members = []
                groups.append(members)
            matches.append((trigger, members))
            members.append(start)
        outputs: list[ParRecSeries] = []
        for starts in groups:
            frames = [frame for start in starts for frame in self[start:start + spatial]]
            first = frames[0]
            first.EchoNumbers = echo_numbers[float(first.EchoTime)]
            first._dcm2niix_multi_echo |= len(echo_numbers) > 1
            group = ParRecSeries(frames, self.source_path, self.rec_path, self.slice_spacing)
            group.spatial_count = spatial
            # saveDcm2Nii writes diffusion sidecars for the first acquired
            # contrast group only. A PAR input has no DICOM isDiffusion flag.
            if not outputs and self.diffusion_gradients:
                group.diffusion_gradients = [self.diffusion_gradients[start // spatial] for start in starts]
            outputs.append(group)
        outputs[0].messages.extend(self.messages)
        outputs[0].warnings.extend(self.warnings)
        outputs[0].warnings.append("Philips enhanced DICOMs (hint: export as classic DICOM)")
        return outputs


def paired_path(path: Path, extension: str) -> Path:
    stem = str(path).rpartition(".")[0]
    candidate = Path(stem + "." + extension.upper())
    if not candidate.is_file():
        candidate = Path(stem + "." + extension.lower())
    if not candidate.is_file():
        raise ConversionError(f"Unable to open PAR/REC companion {candidate}")
    return candidate


def _mat44_mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    result = np.zeros((4, 4), dtype=np.float32)
    for i in range(4):
        for j in range(4):
            result[i, j] = (
                left[i, 0] * right[0, j]
                + left[i, 1] * right[1, j]
                + left[i, 2] * right[2, j]
                + left[i, 3] * right[3, j]
            )
    return result


def _inverse_translation(translation: np.ndarray) -> np.ndarray:
    """nifti_mat44_inverse's arithmetic for its PAR identity-plus-center input."""
    a, b, c, d, e, f, g, h, i = 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0
    x, y, z = map(float, translation)
    return np.array(
        [
            [
                e * i - h * f,
                -b * i + h * c,
                b * f - e * c,
                -b * f * z + b * y * i + e * c * z - e * x * i - h * c * y + h * x * f,
            ],
            [
                -d * i + g * f,
                a * i - g * c,
                -a * f + d * c,
                a * f * z - a * y * i - d * c * z + d * x * i + g * c * y - g * x * f,
            ],
            [
                d * h - g * e,
                -a * h + g * b,
                a * e - d * b,
                -a * e * z + a * h * y + d * b * z - d * h * x - g * b * y + g * e * x,
            ],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )


def _geometry(
    first: np.ndarray,
    last: np.ndarray,
    middle: np.ndarray,
    count: int,
    warnings: list[str],
    messages: list[str],
    par: Path,
    version: str = "V4.2",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.float32]:
    dimensions = [int(first[9]), int(first[10]), count]
    spacing = [first[28], first[29], f32(first[22] + first[23])]
    position, endpoint = first[[21, 19, 20]], last[[21, 19, 20]]
    if count > 1:
        delta = position - endpoint
        measured = f32(math.sqrt(sum(float(value) ** 2 for value in delta)))
        measured = f32(measured / (count - 1))
        if abs(float(f32(measured - spacing[2]))) > 0.0001:
            warnings.append(
                "Distance between slices reported by slice gap+thick does not match estimate from slice positions (issue 273)."
            )
            spacing[2] = measured
    angles = first[[18, 16, 17]]
    radians = f32(math.pi / 180.0)
    ca = [f32(math.cos(float(value * radians))) for value in angles]
    sa = [f32(math.sin(float(value * radians))) for value in angles]
    rx = np.array([[1, 0, 0], [0, ca[0], -sa[0]], [0, sa[0], ca[0]]], dtype=np.float32)
    ry = np.array([[ca[1], 0, sa[1]], [0, 1, 0], [-sa[1], 0, ca[1]]], dtype=np.float32)
    rz = np.array([[ca[2], -sa[2], 0], [sa[2], ca[2], 0], [0, 0, 1]], dtype=np.float32)
    matrix = mat33_mul(mat33_mul(rx, ry), rz)
    orientation = int(first[25])
    indices = [0, 1, 2]
    if orientation == 2:
        indices = [1, 2, 0]
        for r in range(3):
            for c in (0, 2):
                matrix[r, c] = -matrix[r, c]
    elif orientation == 3:
        indices = [0, 2, 1]
        for r in range(3):
            matrix[r, 2] = -matrix[r, 2]
    matrix = reorder_columns(matrix, indices)
    cosines = np.concatenate((matrix[:, 0], matrix[:, 1]))
    matrix = mat33_mul(matrix, np.diag(spacing).astype(np.float32))
    affine = np.eye(4, dtype=np.float32)
    affine[:3, :3], affine[:3, 3] = matrix, middle
    center = np.array(
        [
            f32(f32(size - (0 if version == "V4" and index < 2 else 1)) / 2)
            for index, size in enumerate(dimensions)
        ],
        dtype=np.float32,
    )
    affine = _mat44_mul(affine, _inverse_translation(center))
    end = vect44mat44_mul([0, 0, count - 1, 1], affine)
    axis = {1: 2, 2: 0, 3: 1}[orientation]
    if count > 1:
        estimated = np.array([f32(float(f32(position[i] + endpoint[i])) * 0.5) for i in range(3)])
        reversed_estimate = estimated[[1, 2, 0]]
        error = f32(math.sqrt(sum(float(f32(estimated[i] - middle[i])) ** 2 for i in range(3))))
        reversed_error = f32(
            math.sqrt(sum(float(f32(reversed_estimate[i] - middle[i])) ** 2 for i in range(3)))
        )
        if error > 1 and reversed_error < error:
            messages.append("Order of 'image offcentre (ap,fh,rl in mm )' appears incorrect (assuming rl,ap,fh)")
            for label, value, centre in (("ap,fh,rl", error, estimated),
                                         ("rl,ap,fh", reversed_error, reversed_estimate)):
                messages.append(f" err[{label}]= {value:g} ({centre[0]:g} {centre[1]:g} {centre[2]:g}) ")
            values = "\t->\t".join("\t".join(f"{v:g}" for v in p) for p in (position, middle, endpoint))
            messages.append(f" orient\t{axis}\tOffCentre 1st->mid->nth\t{values}"
                            f"\t=\t{position[axis] - endpoint[axis]:g}\t{par}")
            position, endpoint = position[[1, 2, 0]], endpoint[[1, 2, 0]]
    difference = f32(position[axis] - endpoint[axis])
    flip = difference > 0 if axis == 0 else difference <= 0
    start, finish = (affine[:3, 3], end[:3]) if flip else (end[:3], affine[:3, 3])
    return cosines, start.copy(), finish.copy(), spacing[2]


def _coordinate_exponent(value: Decimal) -> int:
    """Decimal scale of the number, independent of optional trailing zeros."""
    if value.is_zero():
        return 0
    parts = value.as_tuple()
    exponent = int(parts.exponent)
    for digit in reversed(parts.digits):
        if digit:
            break
        exponent += 1
    return exponent


def _check_slice_centres(tokens: list[list[str]]) -> None:
    """Check whether each coordinate column can come from a straight regular stack.

    Scanner PAR exports use fixed decimal places; synthetic/other exports may
    instead round-trip float32. Work with their rounding cells. All comparisons
    are exact, without a distance tolerance or adjustments to the output affine.
    """
    n = len(tokens)
    if n < 3:
        return
    for column in zip(*tokens, strict=True):
        decimals = [Decimal(token) for token in column]
        if len(set(decimals)) == 1:
            continue
        # Infer the column's finest required decimal place from its values.
        # Mixed spellings (4, 4.0, 40e-1) describe exactly the same centre.
        # Integer-only columns supply no evidence for decimal rounding.
        exponent = min(_coordinate_exponent(d) for d in decimals)
        half_unit = Fraction(10) ** exponent / 2 if exponent < 0 else 0
        bounds = []
        for d in decimals:
            value = f32(float(d))
            previous = float(np.nextafter(value, f32(-np.inf)))
            following = float(np.nextafter(value, f32(np.inf)))
            v = Fraction(float(value))
            # Finite float32 end bins have the same outer step as the inner step.
            low = (v + Fraction(previous)) / 2 if math.isfinite(previous) else (3*v - Fraction(following)) / 2
            high = (v + Fraction(following)) / 2 if math.isfinite(following) else (3*v - Fraction(previous)) / 2
            bounds.append((min(low, Fraction(d) - half_unit), max(high, Fraction(d) + half_unit)))
        first = Fraction(decimals[0])
        step = (Fraction(decimals[-1]) - first) / (n - 1)
        if all(lo <= first + i * step <= hi for i, (lo, hi) in enumerate(bounds)):
            continue
        # For a proposed step, all [lo_i - i*step, hi_i - i*step]
        # must share one intercept. Every pair supplies two bounds on step.
        minimum = maximum = None
        for i, (lo, hi) in enumerate(bounds):
            for j in range(i):
                old_lo, old_hi = bounds[j]
                lower, upper = (lo - old_hi) / (i - j), (hi - old_lo) / (i - j)
                minimum = lower if minimum is None else max(minimum, lower)
                maximum = upper if maximum is None else min(maximum, upper)
                if minimum > maximum:
                    raise UnsupportedInputError("PAR slice centres cannot share a single regularly spaced affine")


def read_parrec(path: Path) -> ParRecSeries:
    """Parse source tokens/float32 columns and map REC disk planes to slices."""
    par = path if file_extension(path) == ".par" else paired_path(path, "PAR")
    rec = paired_path(par, "REC")
    lines = par.read_text(encoding="ascii").splitlines()
    version = None
    fields: dict[str, str] = {}
    records = []
    centre_tokens = []
    for line in lines:
        if line.startswith("#"):
            words = line.split()
            if len(words) >= 8 and words[2] == "TRYOUT":
                version = words[7]
        elif line.startswith("."):
            key, separator, value = line[1:].partition(":")
            if separator:
                fields[" ".join(key.split())] = value.strip()
        elif len(line) >= 24:
            tokens = line.split()
            values = [f32(float(value)) for value in tokens]
            expected_columns = {"V4": 41, "V4.0": 41, "V4.1": 48, "V4.2": 49}.get(version or "")
            if len(values) != expected_columns:
                raise UnsupportedInputError(
                    "PAR requires the verified V4.0/4.1/4.2 scalar column layout"
                )
            values.extend([f32(0)] * (49 - len(values)))
            if values[0] != 0:
                records.append(np.array(values, dtype=np.float32))
                centre_tokens.append(tokens[19:22])
    if version not in ("V4", "V4.0", "V4.1", "V4.2") or not records:
        raise UnsupportedInputError(
            "only complete scalar PAR V4.0/4.1/4.2 is currently implemented"
        )
    if version == "V4.0":
        version = "V4"
    count = int(fields.get("Max. number of slices/locations", "1"))
    if count < 1 or count > 32767:
        raise UnsupportedInputError("PAR slice count outside supported limits")
    if int(fields.get("Max. number of mixes", "1")) != 1:
        raise UnsupportedInputError("PAR multiple mixes are unverified")
    dynamics, cardiac, b_values, gradients, echoes = (
        int(fields.get("Max. number of " + field, "1"))
        for field in ("dynamics", "cardiac phases", "diffusion values", "gradient orients", "echoes")
    )
    labels = max(1, int(fields.get("Number of label types <0=no ASL>", "0")))
    if min(dynamics, cardiac, b_values, gradients, echoes) < 1:
        raise UnsupportedInputError("invalid PAR acquisition dimensions")
    dimensions = _AcquisitionDimensions(dynamics, cardiac, b_values, gradients, echoes, labels)
    expected_volumes = dimensions.volume_count
    if gradients > 1 and version == "V4" and any(row[33] != 0 for row in records):
        raise UnsupportedInputError("PAR V4.0 does not give per-volume gradient vectors")
    first = records[0]
    if int(first[25]) not in (1, 2, 3) or int(first[7]) not in (8, 16):
        raise UnsupportedInputError("PAR orientation or native pixel width is unverified")
    if first[9] < 1 or first[10] < 1:
        raise UnsupportedInputError("invalid PAR dimensions")
    volumes: dict[_VolumeKey, list[int]] = {}
    volume_te: dict[_VolumeKey, float] = {}
    previous_te = f32(0)
    fieldmap = False
    has_adc = False
    for disk, row in enumerate(records):
        if not np.isfinite(row).all():
            raise UnsupportedInputError("nonfinite PAR columns are not yet implemented")
        echo, component = row[1], row[4]
        if echo != int(echo) or not 1 <= echo <= echoes or component not in (0, 1, 2, 3, 18):
            raise UnsupportedInputError("unverified PAR echo or component index")
        # PAR type 18 occupies the real component slot. A zero echo uses the
        # last nonzero time on disk, including a preceding different volume.
        fieldmap |= component == 18
        adc = bool(gradients > 1 and row[33] > 50 and all(
            abs(float(v)) <= np.finfo(f32).eps for v in row[45:48]
        ))
        has_adc |= adc
        volume_key = dimensions.volume_slot(row, adc)
        volumes.setdefault(volume_key, []).append(disk)
        if abs(float(row[30])) > 0.0001:
            previous_te = row[30]
        volume_te[volume_key] = max(float(previous_te), 0.0)
        if row[33] != 0 and gradients == 1:
            raise UnsupportedInputError("PAR diffusion weighting without gradient records is unverified")
        if any(
            row[index] != first[index]
            for index in (5, 7, 9, 10, 16, 17, 18, 22, 23, 25, 28, 29, 40)
        ):
            raise UnsupportedInputError("varying PAR geometry or contrast is not yet implemented")
    source_limit = 65535 if sys.platform.startswith("linux") else 131070
    if max(expected_volumes, max(slot for slot, _ in volumes) + 1) * count >= source_limit:
        raise UnsupportedInputError("PAR image ordering exceeds the source array bounds")
    collision = len({slot for slot, _ in volumes}) != len(volumes)
    volume_keys = sorted(volumes, key=lambda k: k[1]) if collision else sorted(volumes)
    disk_order: list[tuple[_VolumeKey, int]] = []
    for volume_key in volume_keys:
        order = sorted(volumes[volume_key], key=lambda i: records[i][0])
        if len(order) != count or any(records[disk][0] != z for z, disk in enumerate(order, 1)):
            if collision:
                raise UnsupportedInputError("distinct PAR acquisitions share one volume slot and a grid is incomplete")
            raise UnsupportedInputError("incomplete or duplicated PAR slices are not yet implemented")
        disk_order.extend((volume_key, disk) for disk in order)
    # One NIfTI affine describes every volume. Compare every labelled slice
    # centre before using the common first/last planes for D057 geometry.
    grid = [records[disk] for _, disk in disk_order[:count]]
    for _, disk in disk_order[count:]:
        row = records[disk]
        if not np.array_equal(row[19:22], grid[int(row[0]) - 1][19:22]):
            raise UnsupportedInputError("PAR dynamics have conflicting spatial positions")
    position_first, last = grid[0], grid[-1]
    _check_slice_centres([centre_tokens[disk] for _, disk in disk_order[:count]])
    warnings = ["dcm2niix PAR is not actively supported (hint: use dicm2nii)"]
    repetition = f32(fields.get("Repetition time [ms]", "0").split()[0])
    dyn_min, dyn_max = min(r[2] for r in records), max(r[2] for r in records)
    t_min, t_max = min(r[31] for r in records), max(r[31] for r in records)
    if dyn_max > dyn_min and t_max > t_min:
        actual = int(dyn_max - dyn_min) + 1
        if actual != dynamics:
            warnings.append(f"Expected {dynamics} dynamics, but found {actual} ({int(dyn_min)}..{int(dyn_max)}).")
            expected_volumes = (expected_volumes // dynamics) * actual
        measured = f32(1000) * (t_max - t_min) / (dyn_max - dyn_min)
        if abs(float(measured - repetition)) > 0.005:
            warnings.append(f"Reported TR={repetition:g}ms, measured TR={measured:g}ms (prospect. motion corr.?)")
        repetition = measured
    if len(records) % (expected_volumes * count) and not has_adc:
        warnings.append("More volumes than described in header (ADC or isotropic?)")
    if any(a[2] > b[2] for a, b in zip(records, records[1:])):
        warnings.append("PAR file volumes not saved in ascending temporal order (please check re-ordering)")
    if has_adc:
        warnings.append("PAR/REC dataset includes derived (isotropic, ADC, etc) map(s) that could disrupt analysis. Please remove volume and ensure vectors are reported correctly")
    if any(any(row[index] != first[index] for index in (11, 12, 13)) for row in records[1:]):
        warnings.append("PAR/REC intensity scaling varies between slices (please validate output).")
    if any(any(row[index] != first[index] for index in (11, 12)) for row in records[1:]):
        warnings.append("Intensity slope/intercept varies between slices! [check resulting images]")
    middle_values = [
        f32(value) for value in fields.get("Off Centre midslice(ap,fh,rl) [mm]", "0 0 0").split()
    ]
    if len(middle_values) != 3:
        raise UnsupportedInputError("PAR stack off-centre needs three values")
    middle = np.array([middle_values[2], middle_values[0], middle_values[1]], dtype=np.float32)
    geometry_messages: list[str] = []
    cosines, start, finish, spacing = _geometry(
        position_first, last, middle, count, warnings, geometry_messages, par, version
    )
    if spacing <= 0:
        raise UnsupportedInputError("PAR slice spacing must be positive")
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.filename = str(rec)
    ds.__dict__["_dcm2niix_image_basename"] = ""
    ds.Modality = "OT"  # Source leaves modality unknown; metadata removes this marker.
    ds.Manufacturer = "Philips"
    ds.SeriesInstanceUID = ""
    ds.SeriesNumber = int(fields.get("Acquisition nr", "1"))
    ds.AcquisitionNumber = ds.SeriesNumber
    ds.InstanceNumber = 1
    for keyword, source in (
        ("PatientName", "Patient name"),
        ("PatientID", "Technique"),
        ("ProtocolName", "Protocol name"),
        ("ImageComments", "Examination name"),
        ("SeriesDescription", "Series Type"),
    ):
        words = fields.get(source, "").split()[: 6 if keyword == "PatientID" else 5]
        if any(len(word) >= 50 for word in words):
            raise UnsupportedInputError(
                "PAR text token exceeding the upstream fixed buffer is unverified"
            )
        value = "".join(words)
        if value:
            setattr(ds, keyword, _clean_text(value))
    position_words = fields.get("Patient position", "").split()
    if position_words:
        ds.PatientPosition = "".join(word[0].upper() for word in position_words[:3])
    datetime = fields.get("Examination date/time", "").split()
    ds.StudyDate, ds.StudyTime = "19770703", "150928"
    if len(datetime) >= 3:
        ds.StudyDate, ds.StudyTime = datetime[0].replace(".", ""), datetime[2].replace(":", "")
    ds.RepetitionTime = float(repetition)
    ds.EchoTime, ds.EchoNumbers, ds.InversionTime = (
        float(first[30]),
        int(first[1]),
        float(first[40]),
    )
    ds.TriggerTime = float(first[32])
    ds.Rows, ds.Columns = int(first[10]), int(first[9])
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = int(first[7])
    ds.HighBit, ds.PixelRepresentation = int(first[7]) - 1, 1
    ds.PixelSpacing = [float(first[29]), float(first[28])]
    ds.ImageOrientationPatient = [float(value) for value in cosines]
    ds.RescaleIntercept, ds.RescaleSlope = float(first[11]), float(first[12])
    ds.add_new(0x2005100E, "FL", float(first[13]))
    plane_bytes = ds.Rows * ds.Columns * ds.BitsAllocated // 8
    payload = rec.read_bytes()
    if len(payload) != plane_bytes * len(records):
        raise ConversionError("REC byte count does not match the admitted complete PAR volumes")
    slices = []
    for volume_key, disk in disk_order:
        frame = deepcopy(ds)
        index = int(records[disk][0]) - 1
        # Intermediate virtual positions are not used to substitute geometry;
        # the source's reconstructed endpoints and spacing drive the header.
        frame.ImagePositionPatient = [
            float(
                start[i]
                if count == 1
                else f32(start[i] + f32(f32(finish[i] - start[i]) * f32(index / (count - 1))))
            )
            for i in range(3)
        ]
        row = records[disk]
        component = 1 if row[4] == 18 else int(row[4])
        frame.ComplexImageComponent = ("MAGNITUDE", "REAL", "IMAGINARY", "PHASE")[component]
        frame._dcm2niix_par_fieldmap_hz = bool(fieldmap and component == 1)
        representative = records[volumes[volume_key][-1]]
        frame.EchoTime = float(volume_te[volume_key] if len(volumes) > 1 else first[30])
        frame.TriggerTime = float(representative[32] if len(volumes) > 1 else first[32])
        frame.EchoNumbers = int(row[1])
        frame._dcm2niix_multi_echo = echoes > 1
        frame.RescaleIntercept, frame.RescaleSlope = (
            float(records[disk][11]),
            float(records[disk][12]),
        )
        frame[0x2005100E].value = float(records[disk][13])
        frame.PixelData = payload[disk * plane_bytes : (disk + 1) * plane_bytes]
        slices.append(frame)
    series = ParRecSeries(slices, par, rec, float(spacing))
    series.spatial_count = count
    if gradients > 1:
        series.diffusion_gradients = [
            [records[volumes[key][-1]][i] for i in (33, 47, 45, 46)] for key in volume_keys
        ]
        if len(volumes) > 1 and any(
            all(v[axis] == series.diffusion_gradients[0][axis] for v in series.diffusion_gradients)
            for axis in (1, 2, 3)
        ):
            series.messages.append(f"Error: Bizarre b-vectors {rec}")
    series.header_scaling = ScalingState(
        float(first[12]), float(first[11]), float(first[13]), is_philips=True
    )
    series.warnings.extend(warnings)
    series.messages.extend(geometry_messages)
    max_echo, max_cardiac = int(max(row[1] for row in records)), int(max(row[3] for row in records))
    if max_echo > 1 or max_cardiac > 1:
        series.warnings.append(f"Multiple Echo ({max_echo}) or Cardiac ({max_cardiac}). Carefully inspect output")
    series.messages.append(
        f"Done reading PAR header version {float(version[1:]):.1f}, with {len(records)} slices"
    )
    return series
