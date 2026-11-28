"""Siemens ASL metadata from CSA ASCII and nii_SaveBIDSX.

Source console/nii_dicom_batch.cpp::siemensCsaAscii, nii_SaveBIDSX,
commit 98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55. BSD-3-Clause, see NOTICE.
"""

import math

import numpy as np
from pydicom.dataset import Dataset

from .ascii import CSAAscii

SEQUENCES = ("ep2d_asl", "ep2d_pcasl", "tgse_pcasl", "ep2d_pasl", "tgse_pasl",
             "ep2d_fairest", "to_ep2d_VEPCASL", "jw_tgse_VEPCASL")


def sequence(state: CSAAscii) -> str:
    details = state.string("tSequenceFileName")
    return next((name for name in SEQUENCES if name in details), "")


def metadata(ds: Dataset, state: CSAAscii, name: str, volumes: int, warnings: list[str]):
    """Preserve writer order, including the repeated 3D pCASL LabelingDuration."""
    pairs: list[tuple[str, object]] = []
    ad_prefix = "sWipMemBlock" if b"sWipMemBlock.adFree[" in state.body else "sWiPMemBlock"

    def ad(index):
        return state.number(f"{ad_prefix}.adFree[{index}]", math.nan)

    def al(index):
        return state.number(f"sWipMemBlock.alFree[{index}]")

    def ti(index):
        return state.number(f"alTI[{index}]", math.nan)

    def present(key, value):
        if not math.isnan(value):
            pairs.append((key, float(np.float32(value))))  # json_FloatNotNan takes float

    us = 1.0 / 1000000.0
    npld = 1
    pcasl = "pcasl" in name or "PCASL" in name
    if name == "ep2d_asl":
        present("LabelingDuration", state.number("sAsl.ulLabelingDuration", math.nan) * us)
        present("PostLabelingDelay", state.number("sAsl.sPostLabelingDelay[0]", math.nan) * us)
        return pairs
    if name == "ep2d_pcasl":
        present("LabelingDistance", ad(1))
        present("PostLabelingDelay", ad(2) * us)
        present("NumRFBlocks", ad(3))
        present("LabelingDuration", (0.92 * 20.0 * ad(3)) / 1000.0)
        present("RFGap", ad(4) * us)
        present("MeanGzx10", ad(10))
        present("PhiAdjust", ad(11))
    elif name == "tgse_pcasl":
        present("LabelingDuration", ad(2) * us)
        present("RFGap", ad(4) * us)
        present("MeanGzx10", ad(10))
        present("T1", ad(12) * us)
        present("NumRFBlocks", ad(3))
        present("LabelingDuration", (0.92 * 20.0 * ad(3)) / 1000.0)
    elif name in ("ep2d_pasl", "tgse_pasl"):
        pairs.append(("PASLType", "PICORE" if name == "ep2d_pasl" else "FAIR QII"))
        present("BolusDuration", ti(0) * us)
        present("InversionTime", ti(2) * us)
    elif name == "ep2d_fairest":
        pairs.append(("PASLType", "FAIR"))
        present("PostInversionDelay", ad(2) / 1000)
        present("PostLabelingDelay", ad(4) / 1000)
    else:
        two_d = name == "to_ep2d_VEPCASL"
        fields: tuple[tuple[str, int, float], ...]
        if two_d:
            present("InversionTime", ti(2) * us)
            present("BolusDuration", ti(0) * us)
            fields = (("LabelingPulseFlipAngle", 4, 1), ("LabelingPulseDuration", 5, 1e6),
                      ("TagRFSeparation", 6, 1e6))
        else:
            fields = (("TagRFFlipAngle", 6, 1), ("TagRFDuration", 7, 1e6),
                      ("TagRFSeparation", 8, 1e6), ("MaximumT1Opt", 9, 1000),
                      *((f"Tag{i}", 10 + i, 1000) for i in range(4)))
        pairs.extend((key, al(i) / divisor) for key, i, divisor in fields if al(i) > 0)
        if two_d:
            present("LabelingPulseAverageGradient", ad(0))
            present("LabelingPulseMaximumGradient", ad(1))
            pairs.extend((key, al(i) / 1000) for key, i in (("TagDuration", 9), ("MaximumT1Opt", 10))
                         if al(i) > 0)
        delays = []
        for index in (range(11, 31) if two_d else range(30, 38)):
            if al(index) <= 0:
                break
            delays.append(al(index) / 1000)
        if delays:
            pairs.append(("PostLabelingDelay" if two_d else "InitialPostLabelDelay", delays))
            npld = len(delays)
        if two_d:
            for i in range(3, 11):
                present(f"sWipMemBlockAdFree{i}", ad(i))
        thickness = state.number("sRSatArray.asElm[1].dThickness")
        pairs.append(("TagPlaneDThickness", thickness))
        # siemensCsaAscii only initializes these three members for a positive
        # thickness. Publishing the uninitialized stack values fabricates geometry.
        if thickness > 0:
            for key, path in (("TagPlaneUlShape", "ulShape"), ("TagPlaneSPositionDTra", "sPosition.dTra"),
                              ("TagPlaneSNormalDTra", "sNormal.dTra")):
                pairs.append((key, state.number("sRSatArray.asElm[1]." + path)))
    pairs.append(("ArterialSpinLabelingType", "PCASL" if pcasl else "PASL"))
    if state.integer("sKSpace.uc2DInterpolation") <= 0:
        pairs.append(("AcquisitionVoxelSize", [float(np.float32(v)) for v in
                     (ds.PixelSpacing[1], ds.PixelSpacing[0], ds.get("SliceThickness", 0))]))
    count = 2 * npld * max(1, state.integer("lContrasts"))
    if volumes % count:
        if (volumes - 1) % count == 0:
            pairs.append(("M0Type", "Included"))
        else:
            warnings.append("Unable to determine M0Type")
    return pairs
