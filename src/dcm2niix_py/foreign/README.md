# Foreign input readers

These are independent Python source ports. They do not invoke dcm2niix, link
its library, or delegate conversion to another converter.

`parrec.py` derives from `console/nii_dicom.cpp::nii_readParRec` and
`console/nii_dicom_batch.cpp::convert_parRec` at dcm2niix
`v1.0.20241211`, commit `98ecd0bec9a1dfabd77b2be8c54c3bae97b92a55`.
Copyright (c) 2014-2021 Chris Rorden; BSD-3-Clause. Its matrix arithmetic derives
from the public-domain NIfTI routines by Robert W. Cox/NIH. See repository
`NOTICE` and `third_party_licenses/` for preserved notices.

The converter reads complete scalar V4.0/V4.1/V4.2 volumes with native REC
pixels, including constant and varying per-slice scaling. Verified layouts
include dynamic, cardiac, multiecho, complex-component, diffusion and ASL
acquisitions. PAR coordinates identify volumes and physical planes. Conflicting
coordinates and incomplete spatial grids are explicitly rejected. Declared
or measured TR is preserved when the source split path reads an uninitialized
TR array.

`ecat.py` derives from `console/nii_foreign.cpp::readEcat7` and `convert_foreign`
at the same pinned commit (Chris Rorden, 2017, BSD-3-Clause). It implements the
source native ECAT7 block/directory/data path and spatial estimate. Exact-output
evidence uses `-b n`: upstream BIDS reads uninitialized timing arrays, so default
Python BIDS is a documented deterministic subset with a compatibility warning.
Skip-collision undefined diagnostics and mixed-format scan passes are guarded.
