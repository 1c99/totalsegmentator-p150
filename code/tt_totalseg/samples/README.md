# Samples

> **Release v0.2.** The `*.reference.json` files described here are not in this release. Accuracy check v2
> results are in `docs/ACCURACY.md`.


Research use only. Not a medical device. Not for diagnosis.

| file | sha256 | bytes |
| --- | --- | --- |
| `totalseg_s0802_ct_3mm.nii.gz` | `b80b74307dd2fe0da443d3dda3cd7fba83973a105f7db277117c9f5ac0781238` | 1156434 |
| `totalseg_s0802_ct_3mm.reference.json` | (text) | 2772 |
| `totalseg_s0802_ct_3mm.reference.seg.nii.gz` | `d9a4ed54dc1ef98497049bdc96319cec20715a9bdc234b11d9db869e6510c9a3` | 46323 |

## `totalseg_s0802_ct_3mm.nii.gz`

- Source: TotalSegmentator dataset v2.0.1, subject `s0802`, https://zenodo.org/records/10047292
- Authors: Wasserthal J. et al., "TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images", Radiology: Artificial Intelligence 2023, https://doi.org/10.1148/ryai.230024
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- Changes: resampled from 1.5 mm to 3.0 mm isotropic with `totalsegmentator.resampling.change_spacing` (order 1) and cast to int16 by `code/scripts/make_samples.py`. No other change.

## `totalseg_s0802_ct_3mm.reference.json`, `totalseg_s0802_ct_3mm.reference.seg.nii.gz`

Output of this package's fp32 CPU reference (`cpu_fp32` backend, variant `total/fast`, task 297 weights, Apache-2.0) on the sample above: the label map's sha256, shape, affine and per-class voxel counts, and the label map itself (uint8 NIfTI). The upstream TotalSegmentator 2.18.0 CLI (`--fast -ta total`) gives the same label map (`upstream_cli_voxels_differing: 0`). Derived from the CC BY 4.0 sample; same licence and attribution. The weights are not redistributed here.
