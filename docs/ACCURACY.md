# TotalSegmentator on Tenstorrent p150a: accuracy

Port verdict: **PASS**. `accurate`: 18 PASS, 2 NO-DATA; `fast`: 18 PASS, 2 NO-DATA.

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). Scored 2026-12-15, port code at `391c5d7`.

## How the check works

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

Every reference was recomputed from scratch on the WAVEFIVE test PC, which is why the evidence folder is named `cleanroom-v2`. No earlier reference, gate or result is used.

- `device vs fp32`: the metric of the p150a output against the fp32 output (for a similarity or an agreement, 1 is identical; for an error, 0 is identical).
- `d_device`: that value as a distance from a perfect match. `e_ref`: the same distance for the bf16 CPU output.
- `bound`: 1.5 x `e_ref` plus the floor of the metric's type (similarity 1e-05, agreement 0.001, relative_error 0.002, abs_unitless 0.002, abs_mm 0.1, abs_deg 0.1, psnr_db 1e-05).
- `verdict`: PASS when `d_device` is at most the bound. NO-DATA, NOT-GATED and INCONCLUSIVE rows keep their reason (notes below).
- **PASS** / **FAIL**: inside or outside the bound. A FAIL stays a FAIL.
- **NO-DATA**: the bf16 CPU reference cannot be computed, so there is no envelope. The p150a output is still compared with fp32, and that value is shown.
- **NOT-GATED**: the metric does not compare with fp32 (for example a batch run against a single run). It is reported, not judged.
- **INCONCLUSIVE**: a reference is missing or does not match its manifest.
- The port verdict is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else NO-DATA.
- Splits: `sample` is the input that ships with the port. `gate` and `heldout` are two fixed sets of cases chosen before the run. The names come from the earlier v1 check, where `gate` cases set the thresholds and `heldout` cases tested them; here both are judged by the same rule. `heldout` means kept out of that choice, not necessarily out of the model's training data. The other split names read `<task>-<model>@<subject>`: a TotalSegmentator task, one of its own models (`fast`, `fastest`, `fast-small` are TotalSegmentator's lower-resolution models, not the `fast` precision profile) and a dataset subject. `sample`, `gate` and `heldout` use the `total` task's `fast` model.
- Metrics by type: agreement: `voxel_label_agreement`; abs_unitless: `mean_dice_abs_delta`. Each name says what is compared with fp32 (`cosine`, `pcc`: similarity, 1 is identical; `dice`, `agreement`: overlap, 1 is identical; `err`, `delta`, `nrmse`, `mm`, `deg`: an error, 0 is identical).
- Commit hashes on this page (for example `391c5d7`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

## `accurate` profile

18 PASS, 2 NO-DATA.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sample | voxel_label_agreement | 0.99814 | 0.00186 | 0.001428 | 0.003142 | PASS |  |
| gate | voxel_label_agreement | 0.998141 | 0.001859 | 0.001427 | 0.00314 | PASS |  |
| gate | mean_dice_abs_delta | 0.000834887 | 0.0008349 | 0.001133 | 0.0037 | PASS |  |
| heldout | voxel_label_agreement | 0.998715 | 0.001285 | 0.001033 | 0.00255 | PASS |  |
| heldout | mean_dice_abs_delta | 0.00014755 | 0.0001476 | 0.0002327 | 0.002349 | PASS |  |
| body_mr-fast@s1204 | voxel_label_agreement | 0.999872 | 0.0001281 | 0.0001116 | 0.001167 | PASS |  |
| total-fastest@s0802 | voxel_label_agreement | 0.996365 | 0.003635 | 0.002236 | 0.004355 | PASS |  |
| total-fastest@s0802 | mean_dice_abs_delta | 0.00071615 | 0.0007161 | 0.00159 | 0.004385 | PASS |  |
| total_mr-fastest@s1204 | voxel_label_agreement | 0.999352 | 0.0006485 | 0.0005338 | 0.001801 | PASS |  |
| total_mr-fastest@s1204 | mean_dice_abs_delta | 0.000394366 | 0.0003944 | 0.0001267 | 0.00219 | PASS |  |
| total_v3-fastest@s0802 | voxel_label_agreement | 0.997594 | 0.002406 | 0.002044 | 0.004065 | PASS |  |
| total_v3-fastest@s0802 | mean_dice_abs_delta | 0.00215549 | 0.002155 | 0.002429 | 0.005644 | PASS |  |
| total_mr-fast@s0293 | voxel_label_agreement | 0.998932 | 0.001068 | 0.001155 | 0.002733 | PASS |  |
| total_mr-fast@s0293 | mean_dice_abs_delta | 9.40708e-05 | 9.407e-05 | 0.001232 | 0.003848 | PASS |  |
| total_v1-fast@s0802 | voxel_label_agreement | 0.999648 | 0.0003519 | 0.0005169 | 0.001775 | PASS |  |
| total_v1-fast@s0802 | mean_dice_abs_delta | 1.94592e-05 | 1.946e-05 | 5.31e-05 | 0.00208 | PASS |  |
| total_v3-fast@s0802 | voxel_label_agreement | 0.997768 | 0.002232 | 0.001934 | 0.0039 | PASS |  |
| total_v3-fast@s0802 | mean_dice_abs_delta | 0.000495244 | 0.0004952 | 0.0005377 | 0.002807 | PASS |  |
| total_v3-fast-small@s0802 | voxel_label_agreement | 0.997575 | n/a | n/a | n/a | NO-DATA | see note 1 |
| total_v3-fast-small@s0802 | mean_dice_abs_delta | 0.000455665 | n/a | n/a | n/a | NO-DATA | see note 1 |

## `fast` profile

18 PASS, 2 NO-DATA.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sample | voxel_label_agreement | 0.998298 | 0.001702 | 0.001428 | 0.003142 | PASS |  |
| gate | voxel_label_agreement | 0.998295 | 0.001705 | 0.001427 | 0.00314 | PASS |  |
| gate | mean_dice_abs_delta | 0.000591308 | 0.0005913 | 0.001133 | 0.0037 | PASS |  |
| heldout | voxel_label_agreement | 0.998776 | 0.001224 | 0.001033 | 0.00255 | PASS |  |
| heldout | mean_dice_abs_delta | 0.000349844 | 0.0003498 | 0.0002327 | 0.002349 | PASS |  |
| body_mr-fast@s1204 | voxel_label_agreement | 0.999829 | 0.0001705 | 0.0001116 | 0.001167 | PASS |  |
| total-fastest@s0802 | voxel_label_agreement | 0.995919 | 0.004081 | 0.002236 | 0.004355 | PASS |  |
| total-fastest@s0802 | mean_dice_abs_delta | 0.00108722 | 0.001087 | 0.00159 | 0.004385 | PASS |  |
| total_mr-fastest@s1204 | voxel_label_agreement | 0.999317 | 0.0006826 | 0.0005338 | 0.001801 | PASS |  |
| total_mr-fastest@s1204 | mean_dice_abs_delta | 1.35998e-05 | 1.36e-05 | 0.0001267 | 0.00219 | PASS |  |
| total_v3-fastest@s0802 | voxel_label_agreement | 0.997403 | 0.002597 | 0.002044 | 0.004065 | PASS |  |
| total_v3-fastest@s0802 | mean_dice_abs_delta | 0.00333817 | 0.003338 | 0.002429 | 0.005644 | PASS |  |
| total_mr-fast@s0293 | voxel_label_agreement | 0.998939 | 0.001061 | 0.001155 | 0.002733 | PASS |  |
| total_mr-fast@s0293 | mean_dice_abs_delta | 0.00170105 | 0.001701 | 0.001232 | 0.003848 | PASS |  |
| total_v1-fast@s0802 | voxel_label_agreement | 0.999463 | 0.0005374 | 0.0005169 | 0.001775 | PASS |  |
| total_v1-fast@s0802 | mean_dice_abs_delta | 0.000590211 | 0.0005902 | 5.31e-05 | 0.00208 | PASS |  |
| total_v3-fast@s0802 | voxel_label_agreement | 0.997539 | 0.002461 | 0.001934 | 0.0039 | PASS |  |
| total_v3-fast@s0802 | mean_dice_abs_delta | 0.000399053 | 0.0003991 | 0.0005377 | 0.002807 | PASS |  |
| total_v3-fast-small@s0802 | voxel_label_agreement | 0.99665 | n/a | n/a | n/a | NO-DATA | see note 1 |
| total_v3-fast-small@s0802 | mean_dice_abs_delta | 0.00037213 | n/a | n/a | n/a | NO-DATA | see note 1 |

## Notes

1. NO-DATA: The bf16 CPU run that sets the envelope cannot run for this network: PyTorch on a CPU has no bf16 version of one of its layers (3D average pooling). With no envelope there is no verdict. The p150a output was compared with fp32 anyway, and that value is shown. Recorded reason: ref_bf16 not computable: the upstream network cannot run after .to(torch.bfloat16) on the CPU: its residual blocks' AvgPool3d skip raises NotImplementedError ('avg_pool3d_out_frame' not implemented for 'BFloat16') in torch 2.11.0+cpu; an emulated bf16 path would change the pre-registered ref_bf16 definition.

## Disclosures

- The bf16 CPU reference of `total_v3-fast-small` could not run, so its rows are NO-DATA. The first reference run raised the error; the record that marks the reference as not computable was committed after that run and before any device run. The accuracy-gate addendum discloses this ([section 3](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md)).

## Evidence

- [`cleanroom-v2/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json)
- [`eval/v2/reference_manifest.v2.json`](../eval/v2/reference_manifest.v2.json) (reference manifest)
- [`cleanroom-v2/device.attempt1.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.attempt1.log)
- [`cleanroom-v2/device.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.log)
- [`cleanroom-v2/refs.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/refs.log)

The reference tensors themselves are not shipped; the manifest records the sha256 of each one.

## Reproduce

The run needs this port installed in the tt-metal Python environment and a p150a. The CPU settings below are the pre-registered ones; `results.json` records them under `host.env`. The references ran with torch `2.11.0+cpu`.

```bash
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python code/scripts/cleanroom_v2.py refs     # fp32 and bf16 CPU references and their manifest
python code/scripts/cleanroom_v2.py device   # every profile on the p150a, then the scores
python code/scripts/cleanroom_v2.py score    # the verdicts again, from the saved outputs
```

The inputs of each split are listed, with their sha256, under `inputs` in the reference manifest. The reference tensors are not shipped: compare the ones you recompute with the sha256 values in the manifest.
