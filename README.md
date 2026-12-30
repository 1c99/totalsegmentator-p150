**Research use only. Not a medical device. Not for diagnosis or treatment.**

# TotalSegmentator on Tenstorrent p150a

TotalSegmentator CT and MR anatomy segmentation running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/totalsegmentator-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/totalsegmentator-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Segments one 3D CT or MR volume (`.nii` or `.nii.gz`) into a uint8 label map in the input geometry, with per-class voxel counts. The default variant, `total --fast`, has 117 classes.
- Serves 20 TotalSegmentator variants chosen per request: v1, v2 and v3 `total`, `total_mr`, `body_mr`, `vertebrae_mr`, `vertebrae_body`, `breasts`, `trunk_cavities` and `brain_aneurysm` (non-commercial, opt-in).
- Runs every network tile on the p150a (`tt`) or on any CPU in fp32 (`cpu_fp32`). Pre- and post-processing are the upstream TotalSegmentator and nnU-Net v2 functions.
- Two precision profiles: `accurate` (the default, HiFi4) and `fast` (HiFi2). InstanceNorm runs as one custom kernel with fp32 statistics in both.
- Serves `POST /predict`, `GET /health` and `GET /info` with FastAPI.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Network forward on the device, one tile (p50, N=10) | 100.3 | 102.6 | ms |
| Python `model(sample CT)` call (p50, N=10) | 869.1 | 840.2 | ms |
| Served `POST /predict`, sample CT, client wall (p50, N=10) | 916.2 | 855.6 | ms |

Source: [`speed/conv3d_blocks/served_accurate_fused1_tileio_device.json`](packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/served_accurate_fused1_tileio_device.json), [`speed/conv3d_blocks/served_fast_fused1_tileio_device.json`](packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/served_fast_fused1_tileio_device.json), [`speed/conv3d_blocks/warm_total_fast_accurate_fused1_tileio_device.json`](packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/warm_total_fast_accurate_fused1_tileio_device.json), [`speed/conv3d_blocks/warm_total_fast_fast_fused1_tileio_device.json`](packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/warm_total_fast_fast_fused1_tileio_device.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/totalsegmentator-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a** (it runs; accuracy is in [Accuracy](#accuracy)).

Every speed row and how it was measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/totalsegmentator-p150
cd totalsegmentator-p150
pip install -e ".[server]"
```

**Run.**

```python
from tt_totalseg import TotalSegmentator

with TotalSegmentator.from_pretrained(backend="cpu_fp32") as model:   # on a p150a: backend="tt", with TT_DISPATCH_CORE_TYPE=worker set
    out = model("code/tt_totalseg/samples/totalseg_s0802_ct_3mm.nii.gz")
print(out.to_dict(include_segmentation=False))
out.save("seg.nii.gz")
```

**Serve.**

```bash
TT_DISPATCH_CORE_TYPE=worker python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_totalseg.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Accuracy

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

Accuracy check v2 compares each p150a output with the fp32 output of the same model on a CPU.
The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

| profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 20 | 18 | 0 | 2 | 0 | 0 |
| `fast` | 20 | 18 | 0 | 2 | 0 | 0 |

Port verdict: **PASS** (no row failed, and at least one passed). Scored on 2026-12-15 on the test PC's p150a, code at `391c5d7`.

Rows that did not pass:

- 2 `accurate` and 2 `fast` rows: **NO-DATA**. The bf16 CPU run that sets the envelope cannot run for this network: PyTorch on a CPU has no bf16 version of one of its layers (3D average pooling). With no envelope there is no verdict. The p150a output was compared with fp32 anyway, and that value is shown. Recorded reason: ref_bf16 not computable: the upstream network cannot run after .to(torch.bfloat16) on the CPU: its residual blocks' AvgPool3d skip raises NotImplementedError ('avg_pool3d_out_frame' not implemented for 'BFloat16') in torch 2.11.0+cpu; an emulated bf16 path would change the pre-registered ref_bf16 definition. Device vs fp32, still measured: voxel_label_agreement 0.99665 to 0.997575; mean_dice_abs_delta 0.00037213 to 0.000455665.

The speed numbers above come from separate runs, not from this check. Commit hashes on this page (for example `391c5d7`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

Every row with its numbers: [docs/ACCURACY.md](docs/ACCURACY.md). Evidence: [`cleanroom-v2/results.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json), [`eval/v2/reference_manifest.v2.json`](eval/v2/reference_manifest.v2.json) (reference manifest).

## Limitations

- Research use only. `brain_aneurysm` weights are CC-BY-NC-4.0; the server refuses that variant unless the operator sets `TOTALSEG_ALLOW_NONCOMMERCIAL=1`.
- Input is one 3D NIfTI per request: no DICOM, no 4D series. Images above 512 x 512 x 900 voxels after resampling to the network spacing return 400.
- 20 of the 45 public variants are served. Organ-cropping specialists, `body/fast`, `body/default`, `vertebrae_pp` and `vertebrae_pp_refined` return 400. No `roi_subset`, test-time augmentation or statistics.
- On the stock tt-metal tree a p150 does not open with Ethernet dispatch, so both serve profiles set `TT_DISPATCH_CORE_TYPE=worker`.
- Batch 1, one chip. The first request for a variant that is not preloaded downloads its weights and builds its device program. 2 command queues have not run.

## Citation

Cite the TotalSegmentator paper: J. Wasserthal et al.,
[TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images](https://doi.org/10.1148/ryai.230024),
Radiology: Artificial Intelligence (2023).

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** The code downloads them at run time from the
  authors' [TotalSegmentator GitHub weight releases](https://github.com/wasserth/TotalSegmentator/releases), at the
  URL `code/tt_totalseg/variants/registry.json` pins for each zip, and sha256-checks every zip and checkpoint against
  that file before it is loaded.
- **Upstream terms.** Licences are per variant, as upstream states them: Apache-2.0 for the v2, v3 and MR tasks
  ([TotalSegmentator README](https://github.com/wasserth/TotalSegmentator): "openly available for any usage"),
  [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) for the v1 `total_v1` tasks
  ([Zenodo 6802342](https://zenodo.org/records/6802342) and related records), and
  [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) for `brain_aneurysm` (non-commercial use only,
  served only when the operator sets `TOTALSEG_ALLOW_NONCOMMERCIAL=1`). Your use of the weights is governed by those
  terms.
- **Download.** The releases are public and not gated, so no token is required. The server and the Python API
  download a variant's zips on first use into `$TOTALSEG_CACHE` (default `~/.cache/tt_totalseg`). To download ahead
  of time, or to run without network access, fetch the zip yourself and check it against the registry:

  ```bash
  curl -LO https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/Dataset297_TotalSegmentator_total_3mm_1559subj.zip
  shasum -a 256 Dataset297_TotalSegmentator_total_3mm_1559subj.zip
  # 0baa2c8de2975600eb31801dd5c1825cd2b356f794498659cf3348714c073394, the zip_sha256 of task 297 in registry.json
  ```

  `python code/scripts/fetch_variant_weights.py --ids 297` downloads, checks and unpacks the zips into
  `$TT_TOTALSEG_DATA/weights` (default `~/.cache/tt_totalseg/weights`); point `TOTALSEG_WEIGHTS_DIR` there to run
  without downloading.
- **Model card.** The Hugging Face card leaves `base_model` unset: no Hugging Face repo holds the weights this
  package serves, and naming this package would be a self-loop. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).
- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are
  in [NOTICE](NOTICE).
- **Data.** The sample CT and the renders in `media/` are from the TotalSegmentator dataset v2.0.1 (Wasserthal et
  al.), CC BY 4.0. `eval/v2/` and `packaging/evidence/` hold checksums and numbers measured on subjects of that
  dataset and of the TotalSegmentator MRI dataset v3.0.0, also CC BY 4.0, not image data. The sample's stored fp32
  reference output is not in this release. See [NOTICE](NOTICE) and `code/tt_totalseg/samples/README.md`.
