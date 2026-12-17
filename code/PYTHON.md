# Python API: TotalSegmentator on Blackhole

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


Use this API from Python code (a pipeline, a notebook, a batch job over a dataset). You do not need the HTTP server:
the server calls this API, so `POST /predict` returns exactly what `model(...)` returns, plus request timings.

## Install

Install the package on top of an environment that already has `ttnn` (a tt-metal `python_env` at `v0.81.0-rc1`,
`18b718f8`, or the tt-model container). From the root of the model repository (the directory that holds
`pyproject.toml` and `code/`):

```bash
pip install -e .                        # the Python API
pip install -e ".[server,test]"         # + the HTTP server and the tests
```

The pip project is the repository's top-level `pyproject.toml`; it installs `code/tt_totalseg`. TotalSegmentator
2.18.0, nnU-Net v2 2.8.1 and dynamic-network-architectures 0.4.4 come from PyPI and provide the pre- and
post-processing and the reference networks. Without `ttnn`, only the `cpu_fp32` backend runs.

| You want to run | Extras |
|---|---|
| the Python API | none |
| the HTTP server (`tt_totalseg.server.app`, see `SERVING.md`) | `server` |
| host tests (no device; device tests are skipped): `cd code && python -m pytest -q -m "not device"` | `server,test` |
| device tests: `cd code && python -m pytest -q tt_totalseg/tests/test_pcc_device.py tt_totalseg/tests/test_e2e_device.py` | `test` |

## Quickstart

```python
from tt_totalseg import TotalSegmentator

with TotalSegmentator.from_pretrained(device_id=0) as model:
    out = model("code/tt_totalseg/samples/totalseg_s0802_ct_3mm.nii.gz")   # TotalSegmentator dataset CT, CC BY 4.0
print(out.to_dict(include_segmentation=False))
out.save("seg.nii.gz")
```

`examples/quickstart.py` runs this snippet on the shipped sample and writes `quickstart.json` and
`quickstart.seg.nii.gz`. `python examples/quickstart.py --backend cpu_fp32` runs it without a device.

## `TotalSegmentator.from_pretrained(...)`

```python
TotalSegmentator.from_pretrained(
    *,
    profile=None,        # "fast" | "accurate"; default $TOTALSEG_PROFILE, then "accurate"
    backend=None,        # "tt" | "cpu_fp32"; default $TOTALSEG_BACKEND, then "tt"
    device_id=None,      # chip to open; default $TT_DEVICE_ID, then 0
    weights_dir=None,    # local weights root (no download); default $TOTALSEG_WEIGHTS_DIR
    variant=None,        # default variant of calls; default $TOTALSEG_VARIANT, then "total/fast"
    preload=None,        # variants built now; default $TOTALSEG_PRELOAD (comma list), then [variant]
    warmup=None,         # run one zero tile per preloaded network; default $TOTALSEG_WARMUP, then on
) -> TotalSegmentator
```

What it does, in order:

1. Resolves the weights of every preloaded variant before the chip is opened, so a download problem never claims the
   chip. Sources: `weights_dir`, then `$TOTALSEG_WEIGHTS_DIR`, then the zips of the
   [TotalSegmentator GitHub weight releases](https://github.com/wasserth/TotalSegmentator/releases), downloaded and
   unpacked into `$TOTALSEG_CACHE` or `~/.cache/tt_totalseg`; nothing is re-hosted. `brain_aneurysm` weights
   (CC-BY-NC-4.0, non-commercial use only) are served only with `TOTALSEG_ALLOW_NONCOMMERCIAL=1`. Every zip and every checkpoint is checked
   against the sha256 in `code/tt_totalseg/variants/registry.json`; a mismatch raises.
2. Opens the chip (`tt` backend): ETH dispatch (`TT_DISPATCH_CORE_TYPE=worker` or `auto` to change it),
   `l1_small_size=32768`. `model.device_info` reports the dispatch and compute grid the chip opened with.
3. Builds every network of the preloaded variants on the device (`tt/network.py`, precision from `tt/profiles.py`).
4. Warm-up (below).

A local weights root has the layout of the upstream zips unpacked: nnU-Net v2 model folders at the root
(`Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/...`)
and v1 folders under `v1/`.

## Warm-up

With warm-up on, `from_pretrained` runs one zero tile through every network of the preloaded variants. This compiles
the device programs and uploads the weights, so the first request does not pay for it. A variant that was not
preloaded is built (and its weights downloaded) on its first call.

## Call: `model(image, variant=None)`

`image` is a NIfTI path, the bytes of a `.nii` or `.nii.gz` file, a nibabel image, or `(array, 4x4 affine)`. It must be
3D. `variant` is any name in `model.servable_variants`, for example `total/fast`, `total/default`,
`total_v3/fast:small`, `total_mr/default`, or `brain_aneurysm` once `TOTALSEG_ALLOW_NONCOMMERCIAL=1` is set.

The call reorients the image to the closest canonical orientation, resamples it to the variant's spacing, runs
nnU-Net preprocessing, tiles it with the variant's patch size and step (Gaussian blending, no mirroring), runs every
tile on the device, averages folds, combines multi-part variants by class name as upstream does, and resamples the
label map back to the input geometry. A variant this package does not run, an unreadable image or a non-3D image
raises `tt_totalseg.api.InputError` (a `ValueError`) with the reason.

## Output

`SegmentationOutput`:

| attribute / method | meaning |
|---|---|
| `labels` | uint8 array in the input geometry; value `i` is class `i` of the variant |
| `affine` | 4 x 4 affine of the label map (the input's) |
| `class_names` | `{index: name}` of the variant |
| `voxel_counts()` | `{name: voxels}` of every class present |
| `parts` | every nnU-Net model run, with its checkpoint sha256s |
| `network_input_shapes` | the preprocessed volume shape per model |
| `timing_ms` | `load`, `resample_in`, `part_<task id>`, `resample_out`, `call` |
| `nifti()`, `save(path)`, `nifti_gz_bytes()` | the label map as a NIfTI image or file |
| `to_dict(include_segmentation=True)` | the JSON body of `POST /predict` (without the server's `decode`, `model_call`, `total`) |

## Lifetime and information

`with ... as model:` or `model.close()` releases the networks and closes the chip. `model.info` gives the weights
source, the default and warm variants, the served variants and the precision row of the profile; `model.device_info`
gives the backend, device id, dispatch and grid.

## Tests

| test | needs |
|---|---|
| `test_server_host.py` | nothing: the HTTP contract with a stub model |
| `test_api_host.py` | task-297 weights: `cpu_fp32` reproduces the stored sample reference, `/predict` equals `model(...)` |
| `test_arch.py`, `test_registry.py`, `test_host.py`, ... | weights for some tests; the engine contract for all 62 registry models |
| `test_pcc_device.py` + `test_pcc_device.gates.json` | ttnn: per-stage PCC of task 297 vs fp32 CPU, both profiles, with a negative control |
| `test_family_pcc_device.py` | ttnn: per-stage PCC of one model per architecture family |
| `test_e2e_device.py` + `test_e2e_device.gates.json` | ttnn: the production path on the sample, gate and held-out CTs vs fp32 CPU |

Gates are frozen at their first passing run and never loosened.

## Limits

- Batch 1, one image per call, one chip. Calls are not thread-safe; the server serializes them under one lock.
- 20 of the 45 public variants run here; the others need upstream crop cascades or task-specific post-processing.
- Images above 512 x 512 x 900 voxels after resampling to the network spacing are refused (upstream splits them),
  as are images above 512 x 512 x 2048 voxels as sent (`TOTALSEG_MAX_INPUT_VOXELS`).
- Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.
