# Serving TotalSegmentator on Blackhole with tt-model-manager

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


This repo is the authoring source of the tt-model container package `1c99/totalsegmentator-p150`
(`kind: tt-dit-server`, schema 5.1). `tt-model.yaml` is the manifest, `code/` the port, and
`code/tt_totalseg/server/app.py` the ASGI app uvicorn runs. Weights are a pinned pointer, never in the image.

| item | value |
|---|---|
| tt-metal | `https://github.com/tenstorrent/tt-metal.git` @ `18b718f8cc9c9f15ecec754e28489d1dc915dd81` (`v0.81.0-rc1`), unpatched |
| weights | the unmodified zips of the [TotalSegmentator GitHub weight releases](https://github.com/wasserth/TotalSegmentator/releases), downloaded by the app from the URL `code/tt_totalseg/variants/registry.json` pins for each one; nothing is re-hosted. `brain_aneurysm` (CC-BY-NC-4.0) is served only with `TOTALSEG_ALLOW_NONCOMMERCIAL=1`. Every zip and checkpoint sha256 is checked against the registry |
| default variant | `total/fast` (task 297, `Dataset297_TotalSegmentator_total_3mm_1559subj.zip`, 135 MB) |
| app | `tt_totalseg.server.app:app` (uvicorn; the lifespan does weights, then device, then warm-up) |
| device recipe | `ttnn.open_device(device_id, l1_small_size=32768, dispatch_core_config=DispatchCoreConfig(ETH))` (`code/tt_totalseg/tt/__init__.py`); `TT_DISPATCH_CORE_TYPE=worker` switches to worker dispatch. Every simulator run used the ETH config with `TT_METAL_SLOW_DISPATCH_MODE=1`, so fast ETH dispatch itself has not run; `/health` `device` reports the dispatch and compute grid the chip actually opened with |
| hardware | one Blackhole p150 (`hardware: p150`, `mesh_device: P150`, `TT_MESH_SHAPE=1x1`) |
| profiles | `fast`, `accurate` (default); `TOTALSEG_PROFILE` selects the row of `code/tt_totalseg/tt/profiles.py` |

## 1. Run on the host (no Docker)

### Mac or any CPU host: the `cpu_fp32` backend

The fp32 CPU reference serves the same HTTP contract without a device. From the repo root, with the task-297 weights
unpacked under `<weights root>` (`code/scripts/fetch_weights.py` writes them):

```bash
pip install -e ".[server,test]"
TOTALSEG_BACKEND=cpu_fp32 TOTALSEG_WEIGHTS_DIR=<weights root> PYTHONPATH=code \
  python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_totalseg.server.app:app &
S=$!; python code/tt_totalseg/server/smoke_test.py --url http://127.0.0.1:20000 --wait 600 --pid $S \
  --expect-backend cpu_fp32 --variant total/fast --out smoke.json; R=$?; kill -INT $S; wait $S; echo exit=$R
```

The smoke test prints one `PASS` or `FAIL` line. It checks `/health`, `/info`, `/v1/models`, the keys of a
`/predict` response on the sample CT and the 400 of a malformed request. It does not compare the label map with a
reference: this release does not ship the sample's stored fp32 reference. `--variant` is what skips that
comparison; without it the script stops with `FileNotFoundError` after `/predict`.

### ttsim: the `tt` backend on the simulator

On the Blackhole simulator (ttsim v1.12.1 with tt-metal `18b718f8`, here inside a Lima VM) the Python API runs
unchanged. One 112 x 112 x 128 tile takes on the order of an hour of simulator time, so runs are detached and the
warm-up tile is skipped:

```bash
limactl shell <vm> bash -lc 'source ~/ttsim-env.sh; cd <repo>; export PYTHONPATH=$PWD/code:<site dir>; \
  export TOTALSEG_WEIGHTS_DIR=<weights root>; \
  setsid nohup python examples/quickstart.py --backend tt --profile accurate --no-warmup --out-dir <out> \
    > <out>.log 2>&1; echo $? > <out>.exit' &
```

`tools/vm_run.sh` and `tools/vm_detach.sh` (repo only, not shipped) wrap the same thing for every device test. Simulator run times
are not hardware latency.

### p150

Run on the p150a of the test PC on 2026-12-10. The stock tt-metal tree does not open a p150 with Ethernet
dispatch, so set `TT_DISPATCH_CORE_TYPE=worker` (11 x 10 grid), and point `TOTALSEG_WEIGHTS_DIR` at the unpacked
weights:

```bash
pip install -e ".[server,test]"                      # in the tt-metal python_env at 18b718f8
export TT_DISPATCH_CORE_TYPE=worker TOTALSEG_WEIGHTS_DIR=<weights root>
cd code && python -m pytest -q tt_totalseg/tests/test_pcc_device.py tt_totalseg/tests/test_e2e_device.py && cd ..
python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_totalseg.server.app:app &
S=$!; python code/tt_totalseg/server/smoke_test.py --url http://127.0.0.1:20000 --wait 3600 --pid $S --expect-backend tt \
  --profile accurate --variant total/fast; R=$?; kill -TERM $S; wait $S; exit $R
```

As on the CPU, `--variant` skips the comparison with the stored reference, which is not in this release.

Boot log landmarks: `Loading weights` -> `Opening device` -> `Warming up: <model>` -> `Warmup complete` -> uvicorn
`Application startup complete`. A startup failure raises and uvicorn exits non-zero; there is no CPU fallback. SIGTERM
closes the model and the device.

## 2. Package, serve, push

Run every `tt-model` command from this directory (`source.tt_metal` and `extra_code[].root` are CWD-relative) and
point `--out` outside it.

```bash
# offline validation (no Docker, no device): must print VALID
python -c "from tt_kernel.container_manifest import load_container_manifest as L; m = L('tt-model.yaml', check_sources=True); p = m.resolve_profile(); print('VALID', m.name, m.kind, p.hardware, p.mesh_device)"

# build (requires amd64 + Docker)
tt-model package --container tt-model.yaml --out <build dir>

# serve + smoke + stop, once per serve profile (requires amd64 + Docker + p150). In this release the smoke
# step fails: the stored fp32 reference it compares the label map with is not shipped.
bash code/scripts/container_smoke.sh <build dir>/totalsegmentator-p150 20000 --profile accurate
bash code/scripts/container_smoke.sh <build dir>/totalsegmentator-p150 20000 --profile fast

# publish (requires the owner and an HF token)
cp -r PYTHON.md SERVING.md tt-model.yaml pyproject.toml build_info.json examples media patches <build dir>/totalsegmentator-p150/
tt-model push <build dir>/totalsegmentator-p150 --publish
```

The v0.2.5 package was built from the `v0.2.5` tag and published on 2026-12-22. Its served smoke test passed in both
profiles that day with the development repository's harness, which holds the stored reference.

`weights:` in `tt-model.yaml` points at this package's own copy of `registry.json`, not at weights: the app does not
read it (it downloads from the upstream releases), but schema 5.1 requires a Hub repo, and no Hub repo holds the
TotalSegmentator weights.

## 3. Request and response contract

### 3.1 Request (`POST /predict`, `application/json`; unknown fields are a 422)

| field | meaning |
|---|---|
| `image` | `{"format": "nifti", "data": "<base64 of a .nii or .nii.gz file>"}`; 3D; any orientation; voxel spacing 0.05-50 mm in both the header pixdim and the affine (sform/qform), and the affine's spacing is the one the size limit uses, since resampling uses it; at most `TOTALSEG_MAX_INPUT_VOXELS` voxels as sent and `TOTALSEG_MAX_VOXELS` after resampling to the variant's network spacing |
| `variant` | optional; a name from `GET /info` `variants` (default `$TOTALSEG_VARIANT`, `total/fast`) |
| `return_segmentation` | optional, default `true`; `false` omits the label map |

### 3.2 Response (200)

`model`, `variant`, `backend`, `profile`, `shape`, `affine`, `label_image_sha256`, `n_labels`, `voxel_counts`,
`parts` (every nnU-Net model run with its checkpoint sha256s), `network_input_shapes`, `segmentation`
(`{"format": "nifti", "encoding": "gzip+base64", "data": ...}`), `timing_ms` (`load`, `resample_in`,
`part_<task id>`, `resample_out`, `call` from the model; `decode` (base64, header checks, voxel read and any weight
download), `lock_wait` (time queued for the device), `model_call`, `total` from the server). `/`, `/health`,
`/v1/health`, `/info` and `/v1/models` run on the event loop, so they answer while every worker thread waits for the
device.

Other routes: `GET /` (routes), `GET /health` and `GET /v1/health` (always 200: `status` `ok`, `starting` or
`error`, plus `backend`, `profile`, `device`, `error`), `GET /info` (backend, profile, precision row, weights source,
default and warm variants, the served variants, input and output description, boot time), `GET /v1/models` (a stub).

### 3.3 Errors

| code | when |
|---|---|
| 400 | invalid base64, empty, truncated or unreadable image, not 3D, RGB or other non-scalar voxels, a .nii.gz that decompresses past `TOTALSEG_MAX_NIFTI_MB`, voxel spacing outside 0.05-50 mm (pixdim or affine), an affine with no orientation (spatial columns not independent, or so close to it that the determinant is under 0.001 of the product of the column lengths), an axis that resampling to the network spacing would leave with 0 voxels (for example one 1 mm slice on a 3 mm variant), more than `TOTALSEG_MAX_INPUT_VOXELS` voxels as sent or `TOTALSEG_MAX_VOXELS` after resampling, a variant this package does not run (with the reason). All of these are checked from the NIfTI header before the request waits for the device |
| 413 | request body above `TOTALSEG_MAX_BODY_MB`, counted as it streams in (a chunked body is cut off at the limit) |
| 422 | schema error (unknown field, wrong type, `format` other than `nifti`) |
| 503 | the model is still starting, or failed to start (the error is in the detail); or `TOTALSEG_MAX_QUEUE` `/predict` requests are already admitted, answered before the body is read, with `Retry-After: 10` |
| 500 | an inference failure, with its detail; NaN or inf in a network tile output, the blended logits or the fold average, naming which (`NonFiniteOutput`), never an all-background 200 |

### 3.4 Environment the app reads (never at import)

The input limits (`TOTALSEG_MAX_NIFTI_MB`, `TOTALSEG_MAX_INPUT_VOXELS`, `TOTALSEG_MAX_VOXELS`),
`TOTALSEG_ALLOW_NONCOMMERCIAL` and `TOTALSEG_DOWNLOAD_TIMEOUT_S` are read on every request; the rest at start-up.

| variable | default | meaning |
|---|---|---|
| `TOTALSEG_BACKEND` | `tt` | `tt` or `cpu_fp32`; the image pins `tt` |
| `TOTALSEG_PROFILE` | `accurate` | precision profile (`fast`, `accurate`) |
| `TOTALSEG_VARIANT` | `total/fast` | default variant of requests |
| `TOTALSEG_PRELOAD` | the variant | comma list of variants built and warmed at start-up |
| `TOTALSEG_WARMUP` | `1` | `0` skips the zero-tile warm-up |
| `TOTALSEG_WEIGHTS_DIR` | unset | local weights root; no download |
| `TOTALSEG_CACHE` | `~/.cache/tt_totalseg` | where the upstream zips are downloaded and unpacked |
| `TOTALSEG_MAX_BODY_MB` | `512` | request body limit (413) |
| `TOTALSEG_MAX_QUEUE` | `2` | `/predict` requests admitted at once (reading the body, decoding, waiting for the device or on it); one more is a 503 with `Retry-After`. Each admitted request can hold its body and a decoded volume, so host memory grows with it |
| `TOTALSEG_ALLOW_NONCOMMERCIAL` | `0` | `1` serves `brain_aneurysm` (CC-BY-NC-4.0 weights, non-commercial use only); otherwise it is a 400 naming the licence and it is not listed in `/info` `variants` |
| `TOTALSEG_DOWNLOAD_TIMEOUT_S` | `60` | socket timeout of the upstream release download |
| `TOTALSEG_MAX_NIFTI_MB` | `2048` | decompressed .nii.gz limit (400) |
| `TOTALSEG_MAX_VOXELS` | `235929600` (512 x 512 x 900, upstream's triple-split threshold) | voxel limit of the image after resampling to the network spacing (400). Host memory grows with it: the fp16 logits alone take 2 bytes x classes x resampled voxels |
| `TOTALSEG_MAX_INPUT_VOXELS` | `536870912` (512 x 512 x 2048) | voxel limit of the image as sent (400); the image is read whole as float64 before resampling, about 4.3 GB at the default |
| `TT_MESH_SHAPE` | `1x1` | anything else is refused |
| `TT_DEVICE_ID` | `0` | chip to open |
| `TT_DISPATCH_CORE_TYPE` | `eth` | `eth`, `worker` (first fallback if ETH dispatch fails at bring-up; an 11 x 10 compute grid on ttsim, against 12 x 10 for `eth`, both in slow-dispatch mode), or `auto` (`eth` only when the tt-metal tree has the Blackhole ETH-dispatch patch, else `worker` with a warning; the pinned 18b718f8 tree does not have it) |

## 4. Caveats

- On the p150a of the test PC (2026-12-10, worker dispatch, fused InstanceNorm kernel): the device tests, all
  20 served variants end to end in both profiles (one subject each), the server in both profiles, and the
  speed tables (`docs/PERFORMANCE.md`, evidence under `packaging/evidence/p150/wavefive-r7-9700x/`). Their accuracy check v2 results are in `docs/ACCURACY.md`. Trace replay ran (opt-in,
  no measurable speedup); 2 command queues and Ethernet dispatch have not run on the card (the stock tree does not
  open a p150 with Ethernet dispatch).
- A variant that is not preloaded downloads its weights on its first request before that request waits for the
  device, so other requests keep running during the download; it then builds its networks on the device under the
  lock. The upstream release download (`brain_aneurysm`) times out after `TOTALSEG_DOWNLOAD_TIMEOUT_S` without data
  (a per-read timeout, not a total deadline: an upstream that keeps sending slowly holds one `TOTALSEG_MAX_QUEUE` slot
  until it finishes);
  Hub downloads use `HF_HUB_DOWNLOAD_TIMEOUT`.
- Batch 1, one chip; requests are serialized under one lock, and at most `TOTALSEG_MAX_QUEUE` (2) are admitted at once.
- A request holds its admission slot while its body streams in, and there is no deadline on reading the body: two
  clients that upload slowly hold both `TOTALSEG_MAX_QUEUE` slots, and every other `/predict` gets a 503 until they
  finish or disconnect. The uvicorn commands here bind to 127.0.0.1. The `tt-model` container does not: `tt-model
  serve` starts uvicorn on 0.0.0.0 inside it and publishes the port with `docker --publish <port>:<port>`, which
  listens on every host interface. A container, or any server reachable from other hosts, needs a firewall or a
  reverse proxy in front that buffers request bodies and times out slow uploads.
- `tt-model package --container` needs amd64 and Docker; the v0.2.5 package was built that way. `container_smoke.sh`
  from this repository needs the stored reference (section 2).
- Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.
