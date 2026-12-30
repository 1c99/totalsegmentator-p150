# Changelog

All notable changes to totalsegmentator-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.6] - 2026-12-31

### Changed

- `__version__` in `code/tt_totalseg/__init__.py` is 0.2.6, equal to the release tag. It is the only file under `code/`
  that changes. The container image
  was not rebuilt; it was built from v0.2.5 and reports 0.2.5.
- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section 4(d)).
- Docs wording only: the machine the numbers were measured on is now called "the test PC". That wording change touched no code, number or link.

### Fixed

- `SERVING.md`: the smoke test commands now pass `--variant total/fast`. As written they stopped with `FileNotFoundError`,
  because this release does not ship the sample's stored fp32 reference. With `--variant` the script checks the server and
  compares no label map. Both forms were run on 2026-12-31 on the test PC's CPU (`cpu_fp32`): without the option the
  error, with it `PASS`.
- `SERVING.md`: it said the container package had not been built, served or published. v0.2.5 was.
- `README.md`: the data note named `eval/upstream/` and a sample reference output, which this release does not ship. The
  Python snippet says which dispatch setting a p150a needs.
- `tt-model.yaml`: the `fast` serve profile said bf16 InstanceNorm statistics. The default fused kernel computes them in
  fp32 and holds scale and shift in bf16.

## [0.2.5] - 2026-12-22

### Fixed

- **Wrong output of `total_v1/fast` (task 256) in 0.2.4.** Its conv3d output blocks (tt-med-common 0.4.1) could hold more
  than 64 voxels without being a multiple of 32. The op then overruns its patch buffer once a core runs a second block. On
  the p150a one tile of task 256 gave logits PCC 0.650 against fp32 and 72.6% of its labels; it now gives 0.99999 and
  99.95%. Blocks hold at most 64 voxels or a multiple of 32 (tt-med-common 0.4.2). If you ran `total_v1/fast` with 0.2.4,
  run it again. The op bug is known upstream: tenstorrent/tt-metal#62483 is an open fix for it.
- The other served variants were not affected. The rule also hits tasks 913 (`lung_nodules`) and 552 (`ventricle_parts`),
  which this package does not serve.
- Checked on the p150a (2026-12-22): one tile of each of the 26 network shapes behind the 62 registry models is
  bit-identical to the 64-voxel blocks of 0.2.3, and the accuracy check v2 gives the same value in every row of
  `docs/ACCURACY.md`. `total` (task 297) keeps its blocks and its speed. Rows:
  `packaging/evidence/p150/wavefive-r7-9700x/conv3d_blocks_0.4.2/summary.json`.

### Added

- `test_blocking.py`: every conv of every registry network gets a block the op can run.

## [0.2.4] - 2026-12-20

### Added

- `docs/MODEL_CARD.md`: why the model card leaves `base_model` unset (no Hugging Face repo holds the TotalSegmentator
  v2 weights this package serves, and naming this package would be a self-loop), and how the one package-checker
  exception this causes is bounded.
- `tools/p150_warm_bench.py --tile-io host|device` measures either tile I/O path.

### Changed

- `packaging/ci/suite.yaml` and `packaging/ci/bench_baseline.json`: the regression baseline of the Python call is the
  2026-12-19 record of this code (`speed/conv3d_blocks/`).
- The UNet engine, the fused InstanceNorm and its kernels now come from tt-med-common 0.4.1 (vendored under
  `code/tt_totalseg/_vendor/`); `tt/network.py` and `tt/profiles.py` keep this port's `TT_TOTALSEG_*` switches. The
  sha256 of every device output of both profiles is the same before and after on the p150a (`tools/bitcheck.py` of
  tt-med-common, recorded on the change before its commit; the records are in the development repository).
- Tile I/O on the device is the default (`TT_TOTALSEG_TILE_IO=device`; `host` keeps the old path): each tile goes up
  at its real channel count and is padded and permuted on the device, and only the real logit channels are read back.
  Logits and label maps are bit-identical to the host path. On the p150a (2026-12-19, both paths back to back) a warm
  `model(sample CT)` call went from 1212.8 to 874.8 ms (`accurate`) and 1121.7 to 845.0 ms (`fast`).
- conv3d output blocks from a p150a sweep (tt-med-common 0.4.1): 256 or 512 voxels a block instead of 64, channel
  blocks unchanged. The sha256 of every device output is unchanged (recorded the same way); the device forward of one
  tile falls from 129.8 to 100.2 ms (`fast`) and 131.5 to 102.4 ms (`accurate`).
- The README speed table, the model card and `docs/PERFORMANCE.md` read the 2026-12-19 measurements of this code
  (`speed/conv3d_blocks/`, `speed/tile_io/`); the earlier tables stay, labelled with their date.
- CI installs `torch==2.11.0` and `torchvision==0.26.0` (CPU wheels), the versions of the test PC's reference
  environment and tt-metal `18b718f8`, instead of the newest wheels.

### Fixed

- Model card `related`: it links every other 1c99 package published on the Hugging Face Hub (`gr00t-h-p150`,
  `cosmos-h-dreams-p150`, `nnunet-resenc-p150`, `rad-dino-p150`, `midnight-p150` and `fast-foundationstereo-p150`) and
  no unpublished one.

## [0.2.3] - 2026-12-18

### Changed

- `tt-model.yaml` records why `card.base_model` stays unset: no Hub repo holds the TotalSegmentator v2 weights this
  package serves, and naming this package would be a self-loop.

### Fixed

- Model card, speed section: it named `packaging/evidence/p150/wavefive-r7-9700x/` and `docs/PERFORMANCE.md` as plain
  paths, which the Hugging Face package does not ship. Both are now GitHub URLs.
- Model card `related`: it also links `gr00t-h-p150` and `cosmos-h-dreams-p150`, so it names every other 1c99 package
  on the Hugging Face Hub.
- `tt-model.yaml` weights pointer: `revision` pins the Hub commit whose `code/tt_totalseg/variants/registry.json` is
  byte-identical to the shipped one (it was unset).
- Model card licensing: the sample's fp32 CPU outputs (`.reference.json`, `.reference.seg.nii.gz`) and the test golden
  crops are named as development-repository data, not files next to the sample; neither the image nor this repository
  ships them.

## [0.2.2] - 2026-12-18

### Fixed

- Container serve profiles: both `fast` and `accurate` (and the base serve env) set `TT_DISPATCH_CORE_TYPE=worker`, as
  every p150a run on the test PC did. Without it the served package failed to open the p150 (`No core coordinate found at
  location: (0, 12, ETH, LOGICAL)`).
- `tt-model.yaml` weights pointer: `1c99/totalsegmentator-weights` never existed. The pointer is now this package's own
  `code/tt_totalseg/variants/registry.json`, which pins the authors' GitHub release URL and sha256 of every weight zip
  and checkpoint; serve prefetches that file only. `card.base_model` is removed: no Hub repo holds the upstream model.
  The weights are still downloaded at run time from the TotalSegmentator GitHub releases and are not redistributed;
  `brain_aneurysm` (CC-BY-NC-4.0) stays opt-in with `TOTALSEG_ALLOW_NONCOMMERCIAL=1`.
- Model card `related`: links only packages published on the Hub (rad-dino, nnunet-resenc, midnight).
- NOTICE: the data section no longer describes the sample reference outputs, `eval/upstream/` or the family goldens,
  which this release does not ship, and says which files are in the GitHub repository only.
- Device tests that take the `device` fixture carry the `device` pytest marker, so `-m "not device"` deselects them.

### Changed

- `tt-model.yaml` pins `torch==2.11.0` (CPU wheel) in `runtime.packages` and checks it in `verify`, as the test PC's
  reference environment and tt-metal `18b718f8` do.

## [0.2.1] - 2026-12-17

### Removed

- Not listed in the 0.2.0 entry: 0.2.0 stopped shipping the development evidence of 0.1.0 under `packaging/evidence/`
  (device test logs, per-stage and end-to-end PCC records, gate checks, served smoke tests, earlier runs). The release
  ships the speed files its docs read and the accuracy check v2 evidence.

### Fixed

- Host tests: the weight-registry tests skip per checkpoint when only some variants are downloaded (a partial cache
  failed 106 of them), and the nnU-Net v1 conversion test skips without `nnunet`.
- NOTICE names the vendored tt-med-common (`code/tt_totalseg/_vendor/tt_med_common`).
- README and model card: they said `docs/PERFORMANCE.md` gives every speed row with its N, p90 and evidence file,
  which not every page does; they now say it gives every speed row and how it was measured.

## [0.2.0] - 2026-12-17

### Added

- `packaging/ci/suite.yaml`: the device suite, the device-test failures the card lists, and the card speed rows, for
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the test PC
  evidence, the baseline for the 15% regression check.
- Accuracy check v2 results from the test PC's p150a: every row with its numbers in
  [docs/ACCURACY.md](docs/ACCURACY.md), the evidence in `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/` and
  the reference manifest `eval/v2/reference_manifest.v2.json`.

### Changed

- The README's Validation section is now an Accuracy section, and `docs/VALIDATION.md` points to `docs/ACCURACY.md`.
- `code/scripts/container_smoke.sh` rewritten, with a host test.

## [0.1.0] - 2026-12-15

### Added

- First public release of TotalSegmentator on Tenstorrent p150a.
- The TTNN port for one Tenstorrent p150a (`tt` backend) and the fp32 CPU reference (`cpu_fp32` backend), in
  the `fast` and `accurate` precision profiles.
- The Python API ([PYTHON.md](PYTHON.md)) and the FastAPI server ([SERVING.md](SERVING.md)).
- Speed on the p150a, read from the committed evidence ([docs/PERFORMANCE.md](docs/PERFORMANCE.md)), and the
  validation status ([docs/VALIDATION.md](docs/VALIDATION.md)): accuracy validation in progress, results in v0.2.
- `LICENSE` (Apache-2.0), `NOTICE`, `CONTRIBUTING.md`, `SECURITY.md` and a CI workflow that runs ruff and the
  host tests.
