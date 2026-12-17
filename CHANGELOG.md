# Changelog

All notable changes to totalsegmentator-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the WAVEFIVE
  evidence, the baseline for the 15% regression check.
- Accuracy check v2 results from the WAVEFIVE p150a: every row with its numbers in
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
