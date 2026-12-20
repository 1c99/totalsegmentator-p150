# Model card exceptions

## `base_model` is left unset

The Hugging Face model card of `1c99/totalsegmentator-p150` has no `base_model` field. The package checker requires
one, so it reports exactly one failure for this package (`card: every required field set [missing ['base_model']]`).
The owner accepted that exception on 2026-12-18.

Why there is no honest value:

- `base_model` must name the Hugging Face repo that holds the original weights.
- TotalSegmentator publishes its weights as zips on its GitHub releases (v1 also on Zenodo), not on the Hugging Face
  Hub, and the authors keep no Hub repo of them. This package downloads each zip from the authors' release URL that
  `code/tt_totalseg/variants/registry.json` pins, and checks every zip and checkpoint against the sha256 there.
  Nothing is re-hosted.
- A Hub search on 2026-12-18 found only third-party uploads and other model versions.
  `MIC-DKFZ/nnUNet_totalsegmentator-ct` is the TotalSegmentator v3 `total` model, not the v2 weights this package
  serves.
- Naming this package itself would be a self-loop.

How the exception is bounded:

- It covers this one field of this one package. Every other checker rule must pass.
- The release build accepts only that failure line, through `CHECKER_ALSO_ALLOWED` in the release tooling's
  `make_public.sh`. Any other failure stops the build.
- The weights pointer (`weights:` in `tt-model.yaml`) is this package's own copy of `registry.json`, pinned to a Hub
  commit. The same reason is recorded in the comment above it.
