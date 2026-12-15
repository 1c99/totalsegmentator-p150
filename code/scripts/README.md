# code/scripts

| script | purpose | device |
|---|---|---|
| `bench.py` | stage breakdown of warm `model(...)` calls (load, resample in, per-model network + blending, resample out, end to end; p50 / p99); `--host-only` replaces the network with zeros | yes (`--host-only`, `--backend cpu_fp32`: no) |
| `profile_ops.py` | op counts of one task-297 tile from a ttnn graph capture (`--mode sim`), or device time per op under the device profiler (`--mode hw`, a p150) | yes |
| `profile_summary.py` | op tables from a `profile_ops.py` JSON or a device-profiler ops CSV | no |
| `make_demo.py` | renders `media/` from the shipped sample (Python API, or a label map from an API run) and writes `media/ATTRIBUTION.md` | with `--backend tt` |
| `container_smoke.sh` | serves one serve profile of the built package, runs `server/smoke_test.py` against it (tt backend, the profile, agreement with the stored fp32 CPU reference), keeps the evidence, always stops it | yes (amd64, Docker, p150) |
| `fetch_samples.sh` | downloads the full-resolution original of the sample CT (Zenodo, CC BY 4.0) with a sha256 check | no |
| `make_goldens.py`, `make_family_goldens.py`, `stage_pcc.py` | fp32 CPU golden tensors and per-stage PCC for the device tests | no |
| `eval.py`, `eval_variants.py`, `summarize_variants.py` | Dice vs ground truth on the fixed gate and held-out splits, per backend and variant | `eval.py --backend tt`: yes |
| `check_vs_upstream.py`, `check_variant_vs_upstream.py`, `run_parity.sh` | voxel parity of the host pipeline with the upstream TotalSegmentator CLI | no |
| `fetch_weights.py`, `fetch_variant_weights.py`, `build_registry.py`, `arch_families.py`, `export_arch_blocks.py`, `extract_v1_labels.py`, `v1_equivalence.py` | upstream weights with sha256, the variant registry, architecture families, v1 conversion check | no |
| `fetch_eval_data.py`, `fetch_mr_eval_data.py`, `fetch_specialist_samples.py`, `make_samples.py` | evaluation CTs and MRs, the shipped sample | no |
| `run_specialists.py`, `summarize_specialists.py`, `run_evals.sh` | upstream CLI references for the specialist tasks | no |

Everything here ships in `code/` on the Hub and inside the image (`source.extra_code` lists `scripts`).
