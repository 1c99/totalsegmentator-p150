"""Per-stage PCC of the TT engine on an architecture-family golden tile from the variants lane, vs fp32 CPU.

The family goldens, registry and weights come from the variants lane (code/tt_totalseg/variants/, tests/goldens_families/)
and are read, never copied: registry.json for the architecture block and checkpoint path,
goldens_families/manifest.json for the tile and each stage's sha256, $TT_TOTALSEG_DATA/goldens_families/<F>/
for the fp32 stage tensors. Gates are the frozen ones in test_pcc_device.gates.json (stem gated as enc).

Tiles:
  full     the family golden tile; reference = the variants lane's fp32 goldens (sha256-checked)
  reduced  a center crop (FAMILY_CASES[f]["reduced"]) of the golden input; reference = fp32 CPU forward of the
           same module, here. F9 has none: its golden tile is smaller than every other family's reduced tile.

  python -m tt_totalseg.tests.test_family_pcc_device --family F4 --tile reduced --profile fast [--neg-control]

Negative controls, one per family, must fail the gates:
  padding        (F4) the decoder concat [up, skip] front-packed as one segment instead of two, so the skip's real
                 channels meet zero weights;
  mirrored_taps  (the rest) one transposed conv's taps applied in mirrored order, at the stage that carries the
                 family's distinctive upsample (the anisotropic one where there is one).
"""
import argparse
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch

from tt_totalseg import config
from tt_totalseg.tests.test_arch import registry_block
from tt_totalseg.tests.test_pcc_device import GATES_PATH, _crop
from tt_totalseg._vendor.tt_med_common.unet.compare import metrics

VARIANTS = Path(os.environ.get("TT_VARIANTS_ROOT", config.PORT_ROOT))
REGISTRY = VARIANTS / "code" / "tt_totalseg" / "variants" / "registry.json"
MANIFEST = VARIANTS / "code" / "tt_totalseg" / "tests" / "goldens_families" / "manifest.json"
GOLDENS = config.DATA_ROOT / "goldens_families"
# Reduced tiles divide by each axis's stride product and keep a bottleneck of at least 2 voxels per axis.
FAMILY_CASES = {
    "F1": {"reduced": (64, 64, 128), "neg_control": "mirrored_taps", "neg_stage": 4},
    "F2": {"reduced": (64, 64, 96), "neg_control": "mirrored_taps", "neg_stage": 0},     # 1x2x2
    "F3": {"reduced": (48, 48, 64), "neg_control": "mirrored_taps", "neg_stage": 3},
    "F4": {"reduced": (64, 64, 128), "neg_control": "padding", "neg_stage": None},
    "F5": {"reduced": (40, 96, 96), "neg_control": "mirrored_taps", "neg_stage": 0},     # 1x2x2
    "F7": {"reduced": (96, 64, 64), "neg_control": "mirrored_taps", "neg_stage": 0},     # 2x1x1
    "F9": {"reduced": None, "neg_control": "mirrored_taps", "neg_stage": 2},
    "F11": {"reduced": (64, 64, 64), "neg_control": "mirrored_taps", "neg_stage": 4},    # stage 0 is 1x1x1
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _golden(entry: dict) -> torch.Tensor:
    p = GOLDENS / entry["file"]
    assert _sha256(p) == entry["sha256"], f"{p} does not match the variants manifest"
    return torch.from_numpy(np.load(p))


def load_family(family: str):
    fam = {"family": family, **json.loads(MANIFEST.read_text())["families"][family]}
    m = json.loads(REGISTRY.read_text())["models"][fam["model"]]
    block = registry_block(m)
    ckpt = m["weights"]["checkpoints"][str(fam["fold"])]
    path = config.WEIGHTS_DIR / ckpt["path"]
    assert _sha256(path) == ckpt["sha256"] == fam["checkpoint_sha256"], f"{path}: checkpoint sha256 mismatch"
    from tt_totalseg.variants.registry import load_registry
    reg = load_registry()
    sd = reg.build_network(reg.models[fam["model"]], fam["fold"]).state_dict()   # converts v1 checkpoints
    return fam, block, sd


def negative_control(family: str, state_dict: dict) -> dict:
    """The family's mirrored-taps control: transpconvs.<neg_stage> taps flipped on every axis."""
    sd = dict(state_dict)
    k = f"decoder.transpconvs.{FAMILY_CASES[family]['neg_stage']}.weight"
    sd[k] = sd[k].flip(2, 3, 4).contiguous()
    return sd


@contextmanager
def concat_packed_as_one_segment():
    from tt_totalseg._vendor.tt_med_common.unet import arch
    orig = arch._front_packed
    arch._front_packed = lambda real, padded, segments: orig(real, padded, 1)
    try:
        yield
    finally:
        arch._front_packed = orig


def reference_and_input(fam: dict, tile: str, torch_net):
    from tt_totalseg.reference.model import forward_with_stages
    files = {f["stage"]: f for f in fam["files"]}
    x = _golden(files["input"])
    if tile == "full":
        return x, {s: _golden(f) for s, f in files.items() if s not in ("input", "tile_argmax")}
    x = _crop(x, FAMILY_CASES[fam["family"]]["reduced"]).contiguous()
    torch.set_num_threads(8)
    ref = forward_with_stages(torch_net, x)
    ref.pop("input")
    return x, ref


def run_case(device, family: str, tile: str, profile: str, neg_control: bool = False) -> dict:
    from tt_totalseg._vendor.tt_med_common.unet.arch import load_torch
    from tt_totalseg.tt.network import TtUNet
    fam, block, sd = load_family(family)
    x, ref = reference_and_input(fam, tile, load_torch(block, sd))
    kind = FAMILY_CASES[family]["neg_control"] if neg_control else None
    t0 = time.perf_counter()
    if kind == "padding":
        with concat_packed_as_one_segment():
            net = TtUNet.from_block(block, sd, device, profile)
    else:
        net = TtUNet.from_block(block, negative_control(family, sd) if kind else sd, device, profile)
    build_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    got = net.stages(x)
    fwd_s = time.perf_counter() - t0
    gates = json.loads(GATES_PATH.read_text())
    rows = {}
    for stage, r in ref.items():
        m = metrics(got[stage], r)
        m["gate"] = gates["stage_pcc_min"]["logits" if stage == "logits" else "enc" if stage == "stem" else stage[:3]]
        m["pass"] = m["pcc"] >= m["gate"]
        m["sim_seconds"] = round(net.stage_seconds[stage], 2)
        rows[stage] = m
    agree = float((got["logits"].argmax(1) == ref["logits"].argmax(1)).float().mean())
    report = {
        "family": family, "model": fam["model"], "variant": fam["variant"], "image": fam["image"], "tile": tile,
        "tile_shape": list(x.shape[2:]), "profile": profile, "neg_control": neg_control,
        "neg_control_kind": {None: None, "padding": "decoder concat front-packed as one segment",
                             "mirrored_taps": f"decoder.transpconvs.{FAMILY_CASES[family]['neg_stage']} taps mirrored"}[kind],
        "stages": rows, "tile_argmax_agreement": agree, "tile_argmax_gate": gates["tile_argmax_agreement_min"],
        "all_pass": all(r["pass"] for r in rows.values()) and agree >= gates["tile_argmax_agreement_min"],
        "sim_seconds": {"build": round(build_s, 1), "forward_with_readback": round(fwd_s, 1)},
        "note": config.device_time_note(),
    }
    report_dir = config.device_report_dir("families")
    report_dir.mkdir(parents=True, exist_ok=True)
    name = f"stage_pcc_tt_{profile}_{tile}_{family}{'_negctl' if neg_control else ''}.json"
    (report_dir / name).write_text(json.dumps(report, indent=1) + "\n")
    return report


def _cases():
    tile = os.environ.get("TT_PCC_TILE", "reduced")
    profiles = os.environ.get("TT_PCC_PROFILES", "fast,accurate").split(",")
    families = os.environ.get("TT_PCC_FAMILIES", "F4").split(",")
    return [(f, tile, p) for f in families for p in profiles if tile == "full" or FAMILY_CASES[f]["reduced"]]


def check_padding_on_real_weights():
    from tt_totalseg.reference.model import forward_with_stages
    from tt_totalseg._vendor.tt_med_common.unet.arch import load_torch, pad_channels
    fam = json.loads(MANIFEST.read_text())["families"]["F4"]
    ckpt = json.loads(REGISTRY.read_text())["models"][fam["model"]]["weights"]["checkpoints"][str(fam["fold"])]
    if not (config.WEIGHTS_DIR / ckpt["path"]).is_file():
        pytest.skip("F4 weights not fetched")
    fam, block, sd = load_family("F4")
    net = load_torch(block, sd)
    x, ref = reference_and_input(fam, "reduced", net)
    got = forward_with_stages(pad_channels(net), x)
    for name, r in ref.items():
        c = r.shape[1]
        assert torch.count_nonzero(got[name][:, c:]) == 0, name
        torch.testing.assert_close(got[name][:, :c], r, rtol=1e-5, atol=1e-6 * float(r.abs().max()),
                                   msg=lambda m: f"{name}: {m}")


@pytest.mark.skipif(not MANIFEST.exists(), reason="variants worktree not checked out")
def test_padding_is_exact_on_real_weights():
    """CPU only: every padded channel is exactly 0 at every stage, and the real channels match the fp32
    module up to fp32 summation-order rounding (bitwise on macOS torch, not on the VM's torch build)."""
    check_padding_on_real_weights()


@pytest.mark.skipif(not MANIFEST.exists(), reason="variants worktree not checked out")
def test_padding_check_sees_a_layout_bug():
    """CPU only: the tolerance above is tight enough to catch the negative-control padding layout."""
    with concat_packed_as_one_segment(), pytest.raises(AssertionError, match="Tensor-likes are not close"):
        check_padding_on_real_weights()


@pytest.mark.skipif(not MANIFEST.exists(), reason="variants worktree not checked out")
@pytest.mark.parametrize("family,tile,profile", _cases())
@pytest.mark.device
def test_family_stage_pcc(device, family, tile, profile):
    r = run_case(device, family, tile, profile)
    assert r["all_pass"], ({k: round(v["pcc"], 6) for k, v in r["stages"].items() if not v["pass"]}, r["tile_argmax_agreement"])


@pytest.mark.skipif(not MANIFEST.exists(), reason="variants worktree not checked out")
@pytest.mark.parametrize("family,tile,profile", _cases()[:1])
@pytest.mark.device
def test_family_negative_control_fails(device, family, tile, profile):
    r = run_case(device, family, tile, profile, neg_control=True)
    assert not r["all_pass"], "a misplaced concat padding layout passed the gates"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=sorted(FAMILY_CASES), default="F4")
    ap.add_argument("--tile", choices=["reduced", "full"], required=True)
    ap.add_argument("--profile", choices=["fast", "accurate"], required=True)
    ap.add_argument("--neg-control", action="store_true")
    a = ap.parse_args()
    from tt_totalseg.tt import open_device
    r = run_case(open_device(), a.family, a.tile, a.profile, a.neg_control)
    for k, v in r["stages"].items():
        print(f"{k:8s} pcc {v['pcc']:.6f} max_abs {v['max_abs_err']:.4f} nrmse {v['nrmse']:.5f} gate {v['gate']} "
              f"{'PASS' if v['pass'] else 'FAIL'} sim {v['sim_seconds']}s", flush=True)
    print(f"argmax agreement {r['tile_argmax_agreement']:.5f}  all_pass {r['all_pass']}  sim {r['sim_seconds']}")


if __name__ == "__main__":
    main()
