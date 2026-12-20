"""Per-stage PCC of the TT task-297 network vs fp32 CPU, both profiles, with a negative control.

Tiles:
  full     the phase-1 golden tile (112x112x128) of each gate sample; reference = the committed goldens
  reduced  a center crop of the golden input (REDUCED shape); reference = fp32 CPU forward of the same
           upstream module on that crop, computed here
Gates live in test_pcc_device.gates.json: frozen at the first green run, never loosened.

On ttsim one full tile takes about an hour, so selection is by environment:
  TT_PCC_TILE=reduced|full  TT_PCC_SAMPLES=s0802[,s0235,...]  TT_PCC_PROFILES=fast,accurate
Run as a script to write one report without pytest:
  python -m tt_totalseg.tests.test_pcc_device --tile reduced --sample s0802 --profile accurate [--neg-control]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tt_totalseg import config
from tt_totalseg._vendor.tt_med_common.unet.compare import metrics

GATES_PATH = Path(__file__).with_suffix(".gates.json")
REDUCED = (48, 48, 64)


def _crop(x: torch.Tensor, shape) -> torch.Tensor:
    starts = [(s - c) // 2 for s, c in zip(x.shape[2:], shape)]
    return x[:, :, starts[0]:starts[0] + shape[0], starts[1]:starts[1] + shape[1], starts[2]:starts[2] + shape[2]]


def negative_control(state_dict: dict) -> dict:
    """A plausible port bug: dec3's transposed-conv taps applied in mirrored order (pixel-shuffle axis
    order reversed). It must fail the gates."""
    sd = dict(state_dict)
    k = "decoder.transpconvs.3.weight"
    sd[k] = sd[k].flip(2, 3, 4).contiguous()
    return sd


def reference_and_input(sample: str, tile: str, torch_net):
    from tt_totalseg.reference.model import forward_with_stages
    x = torch.from_numpy(np.load(config.GOLDENS_DIR / f"{sample}.input.npy"))
    if tile == "full":
        names = ["enc0", "enc1", "enc2", "enc3", "enc4"] + [f"dec{i}{s}" for i in range(4) for s in (".up", "")] + ["logits"]
        ref = {n: torch.from_numpy(np.load(config.GOLDENS_DIR / f"{sample}.{n}.npy")) for n in names}
        return x, ref
    x = _crop(x, REDUCED).contiguous()
    torch.set_num_threads(8)
    ref = forward_with_stages(torch_net, x)
    ref.pop("input")
    return x, ref


def gate_for(stage: str, gates: dict) -> float:
    return gates["stage_pcc_min"]["logits" if stage == "logits" else stage[:3]]


def run_case(device, sample: str, tile: str, profile: str, neg_control: bool = False, fused_norm: bool = False) -> dict:
    from dataclasses import replace
    from tt_totalseg.tt.profiles import PROFILES
    from tt_totalseg.tt import load_297_block_and_weights
    from tt_totalseg._vendor.tt_med_common.unet.arch import load_torch
    from tt_totalseg.tt.network import TtUNet
    block, sd = load_297_block_and_weights()
    x, ref = reference_and_input(sample, tile, load_torch(block, sd))
    t0 = time.perf_counter()
    prof = replace(PROFILES[profile], fused_norm=fused_norm)
    net = TtUNet.from_block(block, negative_control(sd) if neg_control else sd, device, prof)
    build_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    got = net.stages(x)
    fwd_s = time.perf_counter() - t0
    gates = json.loads(GATES_PATH.read_text())
    rows = {}
    for stage, r in ref.items():
        m = metrics(got[stage], r)
        m["gate"] = gate_for(stage, gates)
        m["pass"] = m["pcc"] >= m["gate"]
        m["sim_seconds"] = round(net.stage_seconds[stage], 2)
        rows[stage] = m
    agree = float((got["logits"].argmax(1) == ref["logits"].argmax(1)).float().mean())
    report = {
        "sample": sample, "tile": tile, "tile_shape": list(x.shape[2:]), "profile": profile, "neg_control": neg_control,
        "fused_norm": fused_norm,
        "stages": rows, "tile_argmax_agreement": agree,
        "tile_argmax_gate": gates["tile_argmax_agreement_min"],
        "all_pass": all(r["pass"] for r in rows.values()) and agree >= gates["tile_argmax_agreement_min"],
        "sim_seconds": {"build": round(build_s, 1), "forward_with_readback": round(fwd_s, 1)},
        "note": config.device_time_note(),
    }
    report_dir = config.device_report_dir()
    report_dir.mkdir(parents=True, exist_ok=True)
    name = f"stage_pcc_tt_{profile}_{tile}_{sample}{'_fusednorm' if fused_norm else ''}{'_negctl' if neg_control else ''}.json"
    (report_dir / name).write_text(json.dumps(report, indent=1) + "\n")
    return report


def _cases():
    tile = os.environ.get("TT_PCC_TILE", "reduced")
    samples = os.environ.get("TT_PCC_SAMPLES", "s0802").split(",")
    profiles = os.environ.get("TT_PCC_PROFILES", "fast,accurate").split(",")
    return [(s, tile, p) for s in samples for p in profiles]


@pytest.mark.parametrize("sample,tile,profile", _cases())
@pytest.mark.device
def test_stage_pcc(device, sample, tile, profile):
    pytest.importorskip("ttnn")
    r = run_case(device, sample, tile, profile)
    failed = {k: round(v["pcc"], 6) for k, v in r["stages"].items() if not v["pass"]}
    assert r["all_pass"], (failed, r["tile_argmax_agreement"])


@pytest.mark.parametrize("sample,tile,profile", _cases()[:1])
@pytest.mark.device
def test_negative_control_fails(device, sample, tile, profile):
    pytest.importorskip("ttnn")
    r = run_case(device, sample, tile, profile, neg_control=True)
    assert not r["all_pass"], "mirrored dec3 upsample taps passed the gates: the gates cannot see a layout bug"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", choices=["reduced", "full"], required=True)
    ap.add_argument("--sample", default="s0802")
    ap.add_argument("--profile", choices=["fast", "accurate"], required=True)
    ap.add_argument("--neg-control", action="store_true")
    ap.add_argument("--fused-norm", action="store_true", help="InstanceNormAct as the fused generic_op")
    a = ap.parse_args()
    from tt_totalseg.tt import open_device
    r = run_case(open_device(), a.sample, a.tile, a.profile, a.neg_control, a.fused_norm)
    for k, v in r["stages"].items():
        print(f"{k:8s} pcc {v['pcc']:.6f} max_abs {v['max_abs_err']:.4f} nrmse {v['nrmse']:.5f} gate {v['gate']} "
              f"{'PASS' if v['pass'] else 'FAIL'} sim {v['sim_seconds']}s", flush=True)
    print(f"argmax agreement {r['tile_argmax_agreement']:.5f}  all_pass {r['all_pass']}  sim {r['sim_seconds']}")


if __name__ == "__main__":
    main()
