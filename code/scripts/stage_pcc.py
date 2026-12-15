"""Per-stage PCC of a backend against the fp32 goldens (make_goldens.py) on the fixed tiles.

  python code/scripts/stage_pcc.py --backend cpu_bf16

Writes eval/stage_pcc_<backend>.json. A TT backend plugs in through STAGE_BACKENDS: a function taking
the ReferenceBundle and returning stage_fn(tile) -> {stage name: NCDHW float32 tensor}. The targets are
proposed per-stage gates; device gates get frozen at the first green run.
"""
import argparse
import json
from typing import Callable, Dict

import numpy as np
import torch

from tt_totalseg import config
from tt_totalseg.reference.model import ReferenceBundle, bf16_emulated_network, forward_with_stages, load_reference

PROPOSED_PCC_TARGET = {"enc": 0.999, "dec": 0.999, "logits": 0.99}
TILE_ARGMAX_AGREEMENT_TARGET = 0.98


def _tt_stages(bundle: ReferenceBundle):
    from tt_totalseg.tt import make_tt_stage_fn  # phase 2
    return make_tt_stage_fn(bundle)


def _swapped_skip_concat(bundle: ReferenceBundle):
    """Negative control: a plausible port bug (concat order [skip, up] instead of [up, skip]) in the last
    decoder stage. It must fail the gates, or the gates cannot tell a broken port from a good one."""
    import copy
    net = copy.deepcopy(bundle.network)
    stage = net.decoder.stages[-1]
    stage.register_forward_pre_hook(lambda m, a: (torch.cat(a[0].chunk(2, dim=1)[::-1], dim=1),))
    return lambda x: forward_with_stages(net, x)


STAGE_BACKENDS: Dict[str, Callable[[ReferenceBundle], Callable]] = {
    "neg_control_swapped_skip": _swapped_skip_concat,
    "cpu_fp32": lambda b: (lambda x: forward_with_stages(b.network, x)),
    "cpu_bf16": lambda b: (lambda x, net=bf16_emulated_network(b.network): forward_with_stages(net, x)),
    "tt": _tt_stages,
}


def pcc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    return float((a @ b) / np.sqrt((a @ a) * (b @ b)))


def target(stage: str) -> float:
    return PROPOSED_PCC_TARGET["logits" if stage == "logits" else stage[:3]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=sorted(STAGE_BACKENDS), required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    manifest = json.loads((config.GOLDENS_DIR / "manifest.json").read_text())
    bundle = load_reference()
    stage_fn = STAGE_BACKENDS[args.backend](bundle)
    report = {"backend": args.backend, "command": f"python code/scripts/stage_pcc.py --backend {args.backend}",
              "targets": PROPOSED_PCC_TARGET, "tile_argmax_agreement_target": TILE_ARGMAX_AGREEMENT_TARGET,
              "samples": {}}
    for sid in manifest["samples"]:
        x = torch.from_numpy(np.load(config.GOLDENS_DIR / f"{sid}.input.npy"))
        got = stage_fn(x)
        rows = {}
        for stage in got:
            if stage == "input":
                continue
            ref = np.load(config.GOLDENS_DIR / f"{sid}.{stage}.npy")
            g = got[stage].numpy()
            rows[stage] = {"pcc": pcc(g, ref), "max_abs_err": float(np.abs(g - ref).max()),
                           "target": target(stage)}
            rows[stage]["pass"] = rows[stage]["pcc"] >= rows[stage]["target"]
        argmax_ref = np.load(config.GOLDENS_DIR / f"{sid}.tile_argmax.npy")
        agree = float((got["logits"].argmax(1).numpy().astype(np.uint8) == argmax_ref).mean())
        report["samples"][sid] = {"stages": rows, "tile_argmax_agreement": agree,
                                  "all_pass": all(r["pass"] for r in rows.values()) and agree >= TILE_ARGMAX_AGREEMENT_TARGET}
        worst = min(rows, key=lambda k: rows[k]["pcc"])
        print(f"{sid}: min PCC {rows[worst]['pcc']:.6f} at {worst}, logits PCC {rows['logits']['pcc']:.6f}, "
              f"tile argmax agreement {agree:.5f}", flush=True)
    path = config.PORT_ROOT / "eval" / f"stage_pcc_{args.backend}.json"
    path.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
