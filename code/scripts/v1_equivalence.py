"""Prove each v1 Generic_UNet equals its converted PlainConvUNet on one random tile at the real patch size.

  python code/scripts/v1_equivalence.py   ->  eval/v1_equivalence.json

Negative control: the same comparison after adding 1e-3 to one converted decoder weight must show a
nonzero error, so a zero error is not an artifact of comparing a network with itself.
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_totalseg.config import PORT_ROOT  # noqa: E402
from tt_totalseg.variants.registry import load_registry  # noqa: E402
from tt_totalseg.variants.v1_convert import build_generic_unet, convert, load_v1  # noqa: E402


@torch.inference_mode()
def compare(v1, v2, x):
    a, b = v1(x), v2(x)
    a = a[0] if isinstance(a, (list, tuple)) else a
    return {"max_abs_err": float((a - b).abs().max()), "max_abs_logit": float(a.abs().max()),
            "argmax_agreement": float((a.argmax(1) == b.argmax(1)).float().mean())}


def main() -> None:
    torch.set_num_threads(8)
    reg = load_registry()
    out = {}
    for part in [m for m in reg.models.values() if m.is_v1]:
        m = load_v1(reg.checkpoint_path(part, 0).parents[1])
        v1, (v2, _) = build_generic_unet(m), convert(m)
        x = torch.randn(1, 1, *m.patch_size, generator=torch.Generator().manual_seed(part.task_id))
        t0 = time.perf_counter()
        r = {"tile": m.patch_size, "seed": part.task_id, **compare(v1, v2, x)}
        with torch.no_grad():
            v2.decoder.stages[0].convs[0].conv.weight.add_(1e-3)
        r["negative_control_perturbed"] = compare(v1, v2, x)
        r["seconds"] = round(time.perf_counter() - t0, 1)
        assert r["max_abs_err"] == 0.0 and r["negative_control_perturbed"]["max_abs_err"] > 0.0, r
        out[part.key] = r
        print(part.key, r, flush=True)
    path = PORT_ROOT / "eval" / "v1_equivalence.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
