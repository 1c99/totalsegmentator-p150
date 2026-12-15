"""Trace the fp32 reference at the real tile size and write the op inventory markdown + eval/op_inventory.json.

  python tools/op_inventory.py [--tt-metal /path/to/tt-metal-src]

Every aten op the network dispatches is recorded with shapes/dtypes/counts (TorchDispatchMode, so this
is what actually runs, not what the module tree suggests). Each op is mapped to the TTNN op(s) that would
implement it, and every TTNN name is checked against the tt-metal source tree (python binding string
in a *_nanobind.cpp or a def in ttnn/ttnn/*.py). Names that are not found are flagged as gaps.
"""
import argparse
import json
import re
from collections import OrderedDict
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tt_totalseg import config
from tt_totalseg.reference.model import load_reference, stage_names

TT_METAL_DEFAULT = config.PORT_ROOT.parent.parent / "env" / "tt-metal-src"

# aten op -> (TTNN implementation, status, note). status: native | decomposition | gap | host | no-op
ATEN_TO_TTNN = {
    "aten.conv3d.default[k3]": (
        ["ttnn.experimental.conv3d", "ttnn.experimental.prepare_conv3d_weights"], "native",
        "NDHWC input; k=3 p=1, stride 1 or 2. Needs DRAM depth slicing at stage 0/1 (no 3D slice config exists)."),
    "aten.conv_transpose3d.input": (
        ["ttnn.matmul", "ttnn.reshape", "ttnn.permute"], "decomposition",
        "No conv_transpose3d in TTNN. k=2 s=2 has no overlapping taps: one matmul to 8*Cout + 3D pixel shuffle."),
    "aten.conv3d.default[k1]": (
        ["ttnn.linear"], "native", "Final 1x1x1 seg head = linear over channels in NDHWC."),
    "aten.instance_norm.default": (
        ["ttnn.group_norm", "ttnn.mean", "ttnn.multiply", "ttnn.add", "ttnn.rsqrt"], "decomposition",
        "No instance_norm op. Option A: group_norm(num_groups=C), group size 1 is untested in tt-metal. "
        "Option C (preferred): per-channel column reduction over DHW rows + affine."),
    "aten.native_batch_norm.default": (
        ["ttnn.group_norm", "ttnn.mean"], "decomposition", "instance_norm lowers to batch_norm on [1, N*C, ...] on CPU."),
    "aten._native_batch_norm_legit.no_stats": (
        ["ttnn.group_norm", "ttnn.mean"], "decomposition", "Same: InstanceNorm3d without running stats."),
    "aten._native_batch_norm_legit_no_training.default": (
        ["ttnn.group_norm", "ttnn.mean"], "decomposition", "Same."),
    "aten.leaky_relu_.default": (["ttnn.leaky_relu"], "native", "negative_slope=0.01; fuse into conv activation if supported."),
    "aten.leaky_relu.default": (["ttnn.leaky_relu"], "native", "negative_slope=0.01."),
    "aten.cat.default": (["ttnn.concat"], "native", "Skip concat on the channel (last) dim in NDHWC."),
    "aten.view.default": (["ttnn.reshape"], "no-op", "Layout bookkeeping."),
    "aten._unsafe_view.default": (["ttnn.reshape"], "no-op", "Layout bookkeeping."),
    "aten.reshape.default": (["ttnn.reshape"], "no-op", "Layout bookkeeping."),
    "aten.clone.default": (["ttnn.clone"], "no-op", "Hook artefact or memory-format copy."),
    "aten.empty.memory_format": ([], "no-op", "Allocation."),
    "aten.detach.default": ([], "no-op", "Autograd bookkeeping."),
    "aten.alias.default": ([], "no-op", "Autograd bookkeeping."),
}
HOST_OPS = [
    ("resample to 3 mm (scipy ndimage.zoom order 1)", "host", "totalsegmentator.resampling.change_spacing"),
    ("crop_to_nonzero, CTNormalization clip/mean/std", "host", "nnunetv2 DefaultPreprocessor.run_case_npy"),
    ("sliding window tiles (step 0.8) + Gaussian blend, fp16 accumulators", "host", "tt_totalseg.host.sliding_window"),
    ("argmax over 118 classes", "host or ttnn.argmax", "convert_logits_to_segmentation on the blended volume"),
    ("resample labels back (order 0)", "host", "totalsegmentator.resampling.change_spacing"),
]


class Recorder(TorchDispatchMode):
    def __init__(self, module_stack):
        super().__init__()
        self.ops = OrderedDict()
        self.module_stack = module_stack

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = str(func)
        if name in ("aten.conv3d.default", "aten.conv_transpose3d.input", "aten.convolution.default"):
            w = args[1]
            if name == "aten.conv3d.default":
                name = f"{name}[k{w.shape[-1]}]"
            stride = args[3] if len(args) > 3 else 1
            sig = f"x{list(args[0].shape)} w{list(w.shape)} stride{list(stride) if isinstance(stride, (list, tuple)) else stride}"
        else:
            shapes = [list(a.shape) for a in args if isinstance(a, torch.Tensor)]
            if not shapes and args and isinstance(args[0], (list, tuple)):
                shapes = [list(a.shape) for a in args[0] if isinstance(a, torch.Tensor)]
            sig = " ".join(f"{s}" for s in shapes)
        dtypes = sorted({str(a.dtype).replace("torch.", "") for a in args if isinstance(a, torch.Tensor)})
        key = (name, sig)
        rec = self.ops.setdefault(key, {"op": name, "signature": sig, "dtypes": dtypes, "count": 0,
                                        "modules": set()})
        rec["count"] += 1
        if self.module_stack:
            rec["modules"].add(self.module_stack[-1])
        return out


def find_ttnn_binding(tt_root: Path, qualified: str, cache: dict):
    if qualified in cache:
        return cache[qualified]
    short = qualified.split(".")[-1]
    prefix = "ttnn.experimental." if ".experimental." in qualified else "ttnn."
    pat_cpp = re.compile(r'[<(,\s]"' + re.escape(short) + r'"\s*[,>]')
    pat_py = re.compile(r"^\s*(def|" + re.escape(short) + r"\s*=)\s*" + re.escape(short) + r"\b|^" + re.escape(short) + r"\s*=")
    hit = None
    want_exp = prefix == "ttnn.experimental."
    files = sorted((tt_root / "ttnn" / "cpp").rglob("*nanobind*.[ch]pp"))
    for p in files:
        rel = str(p.relative_to(tt_root))
        if ("/experimental/" in rel) != want_exp or "/quasar/" in rel:
            continue
        for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if pat_cpp.search(line):
                hit = f"{rel}:{i}"
                break
        if hit:
            break
    if hit is None:
        for p in sorted((tt_root / "ttnn" / "ttnn").rglob("*.py")):
            for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
                if pat_py.search(line):
                    hit = f"{p.relative_to(tt_root)}:{i}"
                    break
            if hit:
                break
    cache[qualified] = hit
    return hit


def module_costs(net, x):
    """MACs and bf16 output bytes per conv-like module at this tile size."""
    rows = []

    def hook(mod, inp, out, name):
        if isinstance(mod, torch.nn.Conv3d):
            k = mod.kernel_size[0] * mod.kernel_size[1] * mod.kernel_size[2]
            macs = out.numel() * mod.in_channels * k
        elif isinstance(mod, torch.nn.ConvTranspose3d):
            macs = inp[0].numel() * mod.out_channels * 8
        else:
            return
        rows.append({"module": name, "type": type(mod).__name__, "in": list(inp[0].shape), "out": list(out.shape),
                     "gmacs": macs / 1e9, "out_bf16_MB": out.numel() * 2 / 1e6, "in_bf16_MB": inp[0].numel() * 2 / 1e6})

    hs = [m.register_forward_hook(lambda mod, i, o, n=n: hook(mod, i, o, n)) for n, m in net.named_modules()]
    with torch.inference_mode():
        net(x)
    for h in hs:
        h.remove()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tt-metal", type=Path, default=TT_METAL_DEFAULT)
    args = ap.parse_args()
    torch.set_num_threads(8)
    bundle = load_reference()
    net = bundle.network
    x = torch.randn(1, 1, *bundle.patch_size, generator=torch.Generator().manual_seed(0))

    stack = []
    blocks = {m: n for n, m in stage_names(net).items()}
    hooks = []
    for n, m in net.named_modules():
        if next(m.children(), None) is None:
            label = next((bn for bm, bn in blocks.items() if any(mm is m for mm in bm.modules())), "?")
            hooks.append(m.register_forward_pre_hook(lambda mod, a, label=label, n=n: stack.append(f"{label}:{type(mod).__name__}")))
            hooks.append(m.register_forward_hook(lambda mod, a, o: (stack.pop(), None)[1]))
    rec = Recorder(stack)
    with torch.inference_mode(), rec:
        net(x)
    for h in hooks:
        h.remove()

    cache = {}
    ops = []
    for r in rec.ops.values():
        mapping = ATEN_TO_TTNN.get(r["op"], ([], "gap", "UNMAPPED aten op"))
        verified = {t: find_ttnn_binding(args.tt_metal, t, cache) for t in mapping[0]}
        status = mapping[1]
        if any(v is None for v in verified.values()):
            status = "gap (ttnn name not found)"
        ops.append({**r, "modules": sorted(r["modules"]), "ttnn": verified, "status": status, "note": mapping[2]})

    costs = module_costs(net, x)
    total_gmacs = sum(c["gmacs"] for c in costs)
    out = {"command": "python tools/op_inventory.py", "tile": [1, 1, *bundle.patch_size],
           "tt_metal_src": str(args.tt_metal), "params": sum(p.numel() for p in net.parameters()),
           "total_gmacs_per_tile": total_gmacs, "ops": ops, "conv_costs": costs, "missing_ttnn_names":
           sorted(k for k, v in cache.items() if v is None)}
    (config.PORT_ROOT / "eval" / "op_inventory.json").write_text(json.dumps(out, indent=1) + "\n")

    distinct = OrderedDict()
    for o in ops:
        d = distinct.setdefault(o["op"], {"count": 0, "shapes": 0, "status": o["status"], "ttnn": o["ttnn"], "note": o["note"]})
        d["count"] += o["count"]
        d["shapes"] += 1
    lines = [
        "# OP_INVENTORY",
        "",
        "Generated by `tools/op_inventory.py` (do not edit by hand). Traced with `TorchDispatchMode` on the "
        f"fp32 reference at one sliding-window tile `{out['tile']}`. TTNN names were checked against `{args.tt_metal}` "
        "(tenstorrent/tt-metal main, SHA f4ed3647adef9361a391f6f090393b22461251fa).",
        "",
        f"Network: PlainConvUNet, {out['params']:,} parameters, {total_gmacs:.1f} GMAC per tile "
        f"({2 * total_gmacs:.1f} GFLOP).",
        "",
        "## Distinct aten ops",
        "",
        "| aten op | calls | distinct shapes | TTNN implementation (verified source location) | status | note |",
        "|---|---|---|---|---|---|",
    ]
    for op, d in distinct.items():
        tt = "<br>".join(f"`{k}` ({v or 'NOT FOUND'})" for k, v in d["ttnn"].items()) or "n/a"
        lines.append(f"| `{op}` | {d['count']} | {d['shapes']} | {tt} | {d['status']} | {d['note']} |")
    lines += ["", "## Every op, by shape", "", "| aten op | signature | dtypes | calls | block:module |", "|---|---|---|---|---|"]
    for o in ops:
        if o["status"] == "no-op":
            continue
        lines.append(f"| `{o['op']}` | `{o['signature']}` | {','.join(o['dtypes'])} | {o['count']} | {', '.join(o['modules'])} |")
    lines += ["", "## Conv cost and activation size per module (bf16 bytes)", "",
              "| module | type | in | out | GMAC | in MB | out MB |", "|---|---|---|---|---|---|---|"]
    for c in costs:
        lines.append(f"| `{c['module']}` | {c['type']} | `{c['in']}` | `{c['out']}` | {c['gmacs']:.2f} | "
                     f"{c['in_bf16_MB']:.1f} | {c['out_bf16_MB']:.1f} |")
    lines += ["", "## Host-side ops (not on device)", "", "| step | where | implementation |", "|---|---|---|"]
    lines += [f"| {a} | {b} | `{c}` |" for a, b, c in HOST_OPS]
    gaps = [op for op, d in distinct.items() if d["status"].startswith(("gap", "decomposition"))]
    lines += ["", "## Gaps", ""]
    lines += [f"- `{op}`: {distinct[op]['status']}. {distinct[op]['note']}" for op in gaps]
    lines += ["- 3D DRAM slicing: conv2d has `Conv2dSliceConfig`; no 3D equivalent. Stage-0/1 activations "
              "(enc0 out 102.8 MB bf16) exceed what a single conv3d call can hold in L1."]
    if out["missing_ttnn_names"]:
        lines += [f"- TTNN names not found in source: {', '.join(out['missing_ttnn_names'])}"]
    (config.PORT_ROOT / "OP_INVENTORY.md").write_text("\n".join(lines) + "\n")
    print(f"{len(distinct)} distinct aten ops, {len(ops)} op/shape rows, {total_gmacs:.1f} GMAC/tile, "
          f"missing ttnn names: {out['missing_ttnn_names']}")


if __name__ == "__main__":
    main()
