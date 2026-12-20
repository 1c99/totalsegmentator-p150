"""Cluster registry models into architecture families and size each one at its real patch size.

  python code/scripts/arch_families.py   ->  code/tt_totalseg/variants/ARCH_FAMILIES.md, eval/arch_families.json

A family is everything that fixes the op graph except output classes and patch size: network class,
features per stage, kernel sizes, strides, blocks per stage, decoder convs, input channels. Sizes come
from a forward pass on the meta device with hooks on every leaf module (no weights, no memory).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_totalseg.config import PORT_ROOT  # noqa: E402
from tt_totalseg.variants.registry import load_registry  # noqa: E402

# p150 numbers: 120 Tensix x 1.5 MB L1 = 180 MB SRAM, 32 GB GDDR6.
P150_SRAM_MB = 180.0
P150_L1_PER_CORE_MB = 1.5
P150_DRAM_GB = 32.0
BF16 = 2
MD = PORT_ROOT / "code" / "tt_totalseg" / "variants" / "ARCH_FAMILIES.md"
JS = PORT_ROOT / "eval" / "arch_families.json"


def _op_key(m: torch.nn.Module, inp, out) -> str:
    name = type(m).__name__
    if isinstance(m, (torch.nn.Conv3d, torch.nn.ConvTranspose3d, torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
        return f"{name} k{list(m.kernel_size)} s{list(m.stride)}"
    if isinstance(m, (torch.nn.AvgPool3d, torch.nn.AvgPool2d)):
        return f"{name} k{m.kernel_size} s{m.stride}"
    return name


def profile(part, net) -> dict:
    """Op counts, MACs, largest single tensor and per-tile logits, all at the real patch size."""
    ops, macs, biggest = Counter(), 0, (0, "")
    handles = []

    def hook(m, inp, out):
        nonlocal macs, biggest
        ops[_op_key(m, inp, out)] += 1
        for t, role in [(inp[0], "in"), (out, "out")]:
            n = t.numel()
            if n > biggest[0]:
                biggest = (n, f"{type(m).__name__} {role} {list(t.shape[1:])}")
        if isinstance(m, (torch.nn.Conv3d, torch.nn.Conv2d)):
            macs += out.numel() * (m.in_channels // m.groups) * int(torch.tensor(m.kernel_size).prod())
        if isinstance(m, (torch.nn.ConvTranspose3d, torch.nn.ConvTranspose2d)):
            macs += inp[0].numel() * m.out_channels * int(torch.tensor(m.kernel_size).prod())

    for m in net.modules():
        if next(m.children(), None) is None:
            handles.append(m.register_forward_hook(hook))
    x = torch.empty(1, part.num_input_channels, *part.patch_size, device="meta")
    with torch.no_grad():
        y = net(x)
    for h in handles:
        h.remove()
    return {"ops": dict(sorted(ops.items())), "gmacs": round(macs / 1e9, 1),
            "largest_tensor_mb_bf16": round(biggest[0] * BF16 / 1e6, 1), "largest_tensor_at": biggest[1],
            "logits_mb_bf16": round(y.numel() * BF16 / 1e6, 1),
            "params_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 2)}


def flag(p: dict) -> str:
    big = p["largest_tensor_mb_bf16"]
    if big > P150_DRAM_GB * 1024:
        return "exceeds DRAM"
    if big > P150_SRAM_MB:
        return "DRAM-resident (largest tensor > 180 MB total SRAM)"
    if big > P150_SRAM_MB / 2:
        return "SRAM-tight (largest tensor > half of SRAM)"
    return "fits SRAM"


def main() -> None:
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    reg = load_registry()
    used_by = defaultdict(list)
    for v in reg.variants.values():
        for p in v.parts:
            used_by[p.key].append(v.name)
    fams = defaultdict(list)
    for key, part in reg.models.items():
        fams[part.family_signature].append(key)
    out = []
    for i, (sig, keys) in enumerate(sorted(fams.items(), key=lambda kv: (-len(kv[1]), kv[0]))):
        rows = []
        for key in keys:
            part = reg.models[key]
            with torch.device("meta"):
                net = get_network_from_plans(part.network_class_name, part.arch_kwargs, list(part.arch_kwargs_req_import),
                                             part.num_input_channels, part.num_classes, allow_init=False, deep_supervision=False)
            prof = profile(part, net.eval())
            rows.append({"model": key, "task_id": part.task_id, "patch_size": list(part.patch_size),
                         "spacing_zyx": [round(s, 3) for s in part.spacing_zyx], "num_classes": part.num_classes,
                         "folds": part.folds, "variants": used_by[key], **prof, "p150": flag(prof)})
        cls, feats, ks, strides, blocks, dec, cin = json.loads(sig)
        out.append({"family": f"F{i + 1}", "network": cls, "features_per_stage": feats, "kernel_sizes": ks, "strides": strides,
                    "blocks_per_stage": blocks, "n_conv_per_stage_decoder": dec, "input_channels": cin,
                    "max_channels": max(feats), "anisotropic_kernels": any(len(set(k)) > 1 for k in ks),
                    "anisotropic_strides": any(len(set(s)) > 1 for s in strides),
                    "ops_union": sorted({o for r in rows for o in r["ops"]}), "models": rows})
    JS.write_text(json.dumps(out, indent=1) + "\n")
    MD.write_text(render(out, reg))
    print(f"{len(out)} families over {len(reg.models)} models -> {MD}")


def render(fams, reg) -> str:
    L = ["# Architecture families", "",
         "Generated by `code/scripts/arch_families.py` from `registry.json`. Do not edit by hand.", "",
         "A family fixes the op graph up to the number of output classes and the patch size: network class, features per",
         "stage, kernel sizes, strides, blocks per stage, decoder convs and input channels. Sizes are measured by a forward",
         "pass on the meta device at each model's real patch size (MB = 1e6 bytes, bf16). The largest tensor includes the logits. MACs count convs and transposed convs only.",
         f"p150 flags use {P150_SRAM_MB:.0f} MB total SRAM (120 Tensix x {P150_L1_PER_CORE_MB} MB L1) and {P150_DRAM_GB:.0f} GB DRAM.",
         "A DRAM-resident flag means the largest single activation cannot sit",
         "in SRAM, so that stage needs DRAM-interleaved conv3d / norm (or depth slicing). It does not mean it will not run.", "",
         "## Summary", "",
         "| Family | Network | Stages | Features | Strides per stage | Kernels per stage | Blocks | Models | Engine features |",
         "|---|---|---|---|---|---|---|---|---|"]
    for f in fams:
        feats = []
        if f["network"] == "ResidualEncoderUNet":
            feats.append("residual blocks (add), 1x1x1 shortcut conv, AvgPool3d shortcut")
        if f["anisotropic_kernels"]:
            feats.append("anisotropic kernels")
        if f["anisotropic_strides"]:
            feats.append("anisotropic strides / transposed convs")
        if len(f["strides"]) != 5:
            feats.append(f"{len(f['strides'])} stages")
        if any(all(x == 1 for x in st) for st in f["strides"][1:]):
            feats.append("stride-1 stage: ConvTranspose3d k1 s1 (a 1x1x1 conv)")
        unaligned = [c for c in f["features_per_stage"] if c % 32]
        if unaligned:
            feats.append(f"hidden widths {unaligned} not multiples of 32: the engine's conv3d needs 32-aligned channels, "
                         "so the engine zero-pads them (`tt_med_common.unet.arch` `pad_channels`)")
        if f["max_channels"] > 320:
            feats.append(f"max {f['max_channels']} ch")
        uniq = lambda xs: " ".join(str(x[0]) if len(set(x)) == 1 else "x".join(map(str, x)) for x in xs)  # noqa: E731
        L.append(f"| {f['family']} | {f['network']} | {len(f['strides'])} | {f['features_per_stage']} | {uniq(f['strides'])} | "
                 f"{uniq(f['kernel_sizes'])} | {f['blocks_per_stage']} | {len(f['models'])} | {'; '.join(feats) or 'same graph as phase-1 total/fast'} |")
    L += ["", "Phase-1 `total/fast` (task 297) is in the family whose features are [32, 64, 128, 256, 320] with 5 stages.", ""]
    for f in fams:
        L += [f"## {f['family']}: {f['network']} {f['features_per_stage']}", "",
              f"Strides {f['strides']}. Kernels {f['kernel_sizes']}. Blocks per stage {f['blocks_per_stage']}, decoder convs "
              f"{f['n_conv_per_stage_decoder']}, input channels {f['input_channels']}.", "",
              f"Ops: {', '.join(f['ops_union'])}.", "",
              "| Model | Patch (z,y,x) | Spacing mm | Classes | Folds | GMACs/tile | Params M | Largest tensor MB bf16 | At | Logits MB bf16 | p150 | Variants |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in f["models"]:
            L.append(f"| `{r['model']}` | {r['patch_size']} | {r['spacing_zyx']} | {r['num_classes']} | {r['folds']} | {r['gmacs']} | "
                     f"{r['params_m']} | {r['largest_tensor_mb_bf16']} | {r['largest_tensor_at']} | {r['logits_mb_bf16']} | {r['p150']} | "
                     f"{', '.join(r['variants'])} |")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
