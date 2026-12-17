"""TotalSegmentator adapter of cleanroom_v2.py: the end-to-end cases of test_e2e_device.py and of the variant gates
(test_e2e_variants.gates.json), with their metrics.

Every item goes through the production `TotalSegmentator.__call__` (resampling, nnU-Net preprocessing, sliding window
with the fp16 accumulator, argmax, resampling back). ref_fp32 is the cpu_fp32 backend. ref_bf16 is the same pipeline
with every fold network after `.to(torch.bfloat16)`, fed bfloat16 patches, its logits cast back to float32. The device
is the tt backend of each profile. The compared output is the label map.

Splits: `sample` is the shipped 3 mm sample; `gate` and `heldout` are the default variant (total/fast) on the subjects
test_e2e_device.py runs (TT_E2E_GATE s0802 for accurate and s0235 for fast, TT_E2E_HELDOUT s0829); every other split
is one (variant, subject) of test_e2e_variants.gates.json. A split's metric is its worst subject, as the v1 test
asserted each subject."""

from __future__ import annotations

import hashlib
import importlib.util
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from tt_totalseg import config
from tt_totalseg._vendor.tt_med_common import gates_v2, refmanifest  # noqa: F401  (used by cleanroom_v2.py)

PORT = "totalsegmentator-p150"
PROFILES = ("fast", "accurate")
ROOT = Path(__file__).resolve().parents[2]
SAMPLE_CT = ROOT / "code" / "tt_totalseg" / "samples" / "totalseg_s0802_ct_3mm.nii.gz"
DEFAULT_VARIANT = "total/fast"

# split -> (variant, subjects); a subject is a CT or MR id of the eval data, or "sample".
CASES = {
    "sample": (DEFAULT_VARIANT, ("sample",)),
    "gate": (DEFAULT_VARIANT, ("s0802", "s0235")),
    "heldout": (DEFAULT_VARIANT, ("s0829",)),
    "body_mr-fast@s1204": ("body_mr/fast", ("s1204",)),
    "total-fastest@s0802": ("total/fastest", ("s0802",)),
    "total_mr-fastest@s1204": ("total_mr/fastest", ("s1204",)),
    "total_v3-fastest@s0802": ("total_v3/fastest", ("s0802",)),
    "total_mr-fast@s0293": ("total_mr/fast", ("s0293",)),
    "total_v1-fast@s0802": ("total_v1/fast", ("s0802",)),
    "total_v3-fast@s0802": ("total_v3/fast", ("s0802",)),
    "total_v3-fast-small@s0802": ("total_v3/fast:small", ("s0802",)),
}
SPLITS = tuple(CASES)
AGREE, DELTA = "voxel_label_agreement", "mean_dice_abs_delta"
# (role, split) -> reason: references recorded as not computable (GATES_V2_PREREG.md section 5). total_v3/fast:small
# is a residual-encoder network whose strided blocks take their skip through AvgPool3d, which has no BFloat16 CPU
# kernel in the canonical torch, so `model.to(torch.bfloat16)` cannot run (measured: the bf16 run raised it).
BF16_REASON = ("the upstream network cannot run after .to(torch.bfloat16) on the CPU: its residual blocks' AvgPool3d "
               "skip raises NotImplementedError ('avg_pool3d_out_frame' not implemented for 'BFloat16') in torch "
               "2.11.0+cpu; an emulated bf16 path would change the pre-registered ref_bf16 definition")
NOT_COMPUTABLE = {("bf16", "total_v3-fast-small@s0802"): BF16_REASON}
# The sample has no ground truth, and body_mr's classes have no ground-truth file in the MR test data (its v1 gate
# recorded mean_dice_abs_delta null), so those splits gate the label agreement only.
METRICS = {s: (AGREE,) if s in ("sample", "body_mr-fast@s1204") else (AGREE, DELTA) for s in SPLITS}


@dataclass(frozen=True)
class Item:
    id: str
    image: Path
    subject_dir: Path | None


@dataclass(frozen=True)
class Split:
    name: str
    variant: str
    items: tuple[Item, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(i.id for i in self.items)

    def describe(self) -> dict:
        return {"variant": self.variant, "n": len(self.items),
                "items": [{"id": i.id, "image_sha256": hashlib.sha256(i.image.read_bytes()).hexdigest()}
                          for i in self.items]}


@lru_cache(maxsize=None)
def _registry():
    from tt_totalseg.variants.registry import load_registry
    return load_registry()


@lru_cache(maxsize=None)
def _eval_variants():
    spec = importlib.util.spec_from_file_location("ts_eval_variants", Path(__file__).with_name("eval_variants.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _item(variant: str, sid: str) -> Item:
    if sid == "sample":
        return Item(sid, SAMPLE_CT, None)
    mr = _registry().variant(variant).modality == "MR"
    sdir = (config.DATA_ROOT / "eval_mr" if mr else config.EVAL_DATA_DIR) / sid
    return Item(sid, sdir / ("mri.nii.gz" if mr else "ct.nii.gz"), sdir)


def load_split(split: str) -> Split:
    variant, sids = CASES[split]
    return Split(split, variant, tuple(_item(variant, s) for s in sids))


def _bf16_factory(part):
    def factory(net: torch.nn.Module):
        net = net.to(torch.bfloat16).eval()

        @torch.inference_mode()
        def forward(x: torch.Tensor) -> torch.Tensor:
            return net(x.to(torch.bfloat16)).float()
        return forward
    return factory


def _run_all(model, s: Split) -> dict[str, torch.Tensor]:
    model._runtimes.clear()
    out = {}
    for k, item in enumerate(s.items):
        seg = model(item.image, variant=s.variant)
        out[f"{k}.labels"] = torch.from_numpy(seg.labels.astype(np.float32))
    model._runtimes.clear()
    return out


def reference(dtype: torch.dtype):
    from tt_totalseg.api import TotalSegmentator
    from tt_totalseg.reference.model import set_deterministic

    set_deterministic(refmanifest.CANONICAL_THREADS)
    model = TotalSegmentator.from_pretrained(backend="cpu_fp32", warmup=False)
    if dtype == torch.bfloat16:
        model._forward_factory = _bf16_factory
    return lambda s: _run_all(model, s)


@contextmanager
def device(profile: str):
    from tt_totalseg.api import TotalSegmentator

    model = TotalSegmentator.from_pretrained(backend="tt", profile=profile, warmup=False)
    try:
        yield lambda s: _run_all(model, s)
    finally:
        model.close()


def _mean_dice(labels: np.ndarray, item: Item, variant: str) -> float | None:
    v = _registry().variant(variant)
    return _eval_variants().score(labels, item.subject_dir, v.output_classes, v.task)["mean_dice_present"]


def metrics(out: dict, ref: dict, s: Split) -> dict[str, float]:
    """Worst subject of the split: the lowest voxel label agreement with ref_fp32, and the largest
    |mean Dice(out) - mean Dice(ref_fp32)| against the ground truth (eval_variants.score, mean over present classes)."""
    agree, delta = [], []
    for k, item in enumerate(s.items):
        got, want = out[f"{k}.labels"].numpy(), ref[f"{k}.labels"].numpy()
        agree.append(float((got == want).mean()))
        if DELTA in METRICS[s.name]:
            d_got, d_want = (_mean_dice(x.astype(np.uint8), item, s.variant) for x in (got, want))
            delta.append(abs(d_got - d_want) if d_got is not None and d_want is not None else float("nan"))
    m = {AGREE: min(agree)}
    if delta:
        m[DELTA] = float("nan") if any(np.isnan(delta)) else max(delta)
    return m


def synthetic_split(split: str) -> Split:
    return Split("sample", DEFAULT_VARIANT, (Item("x", SAMPLE_CT, None),))


def synthetic_outputs(split: str) -> dict[str, torch.Tensor]:
    return {"0.labels": torch.randint(0, 4, (4, 4, 4), generator=torch.Generator().manual_seed(0)).float()}
