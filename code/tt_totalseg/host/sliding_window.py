"""Host-side tiling and Gaussian blending, a line-for-line port of nnU-Net 2.8.1's
`predict_sliding_window_return_logits` with the network call replaced by a pluggable PatchForward.

The TT backend reuses this unchanged: only `patch_forward` differs. Accumulators default to fp16
because that is what upstream uses (predicted_logits and n_predictions are torch.half).
"""
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from nnunetv2.inference.sliding_window_prediction import compute_gaussian, compute_steps_for_sliding_window

from tt_totalseg.reference.model import PatchForward

Slicer = Tuple[slice, ...]


class NonFiniteOutput(RuntimeError):
    """NaN or inf in network output or blended logits. Argmax would turn it into a confident label map, so the
    pipeline stops instead (the server answers 500 with this message)."""


def all_finite(t: torch.Tensor) -> bool:
    """torch.isfinite(t).all() in one reduction without a bool copy: NaN propagates through min and max, and an inf
    is the min or the max."""
    lo, hi = torch.aminmax(t)
    return bool(torch.isfinite(lo)) and bool(torch.isfinite(hi))


@dataclass(frozen=True)
class TilePlan:
    padded_shape: Tuple[int, ...]
    revert_padding: Tuple[slice, ...]
    slicers: List[Slicer]


def plan_tiles(image_shape: Sequence[int], patch_size: Sequence[int], step: float) -> TilePlan:
    dummy = torch.empty((1, *image_shape), dtype=torch.uint8)
    padded, revert = pad_nd_image(dummy, list(patch_size), "constant", {"value": 0}, True, None)
    steps = compute_steps_for_sliding_window(padded.shape[1:], list(patch_size), step)
    slicers = [
        (slice(None), *[slice(s, s + p) for s, p in zip((sx, sy, sz), patch_size)])
        for sx in steps[0] for sy in steps[1] for sz in steps[2]
    ]
    return TilePlan(tuple(padded.shape[1:]), tuple(revert[1:]), slicers)


@torch.inference_mode()
def sliding_window_logits(data: torch.Tensor, patch_forward: PatchForward, patch_size: Sequence[int],
                          num_classes: int, step: float, use_gaussian: bool = True,
                          accum_dtype: torch.dtype = torch.half) -> torch.Tensor:
    """data: [1, X, Y, Z] float32 preprocessed volume. Returns [num_classes, X, Y, Z] logits."""
    assert data.ndim == 4
    padded, revert = pad_nd_image(data, list(patch_size), "constant", {"value": 0}, True, None)
    plan = plan_tiles(data.shape[1:], patch_size, step)
    assert tuple(padded.shape[1:]) == plan.padded_shape
    logits = torch.zeros((num_classes, *padded.shape[1:]), dtype=accum_dtype)
    weight = torch.zeros(padded.shape[1:], dtype=accum_dtype)
    if use_gaussian:
        gaussian = compute_gaussian(tuple(patch_size), sigma_scale=1. / 8, value_scaling_factor=10,
                                    dtype=accum_dtype, device=torch.device("cpu"))
    else:
        gaussian = 1
    for i, sl in enumerate(plan.slicers):
        tile = torch.clone(padded[sl][None], memory_format=torch.contiguous_format)
        pred = patch_forward(tile)[0]
        if not all_finite(pred):
            raise NonFiniteOutput(f"network output of tile {i} of {len(plan.slicers)} is not finite")
        if use_gaussian:
            pred *= gaussian
        logits[sl] += pred
        weight[sl[1:]] += gaussian
    torch.div(logits, weight, out=logits)
    if not all_finite(logits):
        raise NonFiniteOutput("blended logits are not finite (fp16 accumulator overflow)")
    return logits[(slice(None), *revert[1:])]
