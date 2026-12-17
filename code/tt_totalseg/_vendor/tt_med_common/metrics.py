"""Device-vs-reference metrics, all in float64. A constant or non-finite input gives NaN, which every gate in
`gates` counts as a failure."""

from __future__ import annotations

import numpy as np
import torch


def pcc(golden: torch.Tensor, actual: torch.Tensor) -> float:
    """Pearson correlation of the flattened tensors (the quantity ttnn.comparison.comp_pcc reports)."""
    g, a = golden.double().flatten(), actual.double().flatten()
    g, a = g - g.mean(), a - a.mean()
    return float((g @ a) / (g.norm() * a.norm()))


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine similarity over the last dim."""
    return torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=-1)


def nrmse(golden: torch.Tensor, actual: torch.Tensor) -> float:
    """rmse / std(golden): catches a constant or scaled output that PCC misses."""
    g, a = golden.double(), actual.double()
    return float((a - g).pow(2).mean().sqrt() / g.std())


def stage_metrics(golden: torch.Tensor, actual: torch.Tensor) -> dict:
    """pcc, nrmse, max |error| and max |golden| of one stage; refuses a shape mismatch rather than broadcasting."""
    if golden.shape != actual.shape:
        raise ValueError(f"shape {tuple(actual.shape)} != golden {tuple(golden.shape)}")
    g, a = golden.double(), actual.double()
    err = a - g
    return {"pcc": pcc(g, a), "nrmse": float(err.pow(2).mean().sqrt() / g.std()), "max_abs": float(err.abs().max()),
            "golden_absmax": float(g.abs().max())}


def dice(a, b, empty: float | None = 1.0) -> float | None:
    """Dice of two boolean masks (numpy or torch); `empty` when both are empty."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    s = int(a.sum()) + int(b.sum())
    return empty if s == 0 else 2.0 * int((a & b).sum()) / s
