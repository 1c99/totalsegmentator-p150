"""Accuracy metrics for device-vs-reference tensors. PCC alone is blind on constant tensors
(tt-metal #59488 for comp_pcc), so every check also reports max abs error and NRMSE."""
import numpy as np
import torch


def _np(t) -> np.ndarray:
    return (t.detach().float().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)).astype(np.float64).ravel()


def metrics(got, ref) -> dict:
    g, r = _np(got), _np(ref)
    assert g.shape == r.shape, f"shape mismatch {g.shape} vs {r.shape}"
    gc, rc = g - g.mean(), r - r.mean()
    denom = np.sqrt((gc @ gc) * (rc @ rc))
    pcc = float((gc @ rc) / denom) if denom > 0 else (1.0 if np.array_equal(g, r) else 0.0)
    err = g - r
    rms_ref = float(np.sqrt((r * r).mean()))
    return {"pcc": pcc, "max_abs_err": float(np.abs(err).max()), "ref_max_abs": float(np.abs(r).max()),
            "nrmse": float(np.sqrt((err * err).mean()) / rms_ref) if rms_ref > 0 else float(np.sqrt((err * err).mean()))}
