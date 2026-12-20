"""Host-side (torch only, no ttnn) weight and input layout for a ViT / DINOv2 encoder on the device.

Every function here works in fp32 and returns fp32 tensors; the port rounds them once when it uploads them. The port
keeps its own key names (timm, transformers or its own reference) and calls these helpers with plain tensors.

Patch embedding as one matmul
-----------------------------
A patch-embedding Conv2d with kernel = stride = p is a linear map applied to each non-overlapping p x p x C patch:

    tok[n, :] = W_conv.reshape(D, C*p*p) @ patch_n.flatten() + b_conv

So the host lays the image out as patch rows (`patch_columns`), one row per token, flattened in the conv weight's own
(C, kh, kw) order, and the device runs one (T, K) @ (K, D) matmul. K = C*p*p (588 for p = 14) is padded with zero
columns up to a tile multiple (608), and the weight gets the same number of zero rows (`patch_embed_weight`), so the
padding adds exact zeros to every dot product.

The rows of the token tensor in front of the patches (CLS and any register tokens) are learned constants, not
functions of the image. `patch_columns` leaves those rows of the input at zero, so the matmul gives exactly 0 there.
Everything that does not depend on the pixels is then one additive constant per (row, channel) (`embed_table`):

    prefix rows:  token_i (+ pos_i when the model adds a position to it)
    patch rows:   pos_n + b_conv

and the whole embedding stage on the device is `cols @ W + table`: one matmul and one add, with no concat, no
broadcast of CLS and no separate bias add. The table is summed in fp32 on the host and rounded once on upload.

LayerScale folded into the preceding linear
-------------------------------------------
DINOv2 scales each residual branch per channel: x + gamma * (h @ W^T + b). Per-channel scaling of the output of a
linear layer is the same as scaling the columns of its (in, out) weight and its bias:

    gamma * (h @ W^T + b) = h @ (W^T * gamma) + (b * gamma)

in exact arithmetic, so the scale costs nothing on the device. `fold_layerscale` forms W^T * gamma and b * gamma in
fp32 on the host. Each element is one fp32 multiply of two fp32 numbers, correctly rounded, with a relative error of
at most 2^-24: 2^15 times below the bf16 step (2^-9) of the rounding that follows on upload. The folded weight so
carries one rounding to the device dtype, and it equals the exact product rounded straight to bf16 except in rare
double-rounding ties (for a power-of-two gamma the fp32 product is exact). Applying gamma on the device instead would
round W, round gamma and round the scaled branch output: three roundings and one more op instead of one rounding.

Linear layout
-------------
torch's nn.Linear stores (out, in) and computes x @ W^T; ttnn.linear and minimal_matmul take (in, out). `linear_t`
returns the contiguous transpose. Separate q / k / v projections become one (3 * D, in) projection by concatenating
along the output axis (`fuse_qkv`) before the transpose, so the device runs one matmul and splits heads after it.
A SwiGLU fc1 that stores [x1 | gate] stacked on the output axis is split at `hidden` (`split_swiglu`).

Position-embedding resampling
-----------------------------
A checkpoint trained at one patch grid and run at another resamples its patch position embeddings on the grid
(`resample_patch_pos`): reshape to (1, D, G, G), interpolate to the new grid, reshape back. The prefix rows are not
resampled.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

TILE = 32


def tile_ceil(n: int, tile: int = TILE) -> int:
    """n rounded up to a multiple of `tile`."""
    return -(-n // tile) * tile


def patch_columns(pixels: torch.Tensor, patch: int, prefix: int = 1, tile: int = TILE) -> torch.Tensor:
    """(B, C, H, W) -> (B, prefix + (H/p)(W/p), tile_ceil(C p p)) fp32.

    Rows [0, prefix) are zero (the CLS and register slots); row prefix + gy * (W/p) + gx holds the patch at grid
    position (gy, gx) flattened as (c, ky, kx), which is the order of Conv2d.weight[d].flatten(). Columns past C p p
    are zero."""
    b, c, h, w = pixels.shape
    gh, gw = h // patch, w // patch
    k = c * patch * patch
    rows = pixels.float().reshape(b, c, gh, patch, gw, patch).permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, k)
    out = torch.zeros(b, prefix + gh * gw, tile_ceil(k, tile), dtype=torch.float32)
    out[:, prefix:, :k] = rows
    return out


def patch_embed_weight(conv_weight: torch.Tensor, tile: int = TILE) -> torch.Tensor:
    """Conv2d weight (D, C, p, p) -> (tile_ceil(C p p), D) fp32 for `patch_columns(...) @ w`; the pad rows are zero."""
    d = conv_weight.shape[0]
    k = conv_weight[0].numel()
    w = torch.zeros(tile_ceil(k, tile), d, dtype=torch.float32)
    w[:k] = conv_weight.detach().float().reshape(d, k).T
    return w


def embed_table(patch_pos: torch.Tensor, conv_bias: torch.Tensor, prefix_tokens: torch.Tensor,
                prefix_pos: torch.Tensor | None = None) -> torch.Tensor:
    """The additive constant of the embedding stage, (P + N, D) fp32.

    patch_pos (N, D): position embedding of each patch row; conv_bias (D,): the patch conv bias.
    prefix_tokens (P, D): CLS then any register tokens, in token order.
    prefix_pos (P', D), P' <= P, or None: position embeddings added to the first P' prefix rows. DINOv2 / RAD-DINO /
    transformers Dinov2 add one to CLS (P' = 1); timm `no_embed_class=True` (H-optimus-0) adds none (None)."""
    head = prefix_tokens.detach().float()
    if prefix_pos is not None:
        pp = prefix_pos.detach().float()
        head = torch.cat([head[: pp.shape[0]] + pp, head[pp.shape[0]:]])
    return torch.cat([head, patch_pos.detach().float() + conv_bias.detach().float()])


def linear_t(weight: torch.Tensor) -> torch.Tensor:
    """nn.Linear weight (out, in) -> contiguous fp32 (in, out), the layout ttnn.linear and minimal_matmul take."""
    return weight.detach().float().T.contiguous()


def fuse_qkv(q: tuple[torch.Tensor, torch.Tensor], k: tuple[torch.Tensor, torch.Tensor],
             v: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Separate nn.Linear (weight (D, in), bias (D,)) q / k / v projections -> one fp32 nn.Linear-form pair,
    weight (3D, in) and bias (3D,), output rows [q | k | v]. `block_tensors` (or `linear_t`) transposes it."""
    w = torch.cat([q[0].detach().float(), k[0].detach().float(), v[0].detach().float()])
    b = torch.cat([q[1].detach().float(), k[1].detach().float(), v[1].detach().float()])
    return w, b


def fold_layerscale(weight: torch.Tensor, bias: torch.Tensor, gamma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """nn.Linear (weight (out, in), bias (out,)) followed by a per-channel scale gamma (out,) -> one fp32 linear in
    (in, out) layout: (W^T * gamma, b * gamma). See the module docstring for why the fold is done here in fp32."""
    g = gamma.detach().float()
    return (weight.detach().float().T * g).contiguous(), bias.detach().float() * g


def split_swiglu(weight: torch.Tensor, bias: torch.Tensor, hidden: int) -> tuple[torch.Tensor, ...]:
    """SwiGLU fc1 stored as one nn.Linear with output rows [x1 (hidden) | gate (hidden)] -> (x1_w, x1_b, gate_w,
    gate_b), weights in (in, hidden) layout. The block computes silu(h @ x1_w + x1_b) * (h @ gate_w + gate_b)."""
    w, b = weight.detach().float(), bias.detach().float()
    return w[:hidden].T.contiguous(), b[:hidden], w[hidden:].T.contiguous(), b[hidden:]


def block_tensors(norm1: tuple[torch.Tensor, torch.Tensor], qkv: tuple[torch.Tensor, torch.Tensor],
                  proj: tuple[torch.Tensor, torch.Tensor], ls1: torch.Tensor,
                  norm2: tuple[torch.Tensor, torch.Tensor], fc1: tuple[torch.Tensor, torch.Tensor],
                  fc2: tuple[torch.Tensor, torch.Tensor], ls2: torch.Tensor,
                  swiglu_hidden: int | None = None) -> dict[str, torch.Tensor]:
    """fp32 host tensors of one pre-norm ViT block, keyed as `tt_med_common.vit.ViTBlock` reads them.

    Every argument is in torch's nn.Linear / nn.LayerNorm form: (weight, bias) pairs, qkv already fused on the output
    axis (out = 3D, see `fuse_qkv` for separate projections), ls1 / ls2 the LayerScale gammas. proj and fc2 get their
    LayerScale folded in (`fold_layerscale`). swiglu_hidden splits fc1 into fc1 (x1) and fc1g (gate); None keeps one
    fc1 (GELU MLP). Key order: norm1, qkv, proj, norm2, fc1, [fc1g], fc2."""
    f = lambda t: t.detach().float()  # noqa: E731
    out = {"norm1_w": f(norm1[0]), "norm1_b": f(norm1[1]), "qkv_w": linear_t(qkv[0]), "qkv_b": f(qkv[1])}
    out["proj_w"], out["proj_b"] = fold_layerscale(proj[0], proj[1], ls1)
    out.update(norm2_w=f(norm2[0]), norm2_b=f(norm2[1]))
    if swiglu_hidden is None:
        out.update(fc1_w=linear_t(fc1[0]), fc1_b=f(fc1[1]))
    else:
        out["fc1_w"], out["fc1_b"], out["fc1g_w"], out["fc1g_b"] = split_swiglu(fc1[0], fc1[1], swiglu_hidden)
    out["fc2_w"], out["fc2_b"] = fold_layerscale(fc2[0], fc2[1], ls2)
    return out


def resample_patch_pos(patch_pos: torch.Tensor, src_grid: int, dst_grid: int, mode: str = "bicubic") -> torch.Tensor:
    """(src_grid**2, D) patch position embeddings -> (dst_grid**2, D), interpolated on the 2-D grid in fp32 with
    size=(dst_grid, dst_grid) and align_corners=False. Returns the input as fp32 when the grids match."""
    pos = patch_pos.detach().float()
    if src_grid == dst_grid:
        return pos
    g = pos.reshape(1, src_grid, src_grid, -1).permute(0, 3, 1, 2)
    g = F.interpolate(g, size=(dst_grid, dst_grid), mode=mode, align_corners=False)
    return g.permute(0, 2, 3, 1).reshape(dst_grid * dst_grid, -1)
