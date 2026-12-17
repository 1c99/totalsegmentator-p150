"""One ViT / DINOv2 encoder block in TTNN, shared by the RAD-DINO (ViT-B/14), H-optimus-0 and Midnight-12k (ViT-g/14)
ports. Each port keeps its own weight mapping and forward loop; the block, its precision table and the patch-embed
and final-norm ops live here.

Block: LN -> fused QKV -> split heads -> SDPA -> concat heads -> proj, + residual; LN -> MLP, + residual. Built on
tt-metal v0.81.0-rc1 `models/experimental/depth_anything_v2/tt/model_def.py` `vit_layer` (Apache-2.0). The token
tensor keeps its logical length (tile-padded on device); SDPA fills the padded key columns with -inf itself, so no
attention mask is built. LayerScale is expected folded into proj / fc2 by the caller's weight mapping.

`ViTSpec` holds every choice the three ports differ in, so one op sequence serves all of them:
  mlp        "gelu" (fc1, gelu, fc2) or "swiglu" (one minimal_matmul with the fused gate, then fc2)
  matmul     "linear" (ttnn.linear) or "minimal" (ttnn.experimental.minimal_matmul with its own blocking)
  residual   dtype of the residual stream; branch outputs and every matmul input stay bf16
  sdpa_chunk q / k chunk size; None runs one chunk over the whole tile-padded sequence

ttnn is imported when a block is built, so `Kernel`, `Profile`, `ViTSpec` and `swiglu_pairs` import on a host
without it, and a recording stand-in can be passed as `ttnn_mod` to test the op sequence.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass

import torch

TILE = 32
MLPS = ("gelu", "swiglu")
MATMULS = ("linear", "minimal")


@dataclass(frozen=True)
class Kernel:
    fidelity: str
    fp32_acc: bool
    approx: bool = False


HIFI4_FP32 = Kernel("HiFi4", True)
HIFI3_FP32 = Kernel("HiFi3", True)
HIFI2_FP32 = Kernel("HiFi2", True)


@dataclass(frozen=True)
class Profile:
    """Every precision choice of the device graph. Strings rather than ttnn enums, so a profile table imports (and
    documents itself) on a host without ttnn."""

    name: str
    weight_dtype: str
    matmul: Kernel
    layernorm: Kernel
    sdpa: Kernel | None  # None = the op's own default config
    embed_weight_dtype: str = "bfloat16"
    weight_dtype_overrides: tuple[tuple[str, str], ...] = ()  # (matmul weight name, dtype) pairs that differ

    def dtype_of(self, weight: str) -> str:
        return dict(self.weight_dtype_overrides).get(weight, self.weight_dtype)


@dataclass(frozen=True)
class ViTSpec:
    heads: int
    head_dim: int
    ln_eps: float
    tokens: int  # logical sequence length
    mlp: str = "gelu"
    matmul: str = "linear"
    residual: str = "bfloat16"
    sdpa_chunk: int | None = None

    def __post_init__(self):
        if self.mlp not in MLPS or self.matmul not in MATMULS:
            raise ValueError(f"mlp {self.mlp!r} / matmul {self.matmul!r}: expected one of {MLPS} / {MATMULS}")
        if self.mlp == "swiglu" and self.matmul != "minimal":
            raise ValueError("the fused SwiGLU is a minimal_matmul option: swiglu needs matmul='minimal'")

    @property
    def padded_tokens(self) -> int:
        return -(-self.tokens // TILE) * TILE


def swiglu_pairs(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """(K, N) gate and up -> (K, 2N) with column tiles [gate_0, up_0, gate_1, up_1, ...], the weight (and bias) layout
    of ttnn.experimental.minimal_matmul(fuse_swiglu=True), which returns silu(gate) * up."""
    k, n = gate.shape
    return torch.stack([gate.reshape(k, n // TILE, TILE), up.reshape(k, n // TILE, TILE)], dim=2).reshape(k, 2 * n)


def kernel_config(k: Kernel | None, ttnn_mod=None):
    if k is None:
        return None
    tt = ttnn_mod or importlib.import_module("ttnn")
    return tt.WormholeComputeKernelConfig(math_fidelity=getattr(tt.MathFidelity, k.fidelity), math_approx_mode=k.approx,
                                          fp32_dest_acc_en=k.fp32_acc, packer_l1_acc=True)


def to_host(t, ttnn_mod=None) -> torch.Tensor:
    """Device (..., S, D) -> host (B, S, D) fp32."""
    tt = ttnn_mod or importlib.import_module("ttnn")
    out = tt.to_torch(t).float()
    return out.reshape(-1, out.shape[-2], out.shape[-1])


class ViTBlock:
    """The block's device ops for one spec and profile. Weights are a dict of device tensors per block:
    norm1_w/b, qkv_w/b, proj_w/b, norm2_w/b, fc1_w/b, fc2_w/b (fc1 in `swiglu_pairs` layout for SwiGLU)."""

    def __init__(self, device, spec: ViTSpec, profile: Profile, ttnn_mod=None):
        self.ttnn = tt = ttnn_mod or importlib.import_module("ttnn")
        self.device, self.spec, self.profile = device, spec, profile
        self.residual = getattr(tt, spec.residual)
        self.mm, self.ln, self.sdpa = (kernel_config(k, tt) for k in (profile.matmul, profile.layernorm, profile.sdpa))
        self.grid = grid = device.compute_with_storage_grid_size()
        chunk = spec.sdpa_chunk or spec.padded_tokens
        self.sdpa_pc = tt.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=chunk, k_chunk_size=chunk,
                                            exp_approx_mode=False)

    def embed(self, cols, w, table):
        """Device im2col columns (kept) -> token tensor: one matmul plus the CLS / position / bias table."""
        tt = self.ttnn
        x = tt.linear(cols, w, compute_kernel_config=self.mm, dtype=self.residual)
        out = tt.add(x, table, dtype=self.residual)
        tt.deallocate(x)
        return out

    def __call__(self, p: dict, x, *, poison_pad: float | None = None, branches: dict | None = None, name: str = ""):
        """One block on device tokens x (kept; the caller frees it). poison_pad (test hook) fills the tile-pad rows of
        qkv; branches, when given, receives the host attention and MLP branch outputs as `<name>.attn` / `<name>.mlp`."""
        tt, s = self.ttnn, self.spec
        h = self.norm(x, p["norm1_w"], p["norm1_b"])
        qkv = self.linear(h, p, "qkv")
        tt.deallocate(h)
        if poison_pad is not None:
            qkv = tt.fill_implicit_tile_padding(qkv, poison_pad)
        q, k, v = tt.transformer.split_query_key_value_and_split_heads(qkv, num_heads=s.heads, transpose_key=False)
        tt.deallocate(qkv)
        ctx = tt.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, scale=s.head_dim ** -0.5,
                                                          program_config=self.sdpa_pc, compute_kernel_config=self.sdpa)
        for t in (q, k, v):
            tt.deallocate(t)
        ctx = tt.transformer.concatenate_heads(ctx)
        attn = self.linear(ctx, p, "proj")
        tt.deallocate(ctx)
        x = tt.add(x, attn, dtype=self.residual)
        h = self.norm(x, p["norm2_w"], p["norm2_b"])
        h1 = self.linear(h, p, "fc1", fuse_swiglu=s.mlp == "swiglu")
        if s.mlp == "gelu":
            g = tt.gelu(h1)
            tt.deallocate(h1)
            h1 = g
        tt.deallocate(h)
        mlp = self.linear(h1, p, "fc2")
        tt.deallocate(h1)
        out = tt.add(x, mlp, dtype=self.residual)
        tt.deallocate(x)
        if branches is not None:
            branches[f"{name}.attn"], branches[f"{name}.mlp"] = to_host(attn, tt), to_host(mlp, tt)
        tt.deallocate(attn)
        tt.deallocate(mlp)
        return out

    def norm(self, x, w, b):
        """LayerNorm of the residual stream, in the bf16 the matmuls read (layer_norm returns its input dtype)."""
        tt = self.ttnn
        y = tt.layer_norm(x, weight=w, bias=b, epsilon=self.spec.ln_eps, compute_kernel_config=self.ln)
        if self.residual == tt.bfloat16:
            return y
        h = tt.typecast(y, tt.bfloat16)
        tt.deallocate(y)
        return h

    def final_norm(self, x, w, b):
        """The encoder's last LayerNorm, in the residual dtype."""
        return self.ttnn.layer_norm(x, weight=w, bias=b, epsilon=self.spec.ln_eps, compute_kernel_config=self.ln)

    def linear(self, x, p: dict, name: str, fuse_swiglu: bool = False):
        """x @ p[name_w] + p[name_b] in bf16. For "minimal", the fused SwiGLU gets an explicit blocking in which only
        M_block changes with the batch: during H-optimus-0 development it ran faster than the op's own choice, and a
        different N_block (8 at batch 1, 4 above) gave tile 0 of a batch of 8 other bits than alone."""
        tt = self.ttnn
        w, b = p[f"{name}_w"], p[f"{name}_b"]
        if self.spec.matmul == "linear":
            return tt.linear(x, w, bias=b, compute_kernel_config=self.mm, dtype=tt.bfloat16)
        cfg = None
        if fuse_swiglu:
            shape = x.padded_shape
            m_tiles = math.prod(shape[i] for i in range(len(shape) - 1)) // TILE
            cfg = tt.MinimalMatmulConfig(M_block_size=1 if m_tiles <= self.grid.x else 4, K_block_size=8,
                                         N_block_size=8, subblock_h=1, subblock_w=4,
                                         compute_with_storage_grid_size=self.grid)
        return tt.experimental.minimal_matmul(x, w, bias_tensor=b, config=cfg, compute_kernel_config=self.mm,
                                              dtype=tt.bfloat16, fuse_swiglu=fuse_swiglu)
