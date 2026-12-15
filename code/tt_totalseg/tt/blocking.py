"""conv3d blocking: (C_in_block, C_out_block, T_out_block, H_out_block, W_out_block) for one layer.

Constraints read from ttnn/cpp/ttnn/operations/experimental/conv3d/device/ at v0.81.0-rc1:
- C_in_block divides C_in and is a multiple of 32 (L1 alignment check uses the HAL value, 16 on BH).
- C_out_block is a multiple of 32 dividing padded C_out, and its tile count N_t must be divisible by
  out_subblock_w = min(N_t, dst_tiles) (`conv3d_program_factory.cpp:937`). With fp32 dest accumulation
  the DST holds 4 tiles in half-sync mode, so N_t is kept in {1, 2, 4}. 320 output channels (N_t=10)
  with the default full C_out failed exactly there (eval/logs/sim/probe_conv3d_b.log).
- The weight block (K_t x N_t tiles, K_t = kernel volume * C_in_block / 32) dominates the static CBs.
  K_t=108, N_t=4 (128 -> 128 channels at 27 taps, C_in_block 128) needed 1,478,656 B against 1,461,120 B
  of L1 (eval/logs/sim/stage_pcc_reduced_s0802_fast_l1_overflow.log), so K_t * N_t is capped at 216. N_t shrinks
  first for a large kernel (5x5x5 at N_t=4 would be 500 tiles); a kernel over 216 taps fits no block and is refused
  at build time (UnsupportedArchitecture). No registry network has such a kernel.
- T/H/W_out_block sets how many output voxels one matmul covers. 1x1x1 (the op default) ran 15 MFLOP/s
  on ttsim; 32-64 voxels per block ran 250-410 MFLOP/s (eval/logs/sim/probe_blocking_*.log). Those are
  simulator rates, not hardware; the hardware blocking comes from the bruteforce sweep later.
"""
from typing import Tuple

from tt_totalseg.tt.arch import UnsupportedArchitecture

ALIGN = 32
MAX_WEIGHT_TILES = 216    # K_t * N_t of one weight block; 108 * 4 tiles overflowed L1 (see below)
TARGET_VOXELS = 64


def _divisors_aligned(c: int):
    return [d for d in range(ALIGN, c + 1, ALIGN) if c % d == 0]


def c_in_block(cin: int, kernel_volume: int, n_t: int) -> int:
    fits = [d for d in _divisors_aligned(cin) if (kernel_volume * d // ALIGN) * n_t <= MAX_WEIGHT_TILES]
    return max(fits) if fits else ALIGN


def c_out_block(cout: int, kernel_volume: int = 1, dst_tiles: int = 4) -> int:
    """Largest N_t in {4, 2, 1} dividing the C_out tile count whose weight block still fits with C_in_block = 32."""
    n_t = -(-cout // ALIGN)
    fits = [d for d in (4, 2, 1) if d <= dst_tiles and n_t % d == 0 and kernel_volume * d <= MAX_WEIGHT_TILES]
    if not fits:
        raise UnsupportedArchitecture(f"a {kernel_volume}-tap conv3d kernel needs {kernel_volume} weight tiles per "
                                      f"block even at C_in_block = C_out_block = 32; the L1 cap is {MAX_WEIGHT_TILES}")
    return fits[0] * ALIGN


def spatial_block(out_dhw: Tuple[int, int, int]) -> Tuple[int, int, int]:
    d, h, w = out_dhw
    w_b = min(w, 16)
    h_b = min(h, max(1, TARGET_VOXELS // w_b))
    t_b = min(d, max(1, TARGET_VOXELS // (w_b * h_b)))
    return t_b, h_b, w_b


def conv3d_blocking(cin: int, cout: int, kernel: Tuple[int, int, int], out_dhw: Tuple[int, int, int]):
    kv = kernel[0] * kernel[1] * kernel[2]
    cout_b = c_out_block(cout, kv)
    return (c_in_block(cin, kv, cout_b // ALIGN), cout_b) + spatial_block(out_dhw)
