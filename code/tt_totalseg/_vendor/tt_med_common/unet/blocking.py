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
  on ttsim; 32-64 voxels per block ran 250-410 MFLOP/s (eval/logs/sim/probe_blocking_*.log).
- Output blocks on the p150a (tools/conv3d_sweep.py: every conv of the real networks, each layer shape timed with 14
  candidate T x H x W blocks, 2026-12-19). Every candidate gave the current block's output bit for bit on those
  shapes: T/H/W only partition the output voxels, C_in_block fixes the reduction order. The rule below, against the
  earlier 64-voxel W-then-H blocks, takes TotalSegmentator task 297's conv3d time per 112 x 112 x 128 tile from 71.7
  to 41.9 ms and nnU-Net msd-spleen's per 80 x 256 x 256 tile from 245.5 to 168.4 ms (fast; accurate alike);
  FleXray's 2D convs (D = 1) stay at 8.3 ms. Measured whole-network numbers are in the ports' evidence.
  - W up to 16 and H up to 4 output voxels, T takes the rest of 256 voxels (fast-foundationstereo-p150's blocking).
  - 512 voxels when the kernel spans T and both channel blocks are at most 64 wide: the largest-volume layers
    (32 -> 32 at 112 x 112 x 128 ran 13.0 ms at 1x4x16, 7.7 ms at 4x4x16, 6.3 ms at 8x4x16). With 128-wide blocks
    512 voxels ran up to 10x slower than 256.
  - An in-plane kernel (1 x k x k) on a volume has no halo along T, so its block grows in the plane instead: 1 x 8 x 32
    (32 -> 32 at 80 x 256 x 256: 14.5 ms at 4x4x16, 11.3 ms at 1x8x32). On a 2D map (D = 1) that block was slower.
- A block holds at most 64 voxels or a multiple of 32 (`_fits_ring`). The op's row-major patch buffer has 64 rows when
  T * H * W is not a multiple of 32 (`conv3d_program_factory.cpp:75`), and the reader fills it in chunks of 32 rows plus
  the remainder. Over 64 voxels the write pointer is then off a chunk boundary when a core starts its next block, and
  that block runs past the end of the buffer: 512 -> 256 at 12 x 12 x 12 with 5x4x12 blocks gave PCC 0.03 (4x4x12:
  0.99999). The sweep above had no such shape.
"""
from typing import Tuple

from .arch import UnsupportedArchitecture

ALIGN = 32
MAX_WEIGHT_TILES = 216    # K_t * N_t of one weight block; 108 * 4 tiles overflowed L1 (see below)
TARGET_VOXELS = 256
SMALL_BLOCK_TARGET_VOXELS = 512   # kernel spans T, C_in and C_out blocks <= 64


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


def _fits_ring(voxels: int) -> bool:
    return voxels <= 64 or voxels % 32 == 0


def spatial_block(out_dhw: Tuple[int, int, int], kernel: Tuple[int, int, int] = (3, 3, 3), cin_block: int = ALIGN,
                  cout_block: int = ALIGN) -> Tuple[int, int, int]:
    d, h, w = out_dhw
    if kernel[0] == 1 and kernel[1] > 1 and d > 1:
        w_b = min(w, 32)
        return 1, next(b for b in range(min(h, 8), 0, -1) if _fits_ring(b * w_b)), w_b
    small = kernel[0] > 1 and cin_block <= 64 and cout_block <= 64
    target = SMALL_BLOCK_TARGET_VOXELS if small else TARGET_VOXELS
    w_b = min(w, 16)
    h_b = min(h, 4)
    t_b = min(d, max(1, target // (w_b * h_b)))
    return next(b for b in range(t_b, 0, -1) if _fits_ring(b * h_b * w_b)), h_b, w_b


def conv3d_blocking(cin: int, cout: int, kernel: Tuple[int, int, int], out_dhw: Tuple[int, int, int]):
    kv = kernel[0] * kernel[1] * kernel[2]
    cout_b = c_out_block(cout, kv)
    cin_b = c_in_block(cin, kv, cout_b // ALIGN)
    return (cin_b, cout_b) + spatial_block(out_dhw, kernel, cin_b, cout_b)
