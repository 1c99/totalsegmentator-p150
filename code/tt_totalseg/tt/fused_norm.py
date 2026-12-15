"""InstanceNorm + affine + optional residual + optional LeakyReLU as one ttnn.generic_op.

Kernels: kernels/norm_reader.cpp, kernels/norm_compute.cpp, kernels/norm_writer.cpp (JIT-compiled by tt-metal at
the first call for each compile-time configuration). x is [1, 1, R, C] bf16 TILE in DRAM; gamma and beta are
[1, 1, 1, C] TILE in the statistics dtype (bf16 or fp32), which is also the L1 format of the per-column scale and
shift. All arithmetic runs in fp32 DEST on the SFPU.

Work split: each 32-channel tile column is cut into K parts of contiguous tile rows, one core per part, so the
program uses Ct * K cores. Each part computes its own (mean, var) and sends them to the column's root core (part
0), which merges them (Chan) into scale and shift and sends those back; then every part writes its rows. K is
capped by MAX_PARTS because the root holds 2 * K fp32 tiles of partial statistics in L1.
"""
import os
import struct
from typing import Optional

import ttnn

from tt_totalseg.tt.norm_split import MAX_PARTS, part_rows, split_rows  # noqa: F401

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
CB_X, CB_RES, CB_GAMMA, CB_BETA, CB_SCALE, CB_SHIFT, CB_PART, CB_GATHER, CB_SS, CB_OUT = 0, 1, 2, 3, 4, 5, 6, 7, 8, 16
TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096}


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _core_ranges(grid, n):
    full_rows, rem = divmod(n, grid.x)
    rects = []
    if full_rows:
        rects.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, full_rows - 1)))
    if rem:
        rects.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    return ttnn.CoreRangeSet(rects)


def fused_instance_norm(x, gamma, beta, eps: float, slope: Optional[float], residual=None, defines=(),
                        max_parts: Optional[int] = None):
    """y = leaky(instance_norm(x) * gamma + beta + residual) over the rows of x, per channel column."""
    assert x.layout == ttnn.TILE_LAYOUT and x.dtype == ttnn.bfloat16, (x.layout, x.dtype)
    shape = list(x.shape)
    assert len(shape) == 4 and shape[0] == shape[1] == 1, shape
    rows = shape[2]
    pr, pc = x.padded_shape[2], x.padded_shape[3]
    rt, ct = pr // 32, pc // 32
    stats = gamma.dtype
    assert beta.dtype == stats and gamma.padded_shape[3] == pc
    if residual is not None:
        assert residual.dtype == ttnn.bfloat16 and list(residual.padded_shape) == list(x.padded_shape)
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    assert ct <= grid.x * grid.y, f"{ct} channel tiles > {grid.x * grid.y} cores"
    parts = split_rows(rt, ct, grid.x * grid.y, max_parts)
    k_parts = len(parts)
    ncores = ct * k_parts
    crs = _core_ranges(grid, ncores)
    out = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)

    def cb(idx, dtype, n):
        return ttnn.CBDescriptor(total_size=n * TILE_BYTES[dtype], core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=TILE_BYTES[dtype])])

    cbs = [cb(CB_X, ttnn.bfloat16, 2), cb(CB_GAMMA, stats, 1), cb(CB_BETA, stats, 1), cb(CB_SCALE, stats, 1),
           cb(CB_SHIFT, stats, 1), cb(CB_PART, ttnn.float32, 2), cb(CB_GATHER, ttnn.float32, 2 * k_parts),
           cb(CB_SS, stats, 2), cb(CB_OUT, ttnn.bfloat16, 2)]
    if residual is not None:
        cbs.append(cb(CB_RES, ttnn.bfloat16, 2))
    res = residual if residual is not None else x

    def logical(i):
        return i % grid.x, i // grid.x

    def noc_xy(i):
        c = device.worker_core_from_logical_core(ttnn.CoreCoord(*logical(i)))
        return [c.x, c.y]

    n_rows = part_rows(parts, rt, rows)
    weights = [f32_bits(nr / rows) for nr in n_rows]
    r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for col in range(ct):
        root = col * k_parts
        peers = [v for k in range(k_parts) for v in noc_xy(root + k)]
        for k, (r0, n) in enumerate(parts):
            cx, cy = logical(root + k)
            is_root = int(k == 0)
            last_rows = 32 if r0 + n < rt else rows - 32 * (rt - 1)
            r_rt[cx][cy] = [x.buffer_address(), gamma.buffer_address(), beta.buffer_address(), res.buffer_address(),
                            col, r0, n, ct, is_root, k_parts]
            w_rt[cx][cy] = [out.buffer_address(), col, r0, n, ct, is_root, k_parts, k, *noc_xy(root)] + peers
            c_rt[cx][cy] = [n, last_rows, f32_bits(1.0 / n_rows[k]), is_root, k_parts, f32_bits(eps),
                            f32_bits(slope or 0.0)] + weights
    fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader_ct = ([CB_X, CB_RES, CB_GAMMA, CB_BETA, CB_GATHER, CB_SS, int(residual is not None),
                  TILE_BYTES[ttnn.bfloat16], TILE_BYTES[stats]]
                 + ttnn.TensorAccessorArgs(x).get_compile_time_args()
                 + ttnn.TensorAccessorArgs(gamma).get_compile_time_args()
                 + ttnn.TensorAccessorArgs(beta).get_compile_time_args()
                 + ttnn.TensorAccessorArgs(res).get_compile_time_args())
    reader = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "norm_reader.cpp"), source_type=fp, core_ranges=crs,
                                   compile_time_args=reader_ct, runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor())
    writer_ct = ([CB_OUT, CB_PART, CB_GATHER, CB_SCALE, CB_SHIFT, CB_SS, TILE_BYTES[ttnn.bfloat16],
                  TILE_BYTES[ttnn.float32], TILE_BYTES[stats]] + ttnn.TensorAccessorArgs(out).get_compile_time_args())
    writer = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "norm_writer.cpp"), source_type=fp, core_ranges=crs,
                                   compile_time_args=writer_ct, runtime_args=w_rt, config=ttnn.WriterConfigDescriptor())
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for idx in (CB_GATHER,) + ((CB_GAMMA, CB_BETA, CB_SS) if stats == ttnn.float32 else ()):
        modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "norm_compute.cpp"), source_type=fp, core_ranges=crs,
        compile_time_args=[CB_X, CB_RES, CB_GAMMA, CB_BETA, CB_SCALE, CB_SHIFT, CB_OUT, CB_PART, CB_GATHER, CB_SS,
                           int(residual is not None), int(slope is not None)],
        runtime_args=c_rt, config=cc, defines=list(defines))
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in (0, 1)]
    inputs = [x, gamma, beta] + ([residual] if residual is not None else [])
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    return ttnn.generic_op(inputs + [out], prog)
