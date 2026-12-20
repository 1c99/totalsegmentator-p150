"""Tile upload and read-back with the channel padding done on the device.

The engine's own path (ops.to_device / ops.to_host) moves every tile through the host at its padded width: the input
is widened to 32 channels on the host before upload and the logits come back at 32 channels, about 335 MB each way
for an 80 x 256 x 256 tile, and the host-side conversions of those buffers take about as long as the network itself.
Here only the real channels cross PCIe: the input goes up as [1, C, D, H, W] bf16 and is zero-padded and permuted to
the engine's [1, D, H, W, 32] layout on the device; the logits are permuted back to [1, 32, D, H, W] on the device
and only the first `num_classes` channels are read. Both directions are pure data movement after the same fp32 to
bf16 rounding (round to nearest even) as the engine path, so the logits are bit-identical (the ports'
test_tile_io_device.py and tools/bitcheck.py).
"""
import torch
import ttnn

from .ops import pad_to


def upload(x_ncdhw: torch.Tensor, device):
    """Host fp32 [1, C, D, H, W] -> device bf16 row-major [1, D, H, W, pad32(C)], channels after C zero."""
    c = x_ncdhw.shape[1]
    t = ttnn.from_torch(x_ncdhw.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if pad_to(c) != c:
        padded = ttnn.pad(t, [(0, 0), (0, pad_to(c) - c), (0, 0), (0, 0), (0, 0)], 0.0)
        ttnn.deallocate(t)
        t = padded
    out = ttnn.permute(t, (0, 2, 3, 4, 1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(t)
    return out


def download(logits, num_classes: int) -> torch.Tensor:
    """Device [1, D, H, W, C'] -> host fp32 [1, num_classes, D, H, W]. The channel slice runs on a 4D view: on
    18b718f8, to_torch of a 5D row-major slice aborts in its reshape (TT_FATAL "Invalid arguments to reshape")."""
    t = ttnn.permute(logits, (0, 4, 1, 2, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _, c, d, h, w = t.shape
    t4 = ttnn.reshape(t, [c, d, h, w])
    s = ttnn.slice(t4, [0, 0, 0, 0], [num_classes, d, h, w], memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(t)
    out = ttnn.to_torch(s).float().unsqueeze(0)
    ttnn.deallocate(s)
    return out


def forward(net, x: torch.Tensor) -> torch.Tensor:
    """net's tile forward (host fp32 [1, C, D, H, W] in, fp32 logits out) through upload / download. 3D only."""
    from . import trace
    trace.release()
    x_dev = upload(x, net.device)
    try:
        logits = net.forward_device(x_dev)["logits"]
    finally:
        ttnn.deallocate(x_dev)
    try:
        return download(logits, net.num_classes)
    finally:
        ttnn.deallocate(logits)
