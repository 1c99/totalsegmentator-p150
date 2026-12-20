"""Trace capture and replay of one TtUNet tile forward.

A trace replays the device commands of one forward at the buffer addresses it was captured with. Any device buffer
allocated while a trace is live can sit on those addresses and be overwritten at the next replay, so this module
keeps at most one live trace per process (the slot) and every allocating path calls `release()` first: building a
network, an untraced forward, a capture for another network or tile shape.

Per (network, tile shape): the first call runs untraced (it compiles the programs and prepares the conv weights,
both of which allocate), the next call captures and replays, later calls copy the tile into the captured input
buffer and replay. The sliding window feeds one network one fixed patch shape, so a volume of N tiles pays one
untraced forward (first use only) and one capture, and replays the rest.

A capture that raises ends the capture, frees the trace and its input, and turns tracing off for the rest of the
process: that tile and every later one run untraced.
"""
import os
import warnings
from dataclasses import dataclass
from typing import Optional

import torch
import ttnn

from . import ops

def enabled(env: Optional[str]) -> bool:
    """$<env>: 1 traces the tile forward, 0 (default, and always when env is None) runs every tile op by op. Off by
    default: on the p150a the op-by-op host dispatch already overlaps the device forward, so replay saved no
    measurable time (totalsegmentator-p150 packaging/evidence/p150/wavefive-r7-9700x/speed/warm_*.json), and the
    end-to-end gates ran op by op."""
    v = os.environ.get(env, "0").strip().lower() if env else "0"
    if v not in ("0", "1"):
        raise ValueError(f"{env}={v!r}; expected 1 or 0")
    return v == "1"


@dataclass
class _Live:
    net: object
    shape: tuple
    trace_id: object
    x: object       # captured input buffer, [1, D, H, W, pad32(Cin)] bf16 row-major
    logits: object  # captured output buffer


_live: Optional[_Live] = None
_disabled = False


def release() -> None:
    """Free the live trace and its input and output buffers. Idempotent."""
    global _live
    if _live is None:
        return
    live, _live = _live, None
    ttnn.release_trace(live.net.device, live.trace_id)
    ttnn.deallocate(live.x)
    ttnn.deallocate(live.logits)


def is_live(net, shape) -> bool:
    return _live is not None and _live.net is net and _live.shape == tuple(shape)


def _capture(net, shape, host) -> _Live:
    x_dev = ttnn.to_device(host, net.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    try:
        tid = ttnn.begin_trace_capture(net.device, cq_id=0)
        try:
            try:
                logits = net.forward_device(x_dev)["logits"]
            finally:
                ttnn.end_trace_capture(net.device, tid, cq_id=0)
        except BaseException:
            ttnn.release_trace(net.device, tid)
            raise
    except BaseException:
        ttnn.deallocate(x_dev)
        raise
    return _Live(net, shape, tid, x_dev, logits)


def forward(net, x: torch.Tensor) -> torch.Tensor:
    """net(x) through the live trace of (net, x.shape), capturing it when needed. Host fp32 in and out."""
    global _live, _disabled
    if _disabled:
        return net.untraced(x)
    shape = tuple(x.shape)
    host = ops.to_host_tensor(x)
    if not is_live(net, shape):
        release()
        try:
            _live = _capture(net, shape, host)
        except Exception as e:  # noqa: BLE001 - any capture failure leaves the untraced forward working
            _disabled = True
            warnings.warn(f"tile trace capture failed, running untraced for the rest of the process: {e}",
                          RuntimeWarning, stacklevel=2)
            return net.untraced(x)
    else:
        ttnn.copy_host_to_device_tensor(host, _live.x, cq_id=0)
    ttnn.execute_trace(net.device, _live.trace_id, cq_id=0, blocking=False)
    return ops.to_host(_live.logits, net.num_classes, net.spec.ndim)
