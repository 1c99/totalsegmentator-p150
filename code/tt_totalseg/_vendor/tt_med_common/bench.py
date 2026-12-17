"""Timing primitives of the speed tables: warm samples in ms, their summary, and device-only trace replays."""

from __future__ import annotations

import socket
import time

import numpy as np


def summarize(ms: list[float]) -> dict:
    if not ms:
        raise ValueError("no samples")
    a = np.asarray(ms, dtype=float)
    r = lambda v: round(float(v), 3)  # noqa: E731
    return {"n": len(a), "p50_ms": r(np.percentile(a, 50)), "p90_ms": r(np.percentile(a, 90)), "min_ms": r(a.min()),
            "max_ms": r(a.max()), "mean_ms": r(a.mean())}


def time_ms(fn, n: int, warmup: int, clock=time.perf_counter) -> list[float]:
    """Wall time of `n` calls of `fn` after `warmup` untimed ones, in ms."""
    out = []
    for i in range(warmup + n):
        t0 = clock()
        fn()
        dt = (clock() - t0) * 1e3
        if i >= warmup:
            out.append(dt)
    return out


def trace_replay_ms(ttnn, device, trace_id, n: int, warmup: int, cq_id: int = 0, clock=time.perf_counter) -> list[float]:
    """Device-only time of one replay: non-blocking execute_trace, then wait for the device. No H2D, no readback."""
    def once():
        ttnn.execute_trace(device, trace_id, cq_id=cq_id, blocking=False)
        ttnn.synchronize_device(device)

    return time_ms(once, n, warmup, clock)


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """A server already on `port` would answer a benchmark's /health in place of the one it starts."""
    with socket.socket() as s:
        return s.connect_ex((host, port)) == 0
