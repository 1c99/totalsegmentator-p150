"""Open and close one p150, with the dispatch core type chosen by TT_DISPATCH_CORE_TYPE (auto | eth | worker).

Unset, it is `eth` under the simulator (TT_METAL_SIMULATOR set) and `auto` on hardware. `auto` opens with ETH
dispatch when the tt-metal tree carries the Blackhole ETH-dispatch patch (its marker in
tt_metal/impl/dispatch/topology.cpp), else with the stock worker dispatch and a RuntimeWarning. The pinned
v0.81.0-rc1 (18b718f8) has no such patch, so on a p150 `auto` means worker dispatch, which takes one Tensix column
(an 11 x 10 grid instead of 12 x 10). Device graphs read the grid from the device.
"""

from __future__ import annotations

import contextlib
import os
import warnings
from pathlib import Path

DISPATCH_ENV = "TT_DISPATCH_CORE_TYPE"
DISPATCH_MODES = ("auto", "eth", "worker")
ETH_PATCH_MARKER = "single_chip_arch_1cq_no_dispatch_s"
L1_SMALL_SIZE = 32768


def _tt_metal_home() -> Path | None:
    if os.environ.get("TT_METAL_HOME"):
        return Path(os.environ["TT_METAL_HOME"])
    try:
        import ttnn

        return Path(ttnn.__file__).resolve().parents[2]
    except Exception:  # noqa: BLE001 -- no tree to probe means no patch
        return None


def eth_dispatch_available() -> bool:
    root = _tt_metal_home()
    try:
        return root is not None and ETH_PATCH_MARKER in (root / "tt_metal/impl/dispatch/topology.cpp").read_text(
            errors="ignore")
    except OSError:
        return False


def resolve_dispatch(value: str | None = None) -> str:
    """`eth` or `worker`: `value`, else TT_DISPATCH_CORE_TYPE, else eth on the simulator and auto on hardware."""
    mode = (value or os.environ.get(DISPATCH_ENV) or ("eth" if os.environ.get("TT_METAL_SIMULATOR") else "auto"))
    mode = mode.strip().lower()
    if mode not in DISPATCH_MODES:
        raise ValueError(f"{DISPATCH_ENV}={mode!r}: expected one of {DISPATCH_MODES}")
    if mode != "auto":
        return mode
    if eth_dispatch_available():
        return "eth"
    warnings.warn(f"{DISPATCH_ENV}=auto: tt-metal has no Blackhole ETH-dispatch patch "
                  "(tt_metal/impl/dispatch/topology.cpp), opening the p150 with worker dispatch (11 x 10 grid); "
                  f"set {DISPATCH_ENV}=eth to force ETH", RuntimeWarning, stacklevel=3)
    return "worker"


def device_open_kwargs(device_id: int = 0, trace_region_size: int = 0) -> dict:
    """ttnn.open_device arguments; the trace bank is reserved only when `trace_region_size` > 0."""
    if trace_region_size < 0:
        raise ValueError(f"trace_region_size={trace_region_size}: expected >= 0")
    return {"device_id": device_id, "l1_small_size": L1_SMALL_SIZE,
            **({"trace_region_size": trace_region_size} if trace_region_size else {})}


@contextlib.contextmanager
def open_p150(device_id: int = 0, dispatch: str | None = None, trace_region_size: int | None = None):
    """The open device for the `with` body, always closed after it. `dispatch` as in `resolve_dispatch`."""
    import ttnn

    mode = resolve_dispatch(dispatch)
    kwargs = device_open_kwargs(device_id, trace_region_size or 0)
    if mode == "eth":
        kwargs["dispatch_core_config"] = ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH)
    device = ttnn.open_device(**kwargs)
    try:
        yield device
    finally:
        ttnn.close_device(device)
