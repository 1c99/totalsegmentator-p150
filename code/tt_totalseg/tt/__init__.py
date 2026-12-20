"""TTNN backend. Plugs into BACKENDS["tt"] (code/scripts/eval.py) and STAGE_BACKENDS["tt"]
(code/scripts/stage_pcc.py). The profile comes from $TT_TOTALSEG_PROFILE (fast | accurate)."""
import atexit
import json
import logging
import os
import warnings
from pathlib import Path
from typing import Mapping, Optional

import torch

from tt_totalseg.tt.profiles import DEFAULT_PROFILE

ARCH_BLOCKS = Path(__file__).resolve().parents[1] / "tests" / "arch_blocks"
log = logging.getLogger("tt_totalseg")
_DEVICE = None
_DEVICE_INFO: dict = {}
_REFS = 0

DEVICE_PARAMS = {"l1_small_size": 32768, "trace_region_size": int(os.environ.get("TT_TOTALSEG_TRACE_REGION_MB", "256")) << 20}
DISPATCH_ENV = "TT_DISPATCH_CORE_TYPE"
DISPATCH_MODES = ("eth", "worker", "auto")
_ETH_PATCH_MARKER = "single_chip_arch_1cq_no_dispatch_s"   # a symbol tt-metal's Blackhole ETH-dispatch patch adds


def _eth_dispatch_patched() -> bool:
    root = os.environ.get("TT_METAL_HOME")
    if not root:
        return False
    try:
        return _ETH_PATCH_MARKER in (Path(root) / "tt_metal" / "impl" / "dispatch" / "topology.cpp").read_text(errors="ignore")
    except OSError:
        return False


def resolve_dispatch(value: Optional[str] = None) -> str:
    """$TT_DISPATCH_CORE_TYPE: `eth` (default, every simulator run), `worker` (one Tensix column dispatches: the
    first fallback if ETH dispatch fails at bring-up), or `auto` (`eth` when the tt-metal tree has the Blackhole
    ETH-dispatch patch, else `worker` with a warning)."""
    v = (value or os.environ.get(DISPATCH_ENV) or "eth").strip().lower()
    if v not in DISPATCH_MODES:
        raise ValueError(f"{DISPATCH_ENV}={v!r}; expected one of {DISPATCH_MODES}")
    if v != "auto":
        return v
    if _eth_dispatch_patched():
        return "eth"
    msg = (f"{DISPATCH_ENV}=auto: the tt-metal tree has no Blackhole ETH-dispatch patch "
           "(tt_metal/impl/dispatch/topology.cpp); opening with worker dispatch")
    warnings.warn(msg, RuntimeWarning, stacklevel=3)
    log.warning(msg)
    return "worker"


def open_device(device_id: int = 0, dispatch: Optional[str] = None):
    """One simulated/real P150 per process, L1_SMALL for conv; dispatch from resolve_dispatch(). Every call takes a
    reference that close_device() releases; the chip closes with the last one (or at exit)."""
    global _DEVICE, _DEVICE_INFO, _REFS
    if _DEVICE is not None:
        if device_id != _DEVICE_INFO["device_id"]:
            raise RuntimeError(f"device {_DEVICE_INFO['device_id']} is already open in this process; "
                               f"cannot also open device {device_id}")
        if (mode := resolve_dispatch(dispatch)) != _DEVICE_INFO["dispatch"]:
            raise RuntimeError(f"device {device_id} is already open with {_DEVICE_INFO['dispatch']} dispatch in this "
                               f"process; cannot reopen it with {mode} dispatch")
        _REFS += 1
        return _DEVICE
    mode = resolve_dispatch(dispatch)
    import ttnn
    core = ttnn.DispatchCoreType.ETH if mode == "eth" else ttnn.DispatchCoreType.WORKER
    _DEVICE = ttnn.open_device(device_id=device_id, l1_small_size=DEVICE_PARAMS["l1_small_size"],
                               trace_region_size=DEVICE_PARAMS["trace_region_size"], dispatch_core_config=ttnn.DispatchCoreConfig(core))
    _REFS = 1
    g = _DEVICE.compute_with_storage_grid_size()
    _DEVICE_INFO = {"device_id": device_id, "dispatch": mode, "grid": f"{g.x}x{g.y}"}
    log.info("Device %d open: %s dispatch, compute grid %dx%d", device_id, mode, g.x, g.y)
    atexit.register(close_device, force=True)
    return _DEVICE


def device_info() -> dict:
    """What the open device was opened with: device_id, dispatch, compute grid. Empty when none is open."""
    return dict(_DEVICE_INFO) if _DEVICE is not None else {}


def close_device(force: bool = False) -> None:
    """Release one reference; the chip closes when none is left, or at once with force=True."""
    global _DEVICE, _REFS
    if _DEVICE is None:
        return
    _REFS -= 1
    if _REFS > 0 and not force:
        return
    import sys
    import ttnn
    if "tt_totalseg._vendor.tt_med_common.unet.trace" in sys.modules:
        sys.modules["tt_totalseg._vendor.tt_med_common.unet.trace"].release()
    dev, _DEVICE, _REFS = _DEVICE, None, 0
    ttnn.close_device(dev)


def block_from_configuration(cm) -> dict:
    """nnU-Net ConfigurationManager -> the engine's architecture block."""
    return {"network_class_name": cm.network_arch_class_name, "arch_kwargs": cm.network_arch_init_kwargs,
            "_kw_requires_import": list(cm.network_arch_init_kwargs_req_import)}


def load_297_block_and_weights():
    """Task 297 without nnunetv2: the exported architecture block and the pinned checkpoint's weights."""
    from tt_totalseg.config import MODEL_DIR
    block = json.loads((ARCH_BLOCKS / "297_3d_fullres.json").read_text())
    ckpt = torch.load(MODEL_DIR / "fold_0" / "checkpoint_final.pth", map_location="cpu", weights_only=False)
    return block, ckpt["network_weights"]


def build(block: Mapping, state_dict: Mapping, profile: str = None):
    from tt_totalseg.tt.network import TtUNet
    return TtUNet.from_block(block, state_dict, open_device(), profile or os.environ.get("TT_TOTALSEG_PROFILE", DEFAULT_PROFILE))


def make_tt_patch_forward(bundle):
    net = build(block_from_configuration(bundle.configuration_manager), bundle.network.state_dict())
    return lambda x: net(x.float())


def make_tt_stage_fn(bundle):
    net = build(block_from_configuration(bundle.configuration_manager), bundle.network.state_dict())

    def stage_fn(x):
        out = net.stages(x.float())
        out["input"] = x
        return out

    return stage_fn
