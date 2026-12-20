"""The shared plans-driven nnU-Net engine (`tt_med_common.unet`, vendored under `tt_totalseg._vendor`) with this
port's switches: $TT_TOTALSEG_TRACE (tile trace), $TT_TOTALSEG_FUSED_NORM (fused or composite InstanceNorm) and
$TT_TOTALSEG_TILE_IO (how a 3D tile crosses PCIe)."""
import os

from tt_totalseg._vendor.tt_med_common.unet import network as _engine
from tt_totalseg._vendor.tt_med_common.unet import tile_io as _tile_io
from tt_totalseg.tt.profiles import FUSED_NORM_ENV

TILE_IO_ENV = "TT_TOTALSEG_TILE_IO"
TILE_IO = ("device", "host")


def tile_io() -> str:
    """$TT_TOTALSEG_TILE_IO: `device` (default; the engine's tile_io: channel padding and layout on the device, only
    the real channels read back) or `host` (padded and permuted on the host; traced when $TT_TOTALSEG_TRACE=1)."""
    v = (os.environ.get(TILE_IO_ENV) or "device").strip().lower()
    if v not in TILE_IO:
        raise ValueError(f"{TILE_IO_ENV}={v!r}; expected one of {TILE_IO}")
    return v


class TtUNet(_engine.TtUNet):
    TRACE_ENV = "TT_TOTALSEG_TRACE"
    FUSED_NORM_ENV = FUSED_NORM_ENV

    def tile_forward(self, x, io: str):
        """One tile, host fp32 in and out, through `io` (tile_io()). 2D networks always take the host path."""
        if io == "device" and self.spec.ndim == 3:
            return _tile_io.forward(self, x)
        return self(x)
