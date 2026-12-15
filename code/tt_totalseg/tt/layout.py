"""Host layout conversions that need no device (ttnn-free, so host tests import them)."""
import torch


def ndhwc_to_ncdhw_fp32(t: torch.Tensor, channels: int, ndim: int = 3) -> torch.Tensor:
    """[N, D, H, W, C'] (bf16 from the device) -> contiguous fp32 [N, channels, D, H, W]; 2D nets drop D.
    One converting strided copy instead of an fp32 copy of all C' channels followed by a transposing copy."""
    src = t[..., :channels].permute(0, 4, 1, 2, 3)
    out = torch.empty(src.shape, dtype=torch.float32)
    out.copy_(src)
    return out[:, :, 0] if ndim == 2 else out


def ncdhw_to_ndhwc_bf16(x: torch.Tensor, channels: int) -> torch.Tensor:
    """[N, C, D, H, W] (or [N, C, H, W]) fp32 -> contiguous bf16 [N, D, H, W, channels], zero channels after C.
    One converting copy (round to nearest even, as ttnn.from_torch rounds fp32 to bf16) into a zeroed buffer."""
    if x.ndim == 4:
        x = x.unsqueeze(2)
    n, c, d, h, w = x.shape
    out = torch.zeros((n, d, h, w, channels), dtype=torch.bfloat16)
    out[..., :c].copy_(x.permute(0, 2, 3, 4, 1))
    return out
