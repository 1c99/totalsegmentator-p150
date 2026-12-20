"""tt_med_common.unet.layout (vendored): tile in (fp32 NCDHW -> bf16 NDHWC, channels zero-padded) and logits out (bf16 NDHWC -> fp32 NCDHW),
each one converting copy, equal to the permute-pad and float-slice-permute chains they replace."""
import pytest
import torch

import torch.nn.functional as F

from tt_totalseg._vendor.tt_med_common.unet.layout import ncdhw_to_ndhwc_bf16, ndhwc_to_ncdhw_fp32


@pytest.mark.parametrize("ndim, shape", [(3, (1, 5, 6, 7, 64)), (2, (1, 1, 6, 7, 32))])
def test_equals_the_float_slice_permute_chain(ndim, shape):
    t = torch.randn(shape).bfloat16()
    want = t.float()[..., :37 if shape[-1] == 64 else 5].permute(0, 4, 1, 2, 3).contiguous()
    if ndim == 2:
        want = want[:, :, 0]
    got = ndhwc_to_ncdhw_fp32(t, want.shape[1], ndim)
    assert got.dtype == torch.float32 and got.is_contiguous() and torch.equal(got, want)


@pytest.mark.parametrize("shape", [(1, 1, 5, 6, 7), (1, 3, 6, 7), (1, 32, 2, 3, 4)])
def test_tile_in_equals_permute_pad_then_bf16(shape):
    x = torch.randn(shape) * 300
    x.view(-1)[:3] = torch.tensor([0x3F808000, 0x3F818000, 0x7F7FFFFF], dtype=torch.int32).view(torch.float32)
    y = x.unsqueeze(2) if x.ndim == 4 else x
    want = F.pad(y.permute(0, 2, 3, 4, 1), (0, 32 - shape[1])).contiguous().bfloat16()
    got = ncdhw_to_ndhwc_bf16(x, 32)
    assert got.is_contiguous() and torch.equal(got.view(torch.int16), want.view(torch.int16))
