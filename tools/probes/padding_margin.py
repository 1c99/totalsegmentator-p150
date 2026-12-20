"""Per-stage ratio of the padded-vs-fp32 error to the test tolerance on the F4 reduced tile (ratio < 1 passes)."""
import torch
from tt_totalseg.reference.model import forward_with_stages
from tt_totalseg.tests.test_family_pcc_device import concat_packed_as_one_segment, load_family, reference_and_input
from tt_totalseg._vendor.tt_med_common.unet.arch import load_torch, pad_channels

print("torch", torch.__version__)
fam, block, sd = load_family("F4")
net = load_torch(block, sd)
x, ref = reference_and_input(fam, "reduced", net)
for label, ctx in (("engine layout", None), ("neg-control layout", concat_packed_as_one_segment)):
    if ctx:
        with ctx():
            wide = pad_channels(net)
    else:
        wide = pad_channels(net)
    got = forward_with_stages(wide, x)
    print(label)
    for name, r in ref.items():
        g = got[name][:, :r.shape[1]]
        tol = 1e-6 * float(r.abs().max()) + 1e-5 * r.abs()
        print(f"  {name:8s} max_abs {float((g - r).abs().max()):.3e} ref_max {float(r.abs().max()):.1f} "
              f"max_err/tol {float(((g - r).abs() / tol).max()):.3f} padded_nonzero {int(torch.count_nonzero(got[name][:, r.shape[1]:]))}")
