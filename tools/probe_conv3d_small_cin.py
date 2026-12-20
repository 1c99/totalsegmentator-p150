"""What conv3d accepts for C_in below 32, unpadded: C_in in {8, 16} x alignment in {8, 16, 32}, 3x3x3 conv on
an 8x8x8 input to 32 channels. Prints one line per case: ok + PCC vs torch, or the error's first line.

  tools/vm_run.sh python ../tools/probe_conv3d_small_cin.py
"""
import torch
import torch.nn.functional as F
import ttnn

from tt_totalseg.tt import open_device
from tt_totalseg._vendor.tt_med_common.unet.compare import metrics


def case(device, cin: int, align: int):
    torch.manual_seed(0)
    x = torch.randn(1, cin, 8, 8, 8)
    w = torch.randn(32, cin, 3, 3, 3) * 0.1
    ref = F.conv3d(x, w, padding=1)
    tx = ttnn.from_torch(x.permute(0, 2, 3, 4, 1).contiguous(), device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    tw = ttnn.experimental.prepare_conv3d_weights(weight_tensor=ttnn.from_torch(w, dtype=ttnn.bfloat16), groups=1,
                                                  C_in_block=cin, alignment=align, device=device)
    cfg = ttnn.Conv3dConfig(weights_dtype=ttnn.bfloat16, output_layout=ttnn.ROW_MAJOR_LAYOUT, T_out_block=1, H_out_block=8,
                            W_out_block=8, C_in_block=cin, C_out_block=32,
                            compute_with_storage_grid_size=device.compute_with_storage_grid_size())
    y = ttnn.experimental.conv3d(input_tensor=tx, weight_tensor=tw, device=device, dtype=ttnn.bfloat16, output_channels=32,
                                 kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), config=cfg,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)
    got = ttnn.to_torch(y).float().permute(0, 4, 1, 2, 3)
    return metrics(got, ref)


def main():
    device = open_device()
    for cin in (8, 16):
        for align in (8, 16, 32):
            try:
                m = case(device, cin, align)
                print(f"cin {cin} alignment {align}: ok pcc {m['pcc']:.6f} nrmse {m['nrmse']:.4f}", flush=True)
            except Exception as e:
                print(f"cin {cin} alignment {align}: FAIL {str(e).strip().splitlines()[0][:300]}", flush=True)


if __name__ == "__main__":
    main()
