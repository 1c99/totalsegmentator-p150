"""Sim wall time of conv3d vs T/H/W/C blocking at one shape. argv: N C D H W Cout stride"""
import json
import sys
import time
import torch
import torch.nn.functional as F
import ttnn

def pcc(a, b):
    a = a.double().flatten(); b = b.double().flatten(); a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))

N, C, D, H, W, Co, st = map(int, sys.argv[1:8])
blocks = [tuple(map(int, b.split(","))) for b in sys.argv[8:]] or [(1, 1, 1, 0, 0)]
dev = ttnn.open_device(device_id=0, l1_small_size=32768, dispatch_core_config=ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH))
grid = dev.compute_with_storage_grid_size()
torch.manual_seed(0)
x = torch.randn(N, C, D, H, W); w = torch.randn(Co, C, 3, 3, 3) * 0.05; b = torch.randn(Co) * 0.1
ref = F.conv3d(x, w, b, stride=st, padding=1)
tx = ttnn.from_torch(x.permute(0, 2, 3, 4, 1).contiguous(), device=dev, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
tb = ttnn.from_torch(b.reshape(1, -1), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
kc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
flop = 2 * ref.numel() * C * 27
for T_b, H_b, W_b, cin_b, cout_b in blocks:
    try:
        cfg = ttnn.Conv3dConfig(weights_dtype=ttnn.bfloat16, output_layout=ttnn.ROW_MAJOR_LAYOUT, T_out_block=T_b, H_out_block=H_b, W_out_block=W_b,
                                C_in_block=cin_b, C_out_block=cout_b, compute_with_storage_grid_size=grid)
        tw = ttnn.experimental.prepare_conv3d_weights(weight_tensor=ttnn.from_torch(w, dtype=ttnn.bfloat16), groups=1, C_in_block=cin_b, alignment=32, device=dev)
        ts = []
        for _ in range(2):
            t0 = time.perf_counter()
            y = ttnn.experimental.conv3d(input_tensor=tx, weight_tensor=tw, device=dev, bias_tensor=tb, dtype=ttnn.bfloat16, output_channels=Co,
                                         kernel_size=(3, 3, 3), stride=(st,) * 3, padding=(1, 1, 1), config=cfg, compute_kernel_config=kc)
            ttnn.synchronize_device(dev)
            ts.append(time.perf_counter() - t0)
        yt = ttnn.to_torch(y).float().permute(0, 4, 1, 2, 3)
        r = {"block": [T_b, H_b, W_b, cin_b, cout_b], "pcc": round(pcc(yt, ref), 6), "sim_s": [round(t, 2) for t in ts], "sim_MFLOPs_warm": round(flop / ts[1] / 1e6, 1)}
        ttnn.deallocate(y)
    except Exception as e:
        r = {"block": [T_b, H_b, W_b, cin_b, cout_b], "err": str(e).splitlines()[0][:300]}
    print(json.dumps(r), flush=True)
ttnn.close_device(dev)
