"""Probe ttnn.experimental.conv3d constraints on ttsim: stride, kernel shapes, Cin alignment, dtype."""
import json
import sys
import time
import torch
import torch.nn.functional as F
import ttnn

def pcc(a, b):
    a = a.double().flatten(); b = b.double().flatten(); a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))

dev = ttnn.open_device(device_id=0, l1_small_size=32768, dispatch_core_config=ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH))
grid = dev.compute_with_storage_grid_size()
print("grid", grid.x, grid.y, flush=True)
cases = [
    # name, N,C,D,H,W, Cout, k, s, p, dtype
    ("s1_32_32", 1, 32, 8, 8, 8, 32, (3,3,3), (1,1,1), (1,1,1), "bf16"),
    ("s2_32_64", 1, 32, 8, 8, 8, 64, (3,3,3), (2,2,2), (1,1,1), "bf16"),
    ("cin1_pad32", 1, 1, 8, 8, 8, 32, (3,3,3), (1,1,1), (1,1,1), "bf16"),
    ("k133_2d", 1, 32, 1, 16, 16, 32, (1,3,3), (1,1,1), (0,1,1), "bf16"),
    ("k2s2_avgproj", 1, 32, 8, 8, 8, 64, (2,2,2), (2,2,2), (0,0,0), "bf16"),
    ("k1_head", 1, 32, 8, 8, 8, 118, (1,1,1), (1,1,1), (0,0,0), "bf16"),
    ("s1_32_32_fp32", 1, 32, 8, 8, 8, 32, (3,3,3), (1,1,1), (1,1,1), "fp32"),
    ("s1_320_320", 1, 320, 4, 4, 4, 320, (3,3,3), (1,1,1), (1,1,1), "bf16"),
    ("s1_64_32_cat", 1, 64, 8, 8, 8, 32, (3,3,3), (1,1,1), (1,1,1), "bf16"),
]
only = sys.argv[1:] 
res = {}
for name, N, C, D, H, W, Co, k, s, p, dt in cases:
    if only and name not in only: continue
    torch.manual_seed(0)
    x = torch.randn(N, C, D, H, W); w = torch.randn(Co, C, *k) * 0.1; b = torch.randn(Co) * 0.1
    ref = F.conv3d(x, w, b, stride=s, padding=p)
    dtype = ttnn.bfloat16 if dt == "bf16" else ttnn.float32
    Cp = -(-C // 32) * 32
    xt = F.pad(x.permute(0, 2, 3, 4, 1), (0, Cp - C))
    wp = F.pad(w, (0,0,0,0,0,0,0,Cp - C))
    try:
        cfg = ttnn.Conv3dConfig(weights_dtype=dtype, output_layout=ttnn.ROW_MAJOR_LAYOUT, C_in_block=0, C_out_block=0,
                                compute_with_storage_grid_size=grid)
        tx = ttnn.from_torch(xt, device=dev, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT)
        tw = ttnn.experimental.prepare_conv3d_weights(weight_tensor=ttnn.from_torch(wp, dtype=dtype), groups=1, C_in_block=0, alignment=32, device=dev)
        tb = ttnn.from_torch(b.reshape(1, -1), device=dev, dtype=dtype, layout=ttnn.TILE_LAYOUT)
        kc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4 if dt == "fp32" else ttnn.MathFidelity.HiFi2,
                                                    math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
        times = []
        for _ in range(2):
            t0 = time.perf_counter()
            y = ttnn.experimental.conv3d(input_tensor=tx, weight_tensor=tw, device=dev, bias_tensor=tb, dtype=dtype, output_channels=Co,
                                         kernel_size=k, stride=s, padding=p, config=cfg, compute_kernel_config=kc)
            yt = ttnn.to_torch(y).float()
            times.append(time.perf_counter() - t0)
        yt = yt.reshape(ref.shape[0], *ref.shape[2:], -1)[..., :Co].permute(0, 4, 1, 2, 3)
        res[name] = {"ok": True, "pcc": pcc(yt, ref), "max_abs": float((yt - ref).abs().max()), "ref_absmax": float(ref.abs().max()),
                     "out_shape_ttnn": list(y.shape), "sim_s_cold_warm": [round(t, 2) for t in times]}
    except Exception as e:
        res[name] = {"ok": False, "err": str(e).splitlines()[0][:400]}
    print(name, json.dumps(res[name]), flush=True)
ttnn.close_device(dev)
