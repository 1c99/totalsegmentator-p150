"""InstanceNorm (affine) + LeakyReLU on channels-last [1,D,H,W,C] on ttsim: moments composite vs group_norm.
argv: D H W C"""
import json
import sys
import time
import torch
import torch.nn.functional as F
import ttnn

def pcc(a, b):
    a = a.double().flatten(); b = b.double().flatten(); a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))

D, H, W, C = map(int, sys.argv[1:5])
dev = ttnn.open_device(device_id=0, l1_small_size=32768, dispatch_core_config=ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH))
torch.manual_seed(0)
x = (torch.randn(1, D, H, W, C) * 3 + torch.linspace(-2, 5, C)).bfloat16().float()
g = torch.rand(C) + 0.5; b = torch.randn(C)
ref = F.leaky_relu(F.instance_norm(x.permute(0, 4, 1, 2, 3), weight=g, bias=b, eps=1e-5), 0.01).permute(0, 2, 3, 4, 1)
kc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
R = D * H * W
tx = ttnn.from_torch(x, device=dev, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
tg = ttnn.from_torch(g.reshape(1, 1, 1, C), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
tbeta = ttnn.from_torch(b.reshape(1, 1, 1, C), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

def moments(tx, stat_dtype):
    t = ttnn.to_layout(ttnn.reshape(tx, (1, 1, R, C)), ttnn.TILE_LAYOUT)
    t = ttnn.typecast(t, stat_dtype) if stat_dtype != ttnn.bfloat16 else t
    mean = ttnn.mean(t, dim=-2, keepdim=True, compute_kernel_config=kc)
    xc = ttnn.subtract(t, mean)
    var = ttnn.mean(ttnn.multiply(xc, xc), dim=-2, keepdim=True, compute_kernel_config=kc)
    rstd = ttnn.rsqrt(ttnn.add(var, 1e-5))
    scale = ttnn.multiply(rstd, tg if stat_dtype == ttnn.float32 else ttnn.typecast(tg, stat_dtype))
    shift = ttnn.subtract(tbeta if stat_dtype == ttnn.float32 else ttnn.typecast(tbeta, stat_dtype), ttnn.multiply(mean, scale))
    y = ttnn.add(ttnn.multiply(t, scale), shift)
    y = ttnn.leaky_relu(y, negative_slope=0.01)
    y = ttnn.typecast(y, ttnn.bfloat16) if stat_dtype != ttnn.bfloat16 else y
    return ttnn.reshape(ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT), (1, D, H, W, C))

res = {}
for name, fn in [("moments_fp32", lambda: moments(tx, ttnn.float32)), ("moments_bf16", lambda: moments(tx, ttnn.bfloat16))]:
    try:
        ts = []
        for _ in range(2):
            t0 = time.perf_counter(); y = fn(); yt = ttnn.to_torch(y).float(); ts.append(time.perf_counter() - t0)
        res[name] = {"pcc": round(pcc(yt, ref), 7), "max_abs": float((yt - ref).abs().max()), "sim_s": [round(t, 2) for t in ts]}
    except Exception as e:
        res[name] = {"err": str(e).splitlines()[0][:300]}
    print(name, json.dumps(res[name]), flush=True)
ttnn.close_device(dev)
