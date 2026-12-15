"""Why cpu_bf16 is emulated: native bfloat16 conv3d on this CPU build falls off the fast path."""
import time

import torch

torch.set_num_threads(8)
x, w = torch.randn(1, 32, 56, 56, 64), torch.randn(32, 32, 3, 3, 3)
for dt in (torch.float32, torch.bfloat16):
    runs = []
    for _ in range(2):
        t = time.perf_counter()
        torch.nn.functional.conv3d(x.to(dt), w.to(dt), padding=1)
        runs.append(time.perf_counter() - t)
    print(f"conv3d 32->32 k3 @56x56x64 {dt}: {[round(r, 3) for r in runs]} s, torch {torch.__version__}")
