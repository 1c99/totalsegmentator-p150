# TotalSegmentator on Tenstorrent p150a: performance

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`).
Each cell is read from the evidence file named under its table.

Variant `total/fast` on the shipped sample CT (CT s0802 resampled to 3 mm) unless stated. Warm: the model is
loaded, the device programs are built and one call has run. Untraced unless stated. The evidence records the
median, min and max of each row; it does not record a p90.

## One tile, fused InstanceNorm kernel (the default)

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Network forward on the device (p50, N=10) | 129.8 | 131.5 | ms |
| Network forward on the device (max, N=10) | 130.0 | 131.7 | ms |
| Tile call with upload and fp32 logits read-back, `net(x)` (p50, N=10) | 578.2 | 589.6 | ms |
| Logits read-back and fp32 conversion alone (p50, N=10) | 450.5 | 439.0 | ms |

Source: [`speed/warm_total_fast_accurate_fused1.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/warm_total_fast_accurate_fused1.json), [`speed/warm_total_fast_fast_fused1.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/warm_total_fast_fast_fused1.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/totalsegmentator-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Whole call on the sample CT

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Python `model(sample CT)`, fused kernel (p50, N=10) | 958.8 | 947.9 | ms |
| Python `model(sample CT)`, fused kernel (max, N=10) | 974.6 | 970.7 | ms |
| Served `POST /predict`, fused kernel, client wall (p50, N=10) | 977.7 | 983.1 | ms |
| Served `POST /predict`, fused kernel, client wall (max, N=10) | 981.6 | 992.1 | ms |

Source: [`speed/served_accurate_fused1.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/served_accurate_fused1.json), [`speed/served_fast_fused1.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/served_fast_fused1.json), [`speed/warm_total_fast_accurate_fused1.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/warm_total_fast_accurate_fused1.json), [`speed/warm_total_fast_fast_fused1.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/warm_total_fast_fast_fused1.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/totalsegmentator-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Composite InstanceNorm (`TT_TOTALSEG_FUSED_NORM=0`), for comparison

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Network forward on the device, one tile (p50, N=10) | 150.8 | 199.4 | ms |
| Python `model(sample CT)` (p50, N=10) | 973.6 | 1012.2 | ms |
| Served `POST /predict`, client wall (p50, N=10) | 984.5 | 1037.4 | ms |

Source: [`speed/served_accurate_fused0.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/served_accurate_fused0.json), [`speed/served_fast_fused0.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/served_fast_fused0.json), [`speed/warm_total_fast_accurate_fused0.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/warm_total_fast_accurate_fused0.json), [`speed/warm_total_fast_fast_fused0.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/warm_total_fast_fast_fused0.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/totalsegmentator-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## 12-tile volume (`trunk_cavities`, CT s0802)

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| `model()`, fused kernel, untraced (p50, N=3) | 4906.2 | 4946.9 | ms |
| `model()`, fused kernel, traced (p50, N=3) | 4996.4 | 5035.7 | ms |
| `model()`, composite norm, untraced (p50, N=3) | 5260.4 | 6010.7 | ms |

Source: [`speed/warm_trunk_cavities_accurate_fused0.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/warm_trunk_cavities_accurate_fused0.json), [`speed/warm_trunk_cavities_accurate_fused1.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/warm_trunk_cavities_accurate_fused1.json), [`speed/warm_trunk_cavities_fast_fused0.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/warm_trunk_cavities_fast_fused0.json), [`speed/warm_trunk_cavities_fast_fused1.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/warm_trunk_cavities_fast_fused1.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/totalsegmentator-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Notes

- `tools/p150_warm_bench.py` wrote the `warm_*.json` files and `tools/p150_served_bench.py` the `served_*.json` files.
- Both profiles keep bf16 activations and bf16 conv3d weights with fp32 accumulation; `fast` runs HiFi2 matmuls, `accurate` HiFi4. InstanceNorm runs as one custom kernel with fp32 statistics in both profiles (scale and shift held in bf16 on `fast`, fp32 on `accurate`). The table lives in `code/tt_totalseg/tt/profiles.py`.
- Trace replay is opt-in. Traced and untraced runs gave equal tile logits and label maps.
