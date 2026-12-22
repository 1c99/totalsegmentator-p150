# TotalSegmentator on Tenstorrent p150a: performance

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`).
Each cell is read from the evidence file named under its table.

Variant `total/fast` on the shipped sample CT (CT s0802 resampled to 3 mm) unless stated. Warm: the model is
loaded, the device programs are built and one call has run. Untraced unless stated. The evidence records the
median, min and max of each row; it does not record a p90.

## conv3d output blocks from a p150a sweep (tt-med-common 0.4.1, 2026-12-19)

These blocks gave wrong output for `total_v1/fast` (task 256) in release 0.2.4; 0.2.5 fixes it (see `CHANGELOG.md`). Task 297, measured here, keeps the same blocks.

The engine picks each conv3d's output block (T x H x W voxels per matmul) from a sweep of every conv of task 297 on the p150a (`tools/conv3d_sweep.py` in tt-med-common) instead of a fixed 64-voxel block. Channel blocks, and so the reduction order, are unchanged; the sha256 of every device output of both profiles of task 297 is unchanged on the p150a (recorded on the change before its commit; the records are not in this release). Device tile I/O. CPU jobs of other sessions ran beside these runs (`speed/conv3d_blocks/card_run.log`), so the host-bound times move by more than the device saving between runs; the device rows are the comparison.

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Network forward on the device, 64-voxel blocks, A/B run (p50, N=10) | 129.8 | 131.5 | ms |
| Network forward on the device, swept blocks, same A/B run (p50, N=10) | 100.2 | 102.4 | ms |
| Network forward on the device, committed tree (p50, N=10) | 100.3 | 102.6 | ms |
| Python `model(sample CT)`, committed tree (p50, N=10) | 869.1 | 840.2 | ms |
| Served `POST /predict`, client wall, committed tree (p50, N=10) | 916.2 | 855.6 | ms |

Source: [`speed/conv3d_blocks/ab/ts.new.accurate.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/ab/ts.new.accurate.json), [`speed/conv3d_blocks/ab/ts.new.fast.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/ab/ts.new.fast.json), [`speed/conv3d_blocks/ab/ts.old.accurate.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/ab/ts.old.accurate.json), [`speed/conv3d_blocks/ab/ts.old.fast.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/ab/ts.old.fast.json), [`speed/conv3d_blocks/served_accurate_fused1_tileio_device.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/served_accurate_fused1_tileio_device.json), [`speed/conv3d_blocks/served_fast_fused1_tileio_device.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/served_fast_fused1_tileio_device.json), [`speed/conv3d_blocks/warm_total_fast_accurate_fused1_tileio_device.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/warm_total_fast_accurate_fused1_tileio_device.json), [`speed/conv3d_blocks/warm_total_fast_fast_fused1_tileio_device.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/warm_total_fast_fast_fused1_tileio_device.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/totalsegmentator-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Tile I/O on the device (the default since 2026-12-19)

Each tile is uploaded at its real channel count and padded and permuted to the engine layout on the device, and the logits are permuted back on the device and only the real channels are read (`TT_TOTALSEG_TILE_IO=device`, the engine's `tile_io`; `host` keeps the old path). The logits and label maps equal the host path's bit for bit. Host path and device path ran back to back in one session, with 64-voxel conv3d blocks; CPU jobs of other sessions ran beside them (`speed/tile_io/card_run.log`), so the host-side times of both paths are above the 2026-12-10 ones below.

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Network forward on the device, host tile I/O (p50, N=10) | 129.8 | 131.6 | ms |
| Network forward on the device, device tile I/O (p50, N=10) | 130.0 | 131.7 | ms |
| Tile call with upload and fp32 logits read-back, host tile I/O (p50, N=10) | 673.6 | 701.6 | ms |
| Tile call with upload and fp32 logits read-back, device tile I/O (p50, N=10) | 420.5 | 370.8 | ms |
| Python `model(sample CT)`, host tile I/O (p50, N=10) | 1121.7 | 1212.8 | ms |
| Python `model(sample CT)`, device tile I/O (p50, N=10) | 845.0 | 874.8 | ms |
| Served `POST /predict`, client wall, host tile I/O (p50, N=10) | 1236.1 | 1191.2 | ms |
| Served `POST /predict`, client wall, device tile I/O (p50, N=10) | 897.4 | 922.8 | ms |

Source: [`speed/tile_io/served_accurate_fused1_tileio_device.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/tile_io/served_accurate_fused1_tileio_device.json), [`speed/tile_io/served_accurate_fused1_tileio_host.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/tile_io/served_accurate_fused1_tileio_host.json), [`speed/tile_io/served_fast_fused1_tileio_device.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/tile_io/served_fast_fused1_tileio_device.json), [`speed/tile_io/served_fast_fused1_tileio_host.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/tile_io/served_fast_fused1_tileio_host.json), [`speed/tile_io/warm_total_fast_accurate_fused1_tileio_device.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/tile_io/warm_total_fast_accurate_fused1_tileio_device.json), [`speed/tile_io/warm_total_fast_accurate_fused1_tileio_host.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/tile_io/warm_total_fast_accurate_fused1_tileio_host.json), [`speed/tile_io/warm_total_fast_fast_fused1_tileio_device.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/tile_io/warm_total_fast_fast_fused1_tileio_device.json), [`speed/tile_io/warm_total_fast_fast_fused1_tileio_host.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/tile_io/warm_total_fast_fast_fused1_tileio_host.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/totalsegmentator-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## One tile, fused InstanceNorm kernel, host tile I/O, 64-voxel blocks (2026-12-10)

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Network forward on the device (p50, N=10) | 129.8 | 131.5 | ms |
| Network forward on the device (max, N=10) | 130.0 | 131.7 | ms |
| Tile call with upload and fp32 logits read-back, `net(x)` (p50, N=10) | 578.2 | 589.6 | ms |
| Logits read-back and fp32 conversion alone (p50, N=10) | 450.5 | 439.0 | ms |

Source: [`speed/warm_total_fast_accurate_fused1.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/warm_total_fast_accurate_fused1.json), [`speed/warm_total_fast_fast_fused1.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/warm_total_fast_fast_fused1.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/totalsegmentator-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Whole call on the sample CT, host tile I/O, 64-voxel blocks (2026-12-10)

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
