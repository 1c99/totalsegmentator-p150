# patches

No tt-metal patches. The port runs on the pinned `v0.81.0-rc1` (`18b718f8cc9c9f15ecec754e28489d1dc915dd81`) without
changes. Every operation TTNN does not provide directly (transposed 3D convolution as a 1x1x1 conv plus a depth-to-space
permute, InstanceNorm3d, channel concat) is a TTNN composite in `code/tt_totalseg/tt/ops.py`.
