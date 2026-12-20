"""Print the compute grid ttsim (or a card) reports and the fused-norm split of the task-297 bottleneck."""
import json

from tt_totalseg.tt import close_device, open_device
from tt_totalseg._vendor.tt_med_common.norm_split import split_rows

dev = open_device(0)
g = dev.compute_with_storage_grid_size()
n = g.x * g.y
parts = split_rows(13, 10, n)
print(json.dumps({"grid": [g.x, g.y], "cores": n, "bottleneck_7x7x8_c320": {
    "rt": 13, "ct": 10, "parts_per_column": len(parts), "cores_used": 10 * len(parts)}}))
close_device()
