"""Row split of the fused InstanceNorm (tt_med_common/norm_split.py, vendored): pure Python, host only.

Pins how many cores each case uses and the per-part valid-row counts behind the root core's merge weights
w_k = n_k / R, which the device tests only check through the output."""
import pytest

from tt_totalseg._vendor.tt_med_common.norm_split import MAX_PARTS, part_rows, split_rows

GRID = 120  # 12 x 10: compute_with_storage_grid_size() on ttsim (eval/logs/sim/fused_norm/grid_probe.log)


def _tiles(rows):
    return -(-rows // 32)


def test_task297_bottleneck_fills_the_grid_not_one_core_per_column():
    rt, ct = _tiles(7 * 7 * 8), 320 // 32
    assert rt == 13
    assert len(split_rows(rt, ct, GRID)) == 12  # 120 cores on ttsim
    assert len(split_rows(rt, ct, 130)) == 13  # 130 cores on a grid of 130 or more (capped by rt = 13)
    assert len(split_rows(rt, ct, 200)) == 13


def test_stage0_is_capped_at_max_parts():
    rt = _tiles(112 * 112 * 128)
    assert len(split_rows(rt, 1, GRID)) == MAX_PARTS == 16
    assert len(split_rows(rt, 1, GRID, max_parts=1)) == 1


def test_r32_ten_columns_is_one_core_per_column():
    assert len(split_rows(1, 10, GRID)) == 1


@pytest.mark.parametrize("rows", [32, 105, 256, 392, 4096, 7 * 7 * 8 * 3 + 5, 112 * 112 * 128])
@pytest.mark.parametrize("ct", [1, 2, 10])
@pytest.mark.parametrize("max_parts", [None, 1, 3])
def test_parts_tile_the_rows_and_weights_sum_to_one(rows, ct, max_parts):
    rt = _tiles(rows)
    parts = split_rows(rt, ct, GRID, max_parts)
    assert [r0 for r0, _ in parts] == [sum(n for _, n in parts[:i]) for i in range(len(parts))]
    assert sum(n for _, n in parts) == rt and all(n >= 1 for _, n in parts)
    assert max(n for _, n in parts) - min(n for _, n in parts) <= 1
    nr = part_rows(parts, rt, rows)
    assert sum(nr) == rows
    assert nr[:-1] == [32 * n for _, n in parts[:-1]]
    assert nr[-1] == rows - 32 * (rt - parts[-1][1])
    assert abs(sum(n / rows for n in nr) - 1.0) < 1e-12


def test_last_part_counts_only_valid_rows_of_its_last_tile():
    # R = 392: 12 full tiles + 8 valid rows; 13 parts of one tile row each.
    nr = part_rows(split_rows(13, 2, GRID), 13, 392)
    assert nr == [32] * 12 + [8]
