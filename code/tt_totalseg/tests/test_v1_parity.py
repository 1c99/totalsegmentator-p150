"""nnU-Net v1 takes the argmax first and resamples the label map; this package resamples probabilities and takes the
argmax after. The two agree only when the v1 plan neither transposes nor resamples. These tests pin that condition."""
import dataclasses

import numpy as np
import pytest

from tt_totalseg.host.variant_pipeline import PartRuntime, segment_variant, v1_plans_and_dataset
from tt_totalseg.variants.registry import load_registry


@pytest.fixture(scope="module")
def reg():
    return load_registry()


def _plans_pkl(spacing, transpose):
    ip = {"mean": 0.0, "sd": 1.0, "median": 0.0, "mn": -1.0, "mx": 1.0, "percentile_00_5": -1.0, "percentile_99_5": 1.0}
    return {"plans_per_stage": {0: {"current_spacing": np.array(spacing), "median_patient_size_in_voxels": [100, 100, 100],
                                    "batch_size": 2}},
            "dataset_properties": {"intensityproperties": {0: ip}}, "normalization_schemes": {0: "CT"},
            "transpose_forward": transpose, "transpose_backward": transpose}


def test_every_served_v1_variant_resamples_to_its_plan_spacing(reg):
    v1 = [v for v in reg.variants.values() if any(p.is_v1 for p in v.parts)]
    assert v1
    for v in v1:
        for p in v.parts:
            assert v.resample_mm_xyz == tuple(reversed(p.spacing_zyx)), (v.name, p.key)


@pytest.mark.parametrize("spacing,transpose", [((3.0, 3.0, 3.0), [2, 1, 0]), ((1.5, 1.5, 1.5), [0, 1, 2])])
def test_a_v1_plan_that_transposes_or_resamples_is_refused(reg, spacing, transpose):
    part = reg.variant("total_v1/fast").parts[0]
    with pytest.raises(NotImplementedError, match="nnU-Net v1"):
        v1_plans_and_dataset(part, _plans_pkl(spacing, transpose))


def test_a_v1_part_under_a_different_resample_spacing_is_refused_before_any_work(reg):
    v = reg.variant("total_v1/fast")
    moved = dataclasses.replace(v, resample_mm_xyz=(1.5, 1.5, 1.5))
    rts = [PartRuntime(p, None, None, {}, [], True) for p in v.parts]
    with pytest.raises(NotImplementedError, match="nnU-Net v1"):
        segment_variant(None, moved, rts)
