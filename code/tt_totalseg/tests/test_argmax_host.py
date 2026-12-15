"""host/variant_pipeline.py label export: the class argmax runs on torch threads and returns what nnU-Net's numpy
argmax returns (first maximum on ties), for the fp16 logits the sliding window blends and the fp32 a resample makes."""
import numpy as np
import pytest
import torch

from tt_totalseg.host.variant_pipeline import argmax_classes


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_argmax_equals_numpy_with_ties(dtype):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(118, 17, 9, 23)).round(1).astype(dtype)
    x[7] = x[3]
    x[:, :2] = 0
    got = argmax_classes(x)
    assert got.dtype == np.int64 and np.array_equal(got, x.argmax(0))
    assert np.array_equal(argmax_classes(torch.from_numpy(x)), x.argmax(0))
