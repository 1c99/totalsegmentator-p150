"""cpu_fp32 Python API on the shipped sample: matches the stored reference, and /predict returns what model() returns."""
import base64
import json
from pathlib import Path

import numpy as np
import torch
import pytest

from tt_totalseg import config
from tt_totalseg.api import InputError, TotalSegmentator, load_image, serve_refusal
from tt_totalseg.variants.registry import load_registry

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
SAMPLE = SAMPLES / "totalseg_s0802_ct_3mm.nii.gz"
REF = json.loads((SAMPLES / "totalseg_s0802_ct_3mm.reference.json").read_text())
needs_weights = pytest.mark.skipif(not (config.WEIGHTS_DIR / config.TOTAL_FAST.model_subdir).is_dir(),
                                   reason="task 297 weights not on disk")


@pytest.fixture(scope="module")
def model():
    with TotalSegmentator.from_pretrained(backend="cpu_fp32", weights_dir=config.WEIGHTS_DIR, warmup=False) as m:
        yield m


@needs_weights
def test_sample_matches_reference(model):
    d = model(SAMPLE).to_dict(include_segmentation=False)
    assert d["label_image_sha256"] == REF["label_image_sha256"]
    assert d["voxel_counts"] == REF["voxel_counts"] and d["shape"] == REF["output_shape"]
    assert np.allclose(d["affine"], REF["output_affine"], atol=1e-6)
    assert d["parts"][0]["checkpoint_sha256"] == [config.TOTAL_FAST.checkpoint_sha256]


@needs_weights
def test_predict_equals_model_call(model, monkeypatch):
    pytest.importorskip("fastapi")
    monkeypatch.setattr(model, "close", lambda: None)
    from fastapi.testclient import TestClient
    from tt_totalseg.server.app import create_app
    direct = model(SAMPLE.read_bytes()).to_dict()
    with TestClient(create_app(model_factory=lambda cfg: model)) as c:
        r = c.post("/predict", json={"image": {"format": "nifti", "data": base64.b64encode(SAMPLE.read_bytes()).decode()}})
    served = r.json()
    timing_direct, timing_served = direct.pop("timing_ms"), served.pop("timing_ms")
    assert served == direct
    assert {"decode", "model_call", "total"} <= set(timing_served) and set(timing_direct) <= set(timing_served)


def test_refusals():
    reg = load_registry()
    assert serve_refusal(reg, "total/fast") is None and serve_refusal(reg, "total_v3/fast:small") is None
    assert "crop cascade" in serve_refusal(reg, "lung_vessels")
    assert "post-processing" in serve_refusal(reg, "vertebrae_pp")
    assert "commercial" in serve_refusal(reg, "heartchambers_highres")
    assert "unknown variant" in serve_refusal(reg, "nope")


def test_bad_images():
    with pytest.raises(InputError):
        load_image(b"definitely not a nifti")
    with pytest.raises(InputError, match="3D"):
        load_image((np.zeros((4, 4)), np.eye(4)))


def test_backend_and_profile_validated():
    with pytest.raises(ValueError, match="backend"):
        TotalSegmentator.from_pretrained(backend="gpu")
    with pytest.raises(ValueError, match="profile"):
        TotalSegmentator.from_pretrained(backend="cpu_fp32", profile="turbo")


@needs_weights
def test_nan_network_output_is_a_500_naming_it(model, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from tt_totalseg.server.app import create_app
    monkeypatch.setattr(model, "close", lambda: None)
    rt = model._runtime("total/fast")[0]
    monkeypatch.setattr(rt, "forwards", [lambda x: torch.full((1, rt.num_classes, *x.shape[2:]), float("nan"))])
    with TestClient(create_app(model_factory=lambda cfg: model)) as c:
        r = c.post("/predict", json={"image": {"format": "nifti", "data": base64.b64encode(SAMPLE.read_bytes()).decode()},
                                     "return_segmentation": False})
    assert r.status_code == 500 and "not finite" in r.json()["detail"], (r.status_code, r.text[:300])
