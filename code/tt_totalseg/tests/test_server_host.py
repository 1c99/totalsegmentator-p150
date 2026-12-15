"""The HTTP contract with a stub model: routes, error codes, /v1/models, startup failure. No device, no weights."""
import base64

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tt_totalseg.api import InputError, SegmentationOutput  # noqa: E402
from tt_totalseg.server.app import create_app, parse_mesh_shape  # noqa: E402


class StubModel:
    backend, profile = "cpu_fp32", None
    info = {"variant": "total/fast", "variants": ["total/fast"], "precision": "stub"}
    device_info = {"backend": "cpu_fp32", "device": "cpu"}
    closed = False

    def __init__(self, cfg=None):
        self.calls = []

    def prepare(self, raw, variant=None):
        if raw == b"hostile header":
            raise InputError("the image has 10^12 voxels after resampling")
        return raw

    def __call__(self, raw, variant=None):
        self.calls.append((raw, variant))
        if variant == "bad":
            raise InputError("unknown variant 'bad'")
        if variant == "boom":
            raise RuntimeError("device fell over")
        labels = np.zeros((4, 3, 2), np.uint8)
        labels[1, 1, 1] = 5
        return SegmentationOutput(variant or "total/fast", labels, np.eye(4), {5: "liver"}, [], {}, "cpu_fp32", None,
                                  {"call": 1.0})

    def close(self):
        StubModel.closed = True


def _client(factory=StubModel):
    return TestClient(create_app(model_factory=factory))


def _req(**kw):
    return {"image": {"format": "nifti", "data": base64.b64encode(b"nifti bytes").decode()}, **kw}


def test_routes_and_predict():
    with _client() as c:
        assert c.get("/").json()["routes"] == ["/health", "/v1/health", "/info", "/v1/models", "/predict"]
        h = c.get("/health").json()
        assert h["status"] == "ok" and h["backend"] == "cpu_fp32" and c.get("/v1/health").json() == h
        info = c.get("/info").json()
        assert info["backend"] == "cpu_fp32" and info["variants"] == ["total/fast"]
        assert info["source"]["repo"] == "1c99/totalsegmentator-p150"
        m = c.get("/v1/models").json()
        assert m["object"] == "list" and m["data"][0]["owned_by"] == "1c99"
        r = c.post("/predict", json=_req(variant="total_v3/fast"))
        assert r.status_code == 200
        body = r.json()
        assert body["variant"] == "total_v3/fast" and body["voxel_counts"] == {"liver": 1}
        assert {"decode", "lock_wait", "model_call", "total"} <= set(body["timing_ms"])
        assert "segmentation" in body
        assert "segmentation" not in c.post("/predict", json=_req(return_segmentation=False)).json()
    assert StubModel.closed


@pytest.mark.parametrize("body,code", [
    ({"image": {"format": "nifti", "data": "not base64!"}}, 400),
    ({"image": {"format": "nifti", "data": ""}}, 400),
    (_req(variant="bad"), 400),
    (_req(variant="boom"), 500),
    (_req(unknown_field=1), 422),
    ({"image": {"format": "dicom", "data": "AA=="}}, 422),
])
def test_errors(body, code):
    with _client() as c:
        assert c.post("/predict", json=body).status_code == code


def test_startup_failure_raises_no_fallback():
    def broken(cfg):
        raise RuntimeError("no device")
    with pytest.raises(RuntimeError, match="no device"):
        with _client(broken):
            pass


def test_multichip_mesh_refused(monkeypatch):
    monkeypatch.setenv("TT_MESH_SHAPE", "1x2")
    with pytest.raises(RuntimeError, match="multi-chip"):
        with _client():
            pass


def test_parse_mesh_shape():
    assert parse_mesh_shape("1x1") == parse_mesh_shape("(1, 1)") == parse_mesh_shape("1,1") == parse_mesh_shape(None) == (1, 1)
    with pytest.raises(RuntimeError):
        parse_mesh_shape("one")


@pytest.mark.parametrize("backend, profile, shown", [("cpu_fp32", "accurate", None), ("tt", "fast", "fast")])
def test_info_profile_only_for_tt(backend, profile, shown):
    stub = type("S", (StubModel,), {"backend": backend, "profile": profile})
    with _client(stub) as c:
        assert c.get("/info").json()["profile"] == shown
        assert c.get("/health").json()["profile"] == shown


def test_smoke_wait_stops_when_server_exits():
    import subprocess
    import time

    from tt_totalseg.server.smoke_test import wait_ready

    p = subprocess.Popen(["true"])
    p.wait()
    t0 = time.monotonic()
    out = wait_ready("http://127.0.0.1:9", 600, pid=p.pid)
    assert out["status"] == "exited" and time.monotonic() - t0 < 5


def test_input_is_refused_without_waiting_for_the_device_lock():
    import threading
    app = create_app(model_factory=StubModel)
    with TestClient(app) as c:
        app.state.ts.lock.acquire()
        try:
            done = {}
            t = threading.Thread(target=lambda: done.update(r=c.post("/predict", json={
                "image": {"format": "nifti", "data": base64.b64encode(b"hostile header").decode()}})))
            t.start()
            t.join(5)
            assert "r" in done, "a request that fails validation waited for the device lock"
            assert done["r"].status_code == 400 and "voxels" in done["r"].json()["detail"]
        finally:
            app.state.ts.lock.release()
            t.join(5)


@pytest.mark.parametrize("chunked", [False, True])
def test_body_over_the_limit_is_413_before_parsing(monkeypatch, chunked):
    monkeypatch.setenv("TOTALSEG_MAX_BODY_MB", "0.01")
    body = ('{"image": {"format": "nifti", "data": "' + "A" * 40_000 + '"}}').encode()
    content = iter([body[i:i + 4096] for i in range(0, len(body), 4096)]) if chunked else body
    with _client() as c:
        r = c.post("/predict", content=content, headers={"content-type": "application/json"})
    assert r.status_code == 413, r.text


def test_health_answers_while_every_worker_thread_waits_on_the_device(monkeypatch):
    import threading
    import time

    monkeypatch.setenv("TOTALSEG_MAX_QUEUE", "100")     # more admitted requests than worker threads
    release = threading.Event()

    class Busy(StubModel):
        def __call__(self, raw, variant=None):
            release.wait(20)
            return super().__call__(raw, variant)

    app = create_app(model_factory=Busy)
    with TestClient(app) as c:
        threads = [threading.Thread(target=lambda: c.post("/predict", json=_req())) for _ in range(45)]
        for t in threads:
            t.start()
        try:
            time.sleep(1.0)
            out = {}
            h = threading.Thread(target=lambda: out.update(r=c.get("/health"), i=c.get("/info")))
            t0 = time.monotonic()
            h.start()
            h.join(5)
            assert "i" in out, "/health and /info starve behind requests blocked on the device"
            assert out["r"].status_code == 200 and time.monotonic() - t0 < 5
        finally:
            release.set()
            for t in threads:
                t.join(30)


def test_predict_beyond_the_queue_bound_is_503_with_retry_after(monkeypatch):
    import threading
    import time

    monkeypatch.setenv("TOTALSEG_MAX_QUEUE", "3")
    release, prepared = threading.Event(), []

    class Busy(StubModel):
        def prepare(self, raw, variant=None):
            prepared.append(raw)
            return super().prepare(raw, variant)

        def __call__(self, raw, variant=None):
            release.wait(20)
            return super().__call__(raw, variant)

    with _client(Busy) as c:
        codes = []
        threads = [threading.Thread(target=lambda: codes.append(c.post("/predict", json=_req()).status_code))
                   for _ in range(3)]
        for t in threads:
            t.start()
        try:
            deadline = time.monotonic() + 10
            while len(prepared) < 3 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(prepared) == 3, "the admitted requests never reached prepare()"
            extra = c.post("/predict", json=_req())
            assert extra.status_code == 503, extra.text
            assert int(extra.headers["retry-after"]) > 0
            assert len(prepared) == 3, "a refused request decoded its image"
        finally:
            release.set()
            for t in threads:
                t.join(30)
        assert codes == [200, 200, 200]
        assert c.post("/predict", json=_req()).status_code == 200


def test_a_failed_predict_frees_its_queue_slot(monkeypatch):
    monkeypatch.setenv("TOTALSEG_MAX_QUEUE", "1")
    with _client() as c:
        for body, code in [(_req(variant="bad"), 400), (_req(variant="boom"), 500), (_req(unknown_field=1), 422)]:
            assert c.post("/predict", json=body).status_code == code
        assert c.post("/predict", json=_req()).status_code == 200


def test_smoke_predict_timeout_is_configurable(monkeypatch):
    """One accurate tile on the simulator outlasts the default 7200 s; --timeout sets the /predict wait."""
    from tt_totalseg.server import smoke_test
    seen = {}

    def fake_http(method, url, body=None, timeout=7200.0):
        seen.setdefault(url.rsplit("/", 1)[-1], []).append(timeout)
        return (200, {"backend": "tt", "profile": "accurate", "data": [1]}) if method == "GET" else (400, {})

    monkeypatch.setattr(smoke_test, "http", fake_http)
    monkeypatch.setattr(smoke_test, "wait_ready", lambda *a, **k: {"status": "ok"})
    smoke_test.main(["--timeout", "30000", "--profile", "accurate"])
    assert seen["predict"][0] == 30000.0


def test_pixdim_sform_mismatch_is_a_400_before_the_device_lock():
    """The real input check (prepare_image) on a 95-byte NIfTI whose sform spacing (200 mm) is not its pixdim (1 mm)."""
    import gzip
    import threading

    import nibabel as nib

    from tt_totalseg.api import prepare_image
    from tt_totalseg.variants.registry import load_registry
    variant = load_registry().variant("total/fast")

    class RealCheckModel(StubModel):
        def prepare(self, raw, variant_name=None, **kw):
            return prepare_image(raw, variant)

    aff = np.diag([200.0, 200.0, 200.0, 1.0])
    img = nib.Nifti1Image(np.zeros((16, 16, 16), np.int16), aff)
    img.header.set_qform(None, code=0)
    img.set_sform(aff, code=1)
    img.header["pixdim"][1:4] = 1.0
    raw = gzip.compress(img.to_bytes(), mtime=0)
    app = create_app(model_factory=RealCheckModel)
    with TestClient(app) as c:
        app.state.ts.lock.acquire()
        try:
            done = {}
            t = threading.Thread(target=lambda: done.update(r=c.post("/predict", json={
                "image": {"format": "nifti", "data": base64.b64encode(raw).decode()}})))
            t.start()
            t.join(10)
            assert "r" in done, "the mismatched-header request reached the device lock"
            assert done["r"].status_code == 400, done["r"].text
        finally:
            app.state.ts.lock.release()
            t.join(10)
