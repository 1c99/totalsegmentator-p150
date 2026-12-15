"""Weight fetching as the server sees it: never under the device lock, never without a timeout. No device, no weights."""
import base64
import gzip
import json
import socket
import threading
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from tt_totalseg.api import TotalSegmentator, WeightStore
from tt_totalseg.variants.registry import REGISTRY_JSON, Registry


@pytest.fixture
def registry_data():
    return json.loads(REGISTRY_JSON.read_text())


def _small_ct() -> str:
    raw = nib.Nifti1Image(np.zeros((20, 20, 20), np.int16), np.diag([3.0, 3.0, 3.0, 1.0])).to_bytes()
    return base64.b64encode(gzip.compress(raw, mtime=0)).decode()


def test_a_cold_variant_downloads_without_holding_the_device_lock(registry_data, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from tt_totalseg.server.app import create_app

    store = WeightStore(None, cache_dir=tmp_path)
    model = TotalSegmentator(Registry(registry_data, store.root), store, "cpu_fp32", None, 0, "total/fast")
    downloading, release = threading.Event(), threading.Event()

    def stalled_fetch(part):
        downloading.set()
        release.wait(10)
        raise RuntimeError("download stalled")
    monkeypatch.setattr(store, "_fetch", stalled_fetch)

    app = create_app(model_factory=lambda cfg: model)
    with TestClient(app) as c:
        done = {}
        t = threading.Thread(target=lambda: done.update(r=c.post("/predict", json={
            "image": {"format": "nifti", "data": _small_ct()}, "variant": "total/fastest"})))
        t.start()
        try:
            assert downloading.wait(5), "the cold variant never started its download"
            got = app.state.ts.lock.acquire(timeout=1)
            assert got, "the device lock is held while weights download"
            app.state.ts.lock.release()
        finally:
            release.set()
            t.join(10)
    assert done["r"].status_code == 500 and "download stalled" in done["r"].json()["detail"]


@pytest.fixture
def stalling_server():
    """Sends response headers, then nothing: what a stalled release download looks like to the client."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    stop = threading.Event()

    def serve():
        conn, _ = srv.accept()
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000000\r\n\r\npartial")
        stop.wait(30)
        conn.close()
    threading.Thread(target=serve, daemon=True).start()
    yield f"http://127.0.0.1:{srv.getsockname()[1]}/brain_aneurysm.zip"
    stop.set()
    srv.close()


def test_the_upstream_release_download_times_out(registry_data, tmp_path, monkeypatch, stalling_server):
    monkeypatch.setenv("TOTALSEG_DOWNLOAD_TIMEOUT_S", "0.5")
    store = WeightStore(None, cache_dir=tmp_path)
    (part,) = Registry(registry_data, store.root).variant("brain_aneurysm").parts
    monkeypatch.setitem(part.raw["weights"], "url", stalling_server)
    out = {}

    def run():
        t0 = time.monotonic()
        try:
            store._fetch(part)
        except Exception as e:  # noqa: BLE001
            out["error"] = e
        out["s"] = time.monotonic() - t0
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(8)
    assert "s" in out, "the download of a stalled stream never returned"
    assert isinstance(out["error"], (TimeoutError, OSError)) and out["s"] < 5


def test_noncommercial_weights_need_an_operator_opt_in(registry_data, monkeypatch):
    from tt_totalseg.api import serve_refusal
    reg = Registry(registry_data, None)
    monkeypatch.delenv("TOTALSEG_ALLOW_NONCOMMERCIAL", raising=False)
    reason = serve_refusal(reg, "brain_aneurysm")
    assert reason and "CC-BY-NC-4.0" in reason and "TOTALSEG_ALLOW_NONCOMMERCIAL=1" in reason
    assert serve_refusal(reg, "total/fast") is None
    monkeypatch.setenv("TOTALSEG_ALLOW_NONCOMMERCIAL", "1")
    assert serve_refusal(reg, "brain_aneurysm") is None


def _fake_part(registry_data, tmp_path):
    """total/fastest's part with a 7-byte checkpoint in a real zip at a file:// URL, so the store's download and sha
    checks run for real."""
    import copy
    import hashlib
    import zipfile
    key = registry_data["variants"][[v["name"] for v in registry_data["variants"]].index("total/fastest")]["parts"][0]
    data = copy.deepcopy(registry_data)
    w = data["models"][key]["weights"]
    ck = w["checkpoints"]["0"]
    zpath = tmp_path / "upstream.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr(ck["path"], b"weights")
    w["zip_sha256"] = hashlib.sha256(zpath.read_bytes()).hexdigest()
    w["url"] = zpath.as_uri()
    ck["sha256"] = hashlib.sha256(b"weights").hexdigest()
    return data, key, zpath


def test_an_interrupted_extraction_does_not_poison_the_cache(registry_data, tmp_path, monkeypatch):
    import zipfile
    data, key, zpath = _fake_part(registry_data, tmp_path)
    real_extractall = zipfile.ZipFile.extractall

    def killed_midway(self, path=None, *a, **k):
        for info in self.infolist():
            out = Path(path) / info.filename
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"wei")
        raise KeyboardInterrupt("process killed during unzip")
    monkeypatch.setattr(zipfile.ZipFile, "extractall", killed_midway)
    store = WeightStore(None, cache_dir=tmp_path / "cache")
    part = Registry(data, store.root).models[key]
    with pytest.raises(KeyboardInterrupt):
        store.ensure(part)
    monkeypatch.setattr(zipfile.ZipFile, "extractall", real_extractall)
    rebooted = WeightStore(None, cache_dir=tmp_path / "cache")
    rebooted.ensure(part)
    assert (rebooted.root / part.checkpoints[0].path).read_bytes() == b"weights"


def test_a_corrupt_cached_checkpoint_is_fetched_again_once(registry_data, tmp_path, monkeypatch):
    import urllib.request
    data, key, zpath = _fake_part(registry_data, tmp_path)
    calls = []
    real_urlopen = urllib.request.urlopen
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: calls.append(1) or real_urlopen(*a, **k))
    store = WeightStore(None, cache_dir=tmp_path / "cache")
    part = Registry(data, store.root).models[key]
    bad = store.root / part.checkpoints[0].path
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"truncated")
    store.ensure(part)
    assert bad.read_bytes() == b"weights" and len(calls) == 1


def test_an_unpack_killed_after_the_checkpoint_leaves_a_usable_cache(registry_data, tmp_path, monkeypatch):
    import hashlib
    import zipfile
    data, key, zpath = _fake_part(registry_data, tmp_path)
    ck_path = data["models"][key]["weights"]["checkpoints"]["0"]["path"]
    plans = str(Path(ck_path).parents[1] / "plans.json")
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr(ck_path, b"weights")
        z.writestr(plans, b"{}")
    data["models"][key]["weights"]["zip_sha256"] = hashlib.sha256(zpath.read_bytes()).hexdigest()
    real_extractall = zipfile.ZipFile.extractall

    def killed_before_plans(self, path=None, *a, **k):
        self.extract(ck_path, path)
        raise KeyboardInterrupt("process killed between the checkpoint and plans.json")
    monkeypatch.setattr(zipfile.ZipFile, "extractall", killed_before_plans)
    store = WeightStore(None, cache_dir=tmp_path / "cache")
    part = Registry(data, store.root).models[key]
    with pytest.raises(KeyboardInterrupt):
        store.ensure(part)
    monkeypatch.setattr(zipfile.ZipFile, "extractall", real_extractall)
    rebooted = WeightStore(None, cache_dir=tmp_path / "cache")
    rebooted.ensure(part)
    assert (rebooted.root / plans).read_bytes() == b"{}", "the cache kept a checkpoint without its plans.json"


def test_every_part_downloads_from_the_upstream_releases(registry_data, tmp_path, monkeypatch):
    import urllib.request
    from tt_totalseg import UPSTREAM_RELEASES
    urls = {m["weights"]["url"] for m in registry_data["models"].values()}
    assert len(urls) == 56 and all(u.startswith(UPSTREAM_RELEASES + "/download/") for u in urls)
    asked = []

    def refuse(url, *a, **k):
        asked.append(url)
        raise OSError("offline")
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    store = WeightStore(None, cache_dir=tmp_path)
    (part,) = Registry(registry_data, store.root).variant("total/fastest").parts
    with pytest.raises(OSError):
        store.ensure(part)
    assert asked == [part.raw["weights"]["url"]] and store.description == {"source": UPSTREAM_RELEASES}
