"""Device open, dispatch selection and the process-wide device, against a fake ttnn module. No device."""
import json
import sys
import types

import pytest

import tt_totalseg.tt as tt


class FakeDevice:
    def __init__(self, device_id, grid):
        self.device_id, self.grid = device_id, grid

    def compute_with_storage_grid_size(self):
        return types.SimpleNamespace(x=self.grid[0], y=self.grid[1])


@pytest.fixture
def fake_ttnn(monkeypatch):
    calls = {"open": [], "close": []}
    m = types.ModuleType("ttnn")
    m.DispatchCoreType = types.SimpleNamespace(ETH="ETH", WORKER="WORKER")
    m.DispatchCoreConfig = lambda core_type: ("DispatchCoreConfig", core_type)
    m.grid = (12, 10)

    def open_device(device_id, l1_small_size, trace_region_size, dispatch_core_config):
        calls["open"].append({"device_id": device_id, "l1_small_size": l1_small_size,
                              "trace_region_size": trace_region_size, "dispatch_core_config": dispatch_core_config})
        return FakeDevice(device_id, m.grid)
    m.open_device = open_device
    m.close_device = lambda dev: calls["close"].append(dev)
    m.calls = calls
    monkeypatch.setitem(sys.modules, "ttnn", m)
    monkeypatch.setattr(tt, "_DEVICE", None, raising=False)
    monkeypatch.setattr(tt, "_REFS", 0, raising=False)
    monkeypatch.delenv("TT_DISPATCH_CORE_TYPE", raising=False)
    yield m
    tt.close_device(force=True)


def test_the_device_opens_with_a_trace_region(fake_ttnn):
    tt.open_device(0)
    assert fake_ttnn.calls["open"][0]["trace_region_size"] == tt.DEVICE_PARAMS["trace_region_size"] > 0


def test_default_dispatch_is_eth(fake_ttnn):
    tt.open_device(0)
    assert fake_ttnn.calls["open"][0]["dispatch_core_config"] == ("DispatchCoreConfig", "ETH")


def test_worker_dispatch_is_an_operator_override(fake_ttnn, monkeypatch):
    monkeypatch.setenv("TT_DISPATCH_CORE_TYPE", "worker")
    tt.open_device(0)
    assert fake_ttnn.calls["open"][0]["dispatch_core_config"] == ("DispatchCoreConfig", "WORKER")


def test_unknown_dispatch_value_is_refused(fake_ttnn, monkeypatch):
    monkeypatch.setenv("TT_DISPATCH_CORE_TYPE", "ethernet")
    with pytest.raises(ValueError, match="TT_DISPATCH_CORE_TYPE"):
        tt.open_device(0)
    assert not fake_ttnn.calls["open"]


def test_auto_falls_back_to_worker_without_the_eth_dispatch_patch(fake_ttnn, monkeypatch, tmp_path):
    topo = tmp_path / "tt_metal" / "impl" / "dispatch" / "topology.cpp"
    topo.parent.mkdir(parents=True)
    topo.write_text("// stock tt-metal\n")
    monkeypatch.setenv("TT_METAL_HOME", str(tmp_path))
    monkeypatch.setenv("TT_DISPATCH_CORE_TYPE", "auto")
    with pytest.warns(RuntimeWarning, match="ETH-dispatch patch"):
        tt.open_device(0)
    assert fake_ttnn.calls["open"][0]["dispatch_core_config"] == ("DispatchCoreConfig", "WORKER")


def test_device_info_reports_the_dispatch_and_grid_that_opened(fake_ttnn, monkeypatch):
    from tt_totalseg.api import TotalSegmentator, WeightStore
    from tt_totalseg.variants.registry import REGISTRY_JSON, Registry
    monkeypatch.setenv("TT_DISPATCH_CORE_TYPE", "worker")
    fake_ttnn.grid = (11, 10)
    data = json.loads(REGISTRY_JSON.read_text())
    store = WeightStore(None)
    model = TotalSegmentator(Registry(data, store.root), store, "tt", "accurate", 0, "total/fast")
    model._device = tt.open_device(0)
    info = model.device_info
    assert info["dispatch"] == "worker" and info["grid"] == "11x10" and info["open"]


def test_a_second_holder_keeps_the_device_open_until_it_closes(fake_ttnn):
    a = tt.open_device(0)
    b = tt.open_device(0)
    assert a is b and len(fake_ttnn.calls["open"]) == 1
    tt.close_device()
    assert fake_ttnn.calls["close"] == [], "closing one holder closed the device under the other"
    tt.close_device()
    assert fake_ttnn.calls["close"] == [a]


def test_opening_a_different_chip_in_the_same_process_is_refused(fake_ttnn):
    tt.open_device(0)
    with pytest.raises(RuntimeError, match="device 0 is already open"):
        tt.open_device(1)


@pytest.mark.parametrize("exc", [RuntimeError("program build failed"), KeyboardInterrupt()])
def test_from_pretrained_closes_the_device_when_a_later_step_fails(fake_ttnn, monkeypatch, exc):
    from tt_totalseg import config
    from tt_totalseg.api import TotalSegmentator
    if not (config.WEIGHTS_DIR / config.TOTAL_FAST.model_subdir).is_dir():
        pytest.skip("task 297 weights not on disk")

    def boom(self, name):
        raise exc
    monkeypatch.setattr(TotalSegmentator, "_runtime", boom)
    with pytest.raises(type(exc)):
        TotalSegmentator.from_pretrained(backend="tt", weights_dir=config.WEIGHTS_DIR, warmup=False)
    assert len(fake_ttnn.calls["close"]) == 1 and tt.device_info() == {}


def test_reopening_with_a_different_dispatch_is_refused(fake_ttnn):
    tt.open_device(0, dispatch="eth")
    assert tt.open_device(0) is tt.open_device(0, dispatch="eth")
    with pytest.raises(RuntimeError, match="eth dispatch"):
        tt.open_device(0, dispatch="worker")
