"""The engine's trace capture (tt_med_common.unet.trace, vendored) against a fake ttnn module: a forward that raises inside the capture still ends the capture,
releases the trace and the captured input, and the tile and every later tile run untraced. No device."""
import importlib
import sys
import types
import warnings

import pytest
import torch

ENGINE = "tt_totalseg._vendor.tt_med_common."


class FakeTtnn(types.ModuleType):
    def __init__(self):
        super().__init__("ttnn")
        self.calls = []
        self.next_id = 0

    def __getattr__(self, name):
        return f"ttnn.{name}"

    def from_torch(self, t, dtype=None, layout=None):
        return ("host", t)

    def to_device(self, host, device, memory_config=None):
        self.next_id += 1
        buf = f"x{self.next_id}"
        self.calls.append(("to_device", buf))
        return buf

    def begin_trace_capture(self, device, cq_id=0):
        self.calls.append(("begin", 7))
        return 7

    def end_trace_capture(self, device, tid, cq_id=0):
        self.calls.append(("end", tid))

    def release_trace(self, device, tid):
        self.calls.append(("release", tid))

    def deallocate(self, t):
        self.calls.append(("deallocate", t))

    def execute_trace(self, device, tid, cq_id=0, blocking=False):
        self.calls.append(("execute", tid))

    def copy_host_to_device_tensor(self, host, dev, cq_id=0):
        self.calls.append(("copy", dev))

    def to_torch(self, t):
        return torch.ones(1, 1, 2, 2, 32, dtype=torch.bfloat16)


class FakeNet:
    def __init__(self, fail):
        self.device, self.num_classes, self.fail = "dev", 3, fail
        self.spec = types.SimpleNamespace(ndim=3)
        self.untraced_calls = 0

    def forward_device(self, x):
        if self.fail:
            raise RuntimeError("op failed during capture")
        return {"logits": "logits"}

    def untraced(self, x):
        self.untraced_calls += 1
        return torch.full((1, 3, 1, 2, 2), 5.0)


@pytest.fixture
def trace(monkeypatch):
    fake = FakeTtnn()
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    unet = importlib.import_module(f"{ENGINE}unet")
    for m in ("trace", "ops"):   # fresh modules bound to the fake ttnn; trace's state is module-global
        monkeypatch.delitem(sys.modules, f"{ENGINE}unet.{m}", raising=False)
        monkeypatch.delattr(unet, m, raising=False)
    before = {k for k in sys.modules if k.startswith(ENGINE)}
    mod = importlib.import_module(f"{ENGINE}unet.trace")
    mod.ttnn = fake
    yield mod, fake
    for k in [k for k in sys.modules if k.startswith(ENGINE) and k not in before]:
        sys.modules.pop(k)
        parent, name = k.rsplit(".", 1)
        if parent in sys.modules and hasattr(sys.modules[parent], name):
            delattr(sys.modules[parent], name)


X = torch.zeros(1, 1, 1, 2, 2)


def test_a_forward_that_raises_in_capture_cleans_up_and_runs_the_tile_untraced(trace):
    mod, fake = trace
    net = FakeNet(fail=True)
    with pytest.warns(RuntimeWarning, match="untraced"):
        out = mod.forward(net, X)
    assert torch.equal(out, torch.full((1, 3, 1, 2, 2), 5.0)) and net.untraced_calls == 1
    assert fake.calls == [("to_device", "x1"), ("begin", 7), ("end", 7), ("release", 7), ("deallocate", "x1")]
    assert not mod.is_live(net, X.shape)


def test_after_a_failed_capture_the_process_never_captures_again(trace):
    mod, fake = trace
    with pytest.warns(RuntimeWarning):
        mod.forward(FakeNet(fail=True), X)
    fake.calls.clear()
    good = FakeNet(fail=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mod.forward(good, X)
        mod.forward(good, X)
    assert fake.calls == [] and good.untraced_calls == 2


def test_a_capture_that_succeeds_replays(trace):
    mod, fake = trace
    net = FakeNet(fail=False)
    mod.forward(net, X)
    mod.forward(net, X)
    assert fake.calls == [("to_device", "x1"), ("begin", 7), ("end", 7), ("execute", 7), ("copy", "x1"),
                          ("execute", 7)]
    assert mod.is_live(net, X.shape) and net.untraced_calls == 0
    mod.release()
