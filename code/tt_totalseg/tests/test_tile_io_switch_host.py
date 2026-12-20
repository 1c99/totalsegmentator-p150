"""$TT_TOTALSEG_TILE_IO: `device` (default) sends a 3D tile through the engine's tile_io, `host` through the engine's
host path (and its trace); 2D networks always take the host path. No device: ttnn is a stand-in when not installed."""
import importlib
import sys
import types
from unittest import mock

import pytest


@pytest.fixture
def network(monkeypatch):
    before = set(sys.modules)
    if importlib.util.find_spec("ttnn") is None:
        monkeypatch.setitem(sys.modules, "ttnn", mock.MagicMock(name="ttnn"))
    monkeypatch.delitem(sys.modules, "tt_totalseg.tt.network", raising=False)
    yield importlib.import_module("tt_totalseg.tt.network")
    for k in set(sys.modules) - before:   # this package's modules only: a real ttnn cannot be imported twice
        if k.startswith("tt_totalseg."):
            sys.modules.pop(k, None)


def net(network, ndim):
    n = object.__new__(network.TtUNet)
    n.spec = types.SimpleNamespace(ndim=ndim)
    return n


@pytest.mark.parametrize("env,want", [(None, "device"), ("device", "device"), ("HOST", "host")])
def test_tile_io_switch(network, monkeypatch, env, want):
    if env is None:
        monkeypatch.delenv(network.TILE_IO_ENV, raising=False)
    else:
        monkeypatch.setenv(network.TILE_IO_ENV, env)
    assert network.tile_io() == want


def test_unknown_tile_io_is_refused(network, monkeypatch):
    monkeypatch.setenv(network.TILE_IO_ENV, "pcie")
    with pytest.raises(ValueError, match="TT_TOTALSEG_TILE_IO"):
        network.tile_io()


@pytest.mark.parametrize("io,ndim,want", [("device", 3, "tile_io"), ("host", 3, "host"), ("device", 2, "host")])
def test_tile_forward_routes_by_switch_and_rank(network, monkeypatch, io, ndim, want):
    monkeypatch.setattr(network._tile_io, "forward", lambda n, x: "tile_io")
    monkeypatch.setattr(network.TtUNet, "__call__", lambda self, x: "host")
    assert net(network, ndim).tile_forward("x", io) == want


def test_the_switches_are_this_ports(network):
    assert network.TtUNet.TRACE_ENV == "TT_TOTALSEG_TRACE" and network.TtUNet.FUSED_NORM_ENV == "TT_TOTALSEG_FUSED_NORM"
