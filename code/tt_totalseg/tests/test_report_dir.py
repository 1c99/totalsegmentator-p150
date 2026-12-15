"""Device stage reports go to $TOTALSEG_STAGE_OUT when it is set, else to a temp dir: a test run never rewrites the
committed evidence unless it is asked to record there. Host only."""
import tempfile
from pathlib import Path

from tt_totalseg import config


def test_reports_go_to_a_temp_dir_by_default(monkeypatch):
    monkeypatch.delenv("TOTALSEG_STAGE_OUT", raising=False)
    base = config.device_report_dir()
    assert base.is_relative_to(Path(tempfile.gettempdir()))
    assert not base.resolve().is_relative_to(config.PORT_ROOT.resolve())
    assert config.device_report_dir("families") == base / "families"


def test_recording_evidence_takes_an_explicit_dir(monkeypatch):
    sim = config.PORT_ROOT / "eval" / "sim"
    monkeypatch.setenv("TOTALSEG_STAGE_OUT", str(sim))
    assert config.device_report_dir() == sim
    assert config.device_report_dir("families") == sim / "families"


def test_the_time_note_names_the_simulator(monkeypatch):
    monkeypatch.setenv("TT_METAL_SIMULATOR", "/opt/ttsim/libttsim.so")
    assert "ttsim" in config.device_time_note()
    monkeypatch.delenv("TT_METAL_SIMULATOR")
    assert "ttsim" not in config.device_time_note()


def test_stage_reports_use_it():
    import importlib
    for mod in ("tt_totalseg.tests.test_pcc_device", "tt_totalseg.tests.test_family_pcc_device"):
        assert not hasattr(importlib.import_module(mod), "REPORT_DIR"), f"{mod} fixes its report dir at import"
