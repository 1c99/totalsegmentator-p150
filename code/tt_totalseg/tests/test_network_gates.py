"""The whole-network device test's gates (test_network_device.gates.json) pass every committed ttsim run they were
frozen from. Reads the committed logs only; no device."""
import json
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GATES = HERE / "test_network_device.gates.json"
NETS = "297_3d_fullres|297_2d|836_resenc_small|resenc_small"
# pytest -s puts its progress characters (".", "F") in front of the first line a test prints
STAGE = re.compile(rf"^[.FEsx]*({NETS})(?: (fast|accurate))? (\S+) \{{'pcc': ([0-9.]+)")
AGREE = re.compile(rf"^[.FEsx]*({NETS})(?: (fast|accurate))? argmax agreement ([0-9.]+)")


def parse_log(path: Path) -> dict:
    """{net: {"pcc": {stage: value}, "agree": value}} from one pytest -s log of test_network_device.py."""
    out = {}
    for line in path.read_text(errors="ignore").splitlines():
        if m := AGREE.match(line):
            out.setdefault(m.group(1), {"pcc": {}})["agree"] = float(m.group(3))
        elif m := STAGE.match(line):
            out.setdefault(m.group(1), {"pcc": {}})["pcc"][m.group(3)] = float(m.group(4))
    return out


def worst_of(runs: list) -> dict:
    """parse_log results of several logs -> per net, the lowest agreement and the lowest PCC of each stage."""
    out = {}
    for run in runs:
        for net, r in run.items():
            w = out.setdefault(net, {"pcc": {}})
            if "agree" in r:
                w["agree"] = min(w.get("agree", r["agree"]), r["agree"])
            for stage, v in r["pcc"].items():
                w["pcc"][stage] = min(w["pcc"].get(stage, v), v)
    return out


@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_every_frozen_run_passes_its_gate(profile):
    g = json.loads(GATES.read_text())["profiles"][profile]
    if not all((ROOT / src.split(" ")[0]).is_file() for src in g["frozen_from"]):
        pytest.skip("the ttsim logs this gate was frozen from (eval/logs/) are not in this checkout")
    nets = worst_of([parse_log(ROOT / src.split(" ")[0]) for src in g["frozen_from"]])
    assert set(nets) == {"297_3d_fullres", "297_2d", "resenc_small", "836_resenc_small"}, sorted(nets)
    for net, r in nets.items():
        assert r["agree"] >= g["argmax_agreement_min"], (net, r["agree"])
        assert min(r["pcc"].values()) >= g["stage_pcc_min"], (net, min(r["pcc"].items(), key=lambda kv: kv[1]))


def test_a_net_in_several_logs_is_gated_on_its_worst_run():
    early = {"297_2d": {"agree": 0.90, "pcc": {"enc1": 0.95, "out": 0.999}}}
    late = {"297_2d": {"agree": 0.99, "pcc": {"enc1": 0.999, "out": 0.97}}, "resenc_small": {"agree": 0.98, "pcc": {}}}
    assert worst_of([early, late]) == {"297_2d": {"agree": 0.90, "pcc": {"enc1": 0.95, "out": 0.97}},
                                       "resenc_small": {"agree": 0.98, "pcc": {}}}
