"""Family goldens: one per architecture family, committed crops match the manifest, full tensors match
their sha256, and the fp32 CPU reference reproduces a golden bitwise."""
import hashlib
import json

import numpy as np
import pytest
import torch

from tt_totalseg import config

SMALL = config.PORT_ROOT / "code" / "tt_totalseg" / "tests" / "goldens_families"
CROPS = config.GOLDEN_CROPS_DIR
BIG = config.DATA_ROOT / "goldens_families"
MAN = json.loads((SMALL / "manifest.json").read_text())
FAMS = json.loads((config.PORT_ROOT / "eval" / "arch_families.json").read_text())


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def test_every_family_has_a_golden():
    assert set(MAN["families"]) == {f["family"] for f in FAMS}
    for fam, entry in MAN["families"].items():
        assert entry["model"] in [m["model"] for f in FAMS if f["family"] == fam for m in f["models"]], fam


@pytest.mark.parametrize("fam", sorted(MAN["families"]))
def test_small_npz_matches_manifest_and_full_tensors(fam):
    e = MAN["families"][fam]
    small = CROPS / f"{fam}.small.npz"
    if not small.is_file():
        pytest.skip("eval/golden_crops/ (derived tensors) is not in this checkout")
    assert small.stat().st_size < 5_000_000 and _sha(small) == e["small_npz_sha256"]
    crops = np.load(small)
    if not (BIG / fam).exists():
        pytest.skip("full goldens not generated on this machine")
    k = e.get("small_center_crop", 8)
    for f in e["files"]:
        if f["stage"] in ("input", "logits"):
            assert _sha(BIG / f["file"]) == f["sha256"], f["file"]
            a = np.load(BIG / f["file"])
            sl = (slice(None), slice(None)) + tuple(slice(max(s // 2 - k // 2, 0), s // 2 - k // 2 + k) for s in a.shape[2:])
            assert np.array_equal(a[sl], crops[f["stage"]]), f"{fam} {f['stage']} crop"


@pytest.mark.skipif(not (BIG / "F9").exists(), reason="full goldens not generated")
def test_reference_reproduces_golden_bitwise():
    from tt_totalseg.reference.model import set_deterministic
    from tt_totalseg.variants.registry import load_registry
    set_deterministic(8)
    reg = load_registry()
    e = MAN["families"]["F9"]
    net = reg.build_network(reg.models[e["model"]], e["fold"])
    x = torch.from_numpy(np.load(BIG / "F9" / "input.npy"))
    with torch.inference_mode():
        y = net(x).numpy()
    assert np.array_equal(y, np.load(BIG / "F9" / "logits.npy"))
