"""Download the pinned task-297 weights from the upstream GitHub release and verify every sha256."""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_totalseg.config import MODEL_DIR, TOTAL_FAST, WEIGHTS_DIR  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    zip_path = WEIGHTS_DIR.parent / "weights_zip" / "Dataset297.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists() or sha256(zip_path) != TOTAL_FAST.zip_sha256:
        print(f"downloading {TOTAL_FAST.url}")
        urllib.request.urlretrieve(TOTAL_FAST.url, zip_path)
    got = sha256(zip_path)
    assert got == TOTAL_FAST.zip_sha256, f"zip sha256 mismatch: {got}"
    if not (MODEL_DIR / "fold_0" / "checkpoint_final.pth").exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(WEIGHTS_DIR)
    checks = {
        "fold_0/checkpoint_final.pth": TOTAL_FAST.checkpoint_sha256,
        "plans.json": TOTAL_FAST.plans_sha256,
        "dataset.json": TOTAL_FAST.dataset_json_sha256,
    }
    for rel, want in checks.items():
        got = sha256(MODEL_DIR / rel)
        assert got == want, f"{rel}: sha256 {got} != pinned {want}"
        print(f"ok {rel} {got}")
    print(f"zip ok {TOTAL_FAST.zip_sha256}")


if __name__ == "__main__":
    main()
