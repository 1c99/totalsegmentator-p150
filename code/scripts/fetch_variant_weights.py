"""Download every public weights zip the variant catalog needs, sha256 it, extract it, and record a manifest.

  python code/scripts/fetch_variant_weights.py               # all task ids
  python code/scripts/fetch_variant_weights.py --ids 256 298  # a subset

Idempotent: a zip whose size matches the release asset is not re-downloaded; an extracted folder is not
re-extracted. Writes $DATA/weights_manifest.json (task id -> url, zip sha256/bytes, extracted files with
sha256). Weights are never committed or rehosted.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_totalseg.config import WEIGHTS_DIR  # noqa: E402
from tt_totalseg.variants.catalog import all_task_ids, all_variants, asset_for  # noqa: E402

ZIP_DIR = WEIGHTS_DIR.parent / "weights_zip"
MANIFEST = WEIGHTS_DIR.parent / "weights_manifest.json"
PHASE1_ZIPS = {297: ZIP_DIR / "Dataset297.zip"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def remote_size(url: str) -> int:
    out = subprocess.run(["curl", "-sIL", url], capture_output=True, text=True, check=True).stdout
    sizes = [int(line.split(":")[1]) for line in out.lower().splitlines() if line.startswith("content-length:")]
    return sizes[-1]


def _members(path: Path):
    with zipfile.ZipFile(path) as z:
        return sorted((i.filename, i.CRC, i.file_size) for i in z.infolist())


def zenodo_check(a, zip_path: Path) -> dict:
    """The GitHub v1 mirror must hold the same files as the original Zenodo record. When the archive md5
    differs (re-zipped, different header timestamps), compare member names, CRC32 and sizes instead."""
    got = md5(zip_path)
    out = {"record": f"https://zenodo.org/records/{a.zenodo_record}", "zenodo_md5": a.zenodo_md5, "github_md5": got,
           "archive_md5_equal": got == a.zenodo_md5}
    if not out["archive_md5_equal"]:
        tmp = zip_path.with_suffix(".zenodo.zip")
        subprocess.run(["curl", "-sSL", "--retry", "5", "-o", str(tmp),
                        f"https://zenodo.org/records/{a.zenodo_record}/files/{a.foldername}.zip?download=1"], check=True)
        assert md5(tmp) == a.zenodo_md5, f"{a.task_id}: zenodo download md5 mismatch"
        out["members_crc32_equal"] = _members(tmp) == _members(zip_path)
        assert out["members_crc32_equal"], f"{a.task_id}: GitHub and Zenodo zips hold different files"
        tmp.unlink()
    return out


def fetch_one(task_id: int) -> dict:
    a = asset_for(task_id)
    zip_path = PHASE1_ZIPS.get(task_id, ZIP_DIR / f"{a.foldername}.zip")
    want = remote_size(a.url)
    if not zip_path.exists() or zip_path.stat().st_size != want:
        subprocess.run(["curl", "-sSL", "--retry", "5", "-C", "-", "-o", str(zip_path), a.url], check=True)
    assert zip_path.stat().st_size == want, f"{task_id}: size {zip_path.stat().st_size} != {want}"
    entry = {"task_id": task_id, "url": a.url, "release_tag": a.release_tag, "zip_path": str(zip_path),
             "zip_bytes": want, "zip_sha256": sha256(zip_path)}
    if a.zenodo_md5:
        entry["zenodo"] = zenodo_check(a, zip_path)
    dest = WEIGHTS_DIR / ("v1" if a.zenodo_record else "")
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        if not all((dest / n).exists() and (dest / n).stat().st_size == z.getinfo(n).file_size for n in names):
            z.extractall(dest)
    entry["files"] = {n: {"bytes": (dest / n).stat().st_size, "sha256": sha256(dest / n)} for n in names
                      if n.endswith((".pth", ".model", ".json", ".pkl"))}
    entry["extract_root"] = str(dest)
    print(f"ok {task_id} {entry['zip_sha256'][:12]} {want / 1e6:.0f} MB, {len(names)} files", flush=True)
    return entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="*")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    ZIP_DIR.mkdir(parents=True, exist_ok=True)
    ids = args.ids or all_task_ids(all_variants()[0])
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    with ThreadPoolExecutor(args.jobs) as ex:
        for entry in ex.map(fetch_one, ids):
            manifest[str(entry["task_id"])] = entry
            MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"wrote {MANIFEST} ({len(manifest)} task ids)")


if __name__ == "__main__":
    main()
