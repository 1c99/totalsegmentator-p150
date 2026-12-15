"""Pull a few subjects out of the 23.6 GB TotalSegmentator v2.0.1 zip with HTTP range requests.

The selection rule is fixed here so it is reproducible: official `test` split, study_type mentions
"abdomen", sorted by compressed ct.nii.gz size ascending, first 6. Even ranks form the GATE split,
odd ranks the HELD-OUT split. The held-out split is never used to choose device precision.
Writes code/tt_totalseg/eval_splits.json (committed) and extracts CTs + masks to the data dir.
"""
import argparse
import csv
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from remotezip import RemoteIOError, RemoteZip

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_totalseg.config import DATASET_RECORD, DATASET_URL, EVAL_DATA_DIR, SPLITS_JSON  # noqa: E402

N_SUBJECTS = 6
N_WORKERS = 2  # Zenodo answers 429 at 8 parallel range readers


def _extract_chunk(members):
    z = RemoteZip(DATASET_URL)
    for n in members:
        for attempt in range(8):
            try:
                z.extract(n, EVAL_DATA_DIR)
                break
            except RemoteIOError as e:
                wait = 15 * 2 ** attempt
                print(f"{n}: {e}; retry in {wait}s", flush=True)
                time.sleep(wait)
        else:
            raise RuntimeError(f"giving up on {n}")
    z.close()
    return len(members)


def select(meta_rows, sizes):
    pool = [r for r in meta_rows if r["split"] == "test" and "abdomen" in r["study_type"]]
    pool.sort(key=lambda r: (sizes[f"{r['image_id']}/ct.nii.gz"], r["image_id"]))
    chosen = pool[:N_SUBJECTS]
    return [r["image_id"] for r in chosen[0::2]], [r["image_id"] for r in chosen[1::2]], chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-only", action="store_true")
    args = ap.parse_args()
    EVAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with RemoteZip(DATASET_URL) as z:
        infos = {i.filename: i for i in z.infolist()}
        meta_text = z.read("meta.csv").decode("utf-8-sig")
        (EVAL_DATA_DIR / "meta.csv").write_text(meta_text)
        rows = list(csv.DictReader(io.StringIO(meta_text), delimiter=";"))
        sizes = {k: v.compress_size for k, v in infos.items()}
        gate, held_out, chosen = select(rows, sizes)
        SPLITS_JSON.write_text(json.dumps({
            "source": DATASET_RECORD,
            "license": "CC-BY-4.0",
            "rule": "official test split; study_type contains 'abdomen'; sort by compressed ct size asc; "
                    f"first {N_SUBJECTS}; even ranks=gate, odd ranks=held_out",
            "gate": gate,
            "held_out": held_out,
            "subjects": {r["image_id"]: {k: r[k] for k in ("study_type", "institute", "manufacturer", "pathology")}
                         for r in chosen},
        }, indent=2) + "\n")
        print(f"gate={gate} held_out={held_out}")
        if args.splits_only:
            return
        todo = []
        for sid in gate + held_out:
            members = [n for n in infos if n.startswith(f"{sid}/") and n.endswith(".nii.gz")]
            todo += [n for n in members if not (EVAL_DATA_DIR / n).exists()
                     or (EVAL_DATA_DIR / n).stat().st_size != infos[n].file_size]
            print(f"{sid}: {len(members)} members", flush=True)
    print(f"fetching {len(todo)} members with {N_WORKERS} workers", flush=True)
    chunks = [todo[i::N_WORKERS] for i in range(N_WORKERS) if todo[i::N_WORKERS]]
    with ThreadPoolExecutor(len(chunks) or 1) as ex:
        print(f"fetched {sum(ex.map(_extract_chunk, chunks))}", flush=True)
    bad = [n for sid in gate + held_out for n in infos if n.startswith(f"{sid}/") and n.endswith(".nii.gz")
           and (EVAL_DATA_DIR / n).stat().st_size != infos[n].file_size]
    assert not bad, f"size mismatch: {bad[:5]}"
    print("all member sizes match the zip index", flush=True)

if __name__ == "__main__":
    main()
