"""Pull 4 MR subjects out of the 15.2 GB TotalSegmentator MRI dataset v3.0.0 zip with HTTP range requests.

Selection rule (fixed, reproducible): official `test` split; liver mask compresses to > 20 kB (a non-empty
liver, so the scan covers the abdomen); sort by compressed mri.nii.gz size ascending; first 4. Even ranks
form GATE, odd ranks HELD-OUT. Writes code/tt_totalseg/eval_splits_mr.json and extracts to $DATA/eval_mr.
"""
import csv
import io
import json
import sys
from pathlib import Path

from remotezip import RemoteZip

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_totalseg.config import DATA_ROOT, PORT_ROOT  # noqa: E402

RECORD = "https://zenodo.org/records/22688334"
URL = f"{RECORD}/files/TotalsegmentatorMRI_dataset_v300.zip"
PREFIX = "Totalsegmentator_dataset_v300/"
OUT_DIR = DATA_ROOT / "eval_mr"
SPLITS = PORT_ROOT / "code" / "tt_totalseg" / "eval_splits_mr.json"
N = 4


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with RemoteZip(URL) as z:
        infos = {i.filename: i for i in z.infolist()}
        rows = list(csv.DictReader(io.StringIO(z.read(PREFIX + "meta.csv").decode("utf-8-sig")), delimiter=";"))
        size = lambda sid, rel: infos[f"{PREFIX}{sid}/{rel}"].compress_size if f"{PREFIX}{sid}/{rel}" in infos else 0  # noqa: E731
        pool = [r for r in rows if r["split"] == "test" and size(r["image_id"], "segmentations/liver.nii.gz") > 20_000]
        pool.sort(key=lambda r: (size(r["image_id"], "mri.nii.gz"), r["image_id"]))
        chosen = pool[:N]
        gate, held = [r["image_id"] for r in chosen[0::2]], [r["image_id"] for r in chosen[1::2]]
        SPLITS.write_text(json.dumps({
            "source": RECORD, "license": "CC-BY-4.0", "dataset": "TotalSegmentator MRI dataset v3.0.0 (1296 subjects)",
            "rule": "official test split; segmentations/liver.nii.gz compressed > 20 kB; sort by compressed mri.nii.gz size asc; "
                    f"first {N}; even ranks=gate, odd ranks=held_out",
            "gate": gate, "held_out": held,
            "subjects": {r["image_id"]: {k: r[k] for k in ("institute", "manufacturer", "scanner_model", "scanning_sequence",
                                                           "magnetic_field_strength")} for r in chosen},
        }, indent=2) + "\n")
        print(f"gate={gate} held_out={held}", flush=True)
        for sid in gate + held:
            members = [n for n in infos if n.startswith(f"{PREFIX}{sid}/") and n.endswith(".nii.gz")]
            for n in members:
                dest = OUT_DIR / n[len(PREFIX):]
                if dest.exists() and dest.stat().st_size == infos[n].file_size:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(n))
            print(f"{sid}: {len(members)} files", flush=True)
    bad = [s for s in gate + held for n in infos if n.startswith(f"{PREFIX}{s}/") and n.endswith(".nii.gz")
           and (OUT_DIR / n[len(PREFIX):]).stat().st_size != infos[n].file_size]
    assert not bad, f"size mismatch {bad[:3]}"
    print("all member sizes match the zip index")


if __name__ == "__main__":
    main()
