"""One public input image per specialist anatomy, for the CPU reference runs (run_specialists.py).

  python code/scripts/fetch_specialist_samples.py   ->  $DATA/specialist_samples/*.nii.gz, code/tt_totalseg/specialist_samples.json

Rules (fixed): from the TotalSegmentator CT v2.0.1 test split, the smallest compressed ct.nii.gz whose
study_type equals the given value; the CT/MR eval gate subjects reused as is; for MR spine, the MR v3.0.0
test subject with the largest compressed vertebrae mask among images under 10 MB; for TOF-MRA, OpenNeuro
ds003949 (Lausanne TOF-MRA aneurysm cohort, CC0) sub-001 angio.
Positive controls for tasks whose reference output is empty: CT subjects named in CONTROL_CT (every meta.csv
pathology "bleeding", location "head" subject), and the other eval CTs for kidney_cysts and liver_lesions.
"""
import csv
import hashlib
import io
import json
import shutil
import sys
import urllib.request
from pathlib import Path

from remotezip import RemoteZip

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_totalseg.config import DATA_ROOT, DATASET_RECORD, DATASET_URL, EVAL_DATA_DIR, PORT_ROOT  # noqa: E402

OUT = DATA_ROOT / "specialist_samples"
INDEX = PORT_ROOT / "code" / "tt_totalseg" / "specialist_samples.json"
MR_URL = "https://zenodo.org/records/22688334/files/TotalsegmentatorMRI_dataset_v300.zip"
MR_PREFIX = "Totalsegmentator_dataset_v300/"
TOF_URL = "https://s3.amazonaws.com/openneuro.org/ds003949/sub-001/ses-20101222/anat/sub-001_ses-20101222_angio.nii.gz"
CT_BY_STUDY = {"ct_head": "ct head", "ct_thorax_neck": "ct thorax-neck", "ct_hip": "ct hip right"}
CONTROL_CT = {"ct_head_bleed_s0865": "s0865", "ct_head_bleed_s1325": "s1325", "ct_head_bleed_s0208": "s0208"}
EVAL_CT_CONTROLS = ["s0235", "s0450", "s0735", "s0829", "s1176"]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    index = {}
    with RemoteZip(DATASET_URL) as z:
        infos = {i.filename: i for i in z.infolist()}
        rows = list(csv.DictReader(io.StringIO(z.read("meta.csv").decode("utf-8-sig")), delimiter=";"))
        for name, study in CT_BY_STUDY.items():
            pool = sorted((infos[f"{r['image_id']}/ct.nii.gz"].compress_size, r["image_id"]) for r in rows
                          if r["split"] == "test" and r["study_type"].strip() == study)
            sid = pool[0][1]
            dest = OUT / f"{name}_{sid}.nii.gz"
            if not dest.exists():
                dest.write_bytes(z.read(f"{sid}/ct.nii.gz"))
            index[name] = {"file": dest.name, "source": DATASET_RECORD, "subject": sid, "study_type": study, "license": "CC-BY-4.0"}
        meta = {r["image_id"]: r for r in rows}
        for name, sid in CONTROL_CT.items():
            dest = OUT / f"{name}.nii.gz"
            if not dest.exists():
                dest.write_bytes(z.read(f"{sid}/ct.nii.gz"))
            r = meta[sid]
            index[name] = {"file": dest.name, "source": DATASET_RECORD, "subject": sid, "study_type": r["study_type"].strip(),
                           "license": "CC-BY-4.0", "note": f"positive control: meta.csv pathology {r['pathology']}, location {r['pathology_location']}, split {r['split']}"}
    copies = {"ct_body_s0802": EVAL_DATA_DIR / "s0802" / "ct.nii.gz", "mr_abdomen_s1204": DATA_ROOT / "eval_mr" / "s1204" / "mri.nii.gz",
              **{f"ct_body_{s}": EVAL_DATA_DIR / s / "ct.nii.gz" for s in EVAL_CT_CONTROLS}}
    for name, src in copies.items():
        dest = OUT / f"{name}.nii.gz"
        if not dest.exists():
            shutil.copyfile(src, dest)
        index[name] = {"file": dest.name, "source": DATASET_RECORD if name.startswith("ct") else "https://zenodo.org/records/22688334",
                       "subject": name.rsplit("_", 1)[1], "license": "CC-BY-4.0", "note": "eval gate subject" if name in ("ct_body_s0802", "mr_abdomen_s1204") else
                       f"eval subject, positive-control candidate; meta.csv pathology {meta[name.rsplit('_', 1)[1]]['pathology']}, "
                       f"location {meta[name.rsplit('_', 1)[1]]['pathology_location']}"}
    with RemoteZip(MR_URL) as z:
        infos = {i.filename: i for i in z.infolist()}
        rows = list(csv.DictReader(io.StringIO(z.read(MR_PREFIX + "meta.csv").decode("utf-8-sig")), delimiter=";"))
        cand = []
        for r in rows:
            s = r["image_id"]
            img, vert = infos.get(f"{MR_PREFIX}{s}/mri.nii.gz"), infos.get(f"{MR_PREFIX}{s}/segmentations/vertebrae.nii.gz")
            if r["split"] == "test" and img and vert and img.compress_size < 10_000_000:
                cand.append((-vert.compress_size, s))
        sid = sorted(cand)[0][1]
        dest = OUT / f"mr_spine_{sid}.nii.gz"
        if not dest.exists():
            dest.write_bytes(z.read(f"{MR_PREFIX}{sid}/mri.nii.gz"))
        index["mr_spine"] = {"file": dest.name, "source": "https://zenodo.org/records/22688334", "subject": sid, "license": "CC-BY-4.0"}
    dest = OUT / "mr_tof_ds003949_sub-001.nii.gz"
    if not dest.exists():
        dest.write_bytes(urllib.request.urlopen(TOF_URL).read())
    index["mr_tof"] = {"file": dest.name, "source": "https://openneuro.org/datasets/ds003949", "subject": "sub-001 ses-20101222 angio",
                       "license": "CC0", "url": TOF_URL}
    for v in index.values():
        v["sha256"] = sha256(OUT / v["file"])
    INDEX.write_text(json.dumps(index, indent=1) + "\n")
    print(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
