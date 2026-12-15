#!/usr/bin/env python3
"""Render media/: axial, coronal and sagittal slices of the shipped sample CT with this package's label map overlaid,
and write media/ATTRIBUTION.md for it.

    python code/scripts/make_demo.py --backend cpu_fp32                       # run the Python API now
    python code/scripts/make_demo.py --seg <quickstart.seg.nii.gz> --backend tt --profile accurate --simulator ttsim
        # render a label map an earlier API run wrote (examples/quickstart.py), recording how it was made

The label map must be this package's output for the sample; --backend / --profile / --simulator are recorded as given.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "code" / "tt_totalseg" / "samples" / "totalseg_s0802_ct_3mm.nii.gz"
OUT = ROOT / "media" / "sample_total_fast.png"


def render(ct, seg, title: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    from matplotlib.colors import ListedColormap
    ct_c, seg_c = nib.as_closest_canonical(ct), nib.as_closest_canonical(seg)
    vol, lab = np.asanyarray(ct_c.dataobj).astype(np.float32), np.asanyarray(seg_c.dataobj).astype(np.int32)
    zooms = ct_c.header.get_zooms()[:3]
    rng = np.random.default_rng(0)
    colors = np.concatenate([[[0, 0, 0, 0]], np.c_[rng.uniform(0.15, 1.0, (255, 3)), np.full(255, 0.55)]])
    cmap = ListedColormap(colors)
    cx, cy, cz = (s // 2 for s in vol.shape)
    views = [("axial", vol[:, :, cz].T, lab[:, :, cz].T, zooms[1] / zooms[0]),
             ("coronal", vol[:, cy, :].T, lab[:, cy, :].T, zooms[2] / zooms[0]),
             ("sagittal", vol[cx, :, :].T, lab[cx, :, :].T, zooms[2] / zooms[1])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), dpi=100)
    for ax, (name, img, l, aspect) in zip(axes, views):
        ax.imshow(np.clip(img, -400, 600), cmap="gray", origin="lower", aspect=aspect)
        ax.imshow(np.ma.masked_equal(l, 0), cmap=cmap, vmin=0, vmax=255, origin="lower", aspect=aspect,
                  interpolation="nearest")
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", type=Path, help="label map of the sample written by an API run")
    ap.add_argument("--backend", choices=["tt", "cpu_fp32"], required=True)
    ap.add_argument("--profile", choices=["fast", "accurate"])
    ap.add_argument("--simulator", help="e.g. ttsim, when the tt run was on the simulator")
    a = ap.parse_args()
    import nibabel as nib
    ct = nib.load(SAMPLE)
    if a.seg:
        seg = nib.load(a.seg)
        n_labels = len(np.unique(np.asanyarray(seg.dataobj))) - 1
    else:
        from tt_totalseg import TotalSegmentator
        with TotalSegmentator.from_pretrained(backend=a.backend, profile=a.profile, warmup=False) as model:
            out = model(SAMPLE)
        seg, n_labels = out.nifti(), len(out.voxel_counts())
    how = f"{a.backend}" + (f", {a.profile} profile" if a.backend == "tt" and a.profile else "") + \
          (f", on the {a.simulator} simulator" if a.simulator else "")
    render(ct, seg, f"totalsegmentator-p150, total/fast ({how}): {n_labels} classes on the sample CT", OUT)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    (ROOT / "media" / "ATTRIBUTION.md").write_text(f"""# Media attribution

| file | source | licence | changes | size | made with |
| --- | --- | --- | --- | --- | --- |
| `{OUT.name}` | `code/tt_totalseg/samples/totalseg_s0802_ct_3mm.nii.gz`: TotalSegmentator dataset v2.0.1, subject s0802, Wasserthal et al., https://zenodo.org/records/10047292 | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) | resampled to 3 mm (the shipped sample); middle axial, coronal and sagittal slices, window -400 to 600 HU, label map of this package overlaid in arbitrary colours | {OUT.stat().st_size} bytes, sha256 `{sha}` | `code/scripts/make_demo.py`; label map: this package, variant `total/fast`, {how} (tt-metal v0.81.0-rc1, `18b718f8`) |

Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.
""")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes) and media/ATTRIBUTION.md")


if __name__ == "__main__":
    main()
