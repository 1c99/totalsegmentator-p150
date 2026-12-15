"""fp32 CPU reference run of every non-headline registry variant on one public sample, via the upstream CLI.

  python code/scripts/run_specialists.py                    # every job without a valid result, 1 at a time
  python code/scripts/run_specialists.py -j 3 teeth body/fast
  python code/scripts/run_specialists.py --reconcile        # recheck every entry against the files on disk, run nothing
  python code/scripts/summarize_specialists.py              # eval/specialists/SUMMARY.md from results.json

The upstream TotalSegmentator 2.18.0 CLI is the reference because these tasks use crop cascades (a total or
total_mr model picks the ROI first) that host/variant_pipeline.py does not reproduce. No ground truth, no Dice.

A job is (variant, sample). Reference jobs use SAMPLE_FOR; CONTROLS are positive controls for tasks whose
reference output is empty. results.json holds one entry per job id; a job is skipped when its entry is valid
against the files on disk (`is_valid`), so a rerun after a crash or kill does only the missing work.

reference_level "full": the CLI finished; the entry records the output file and label-array sha256.
reference_level "tile": the CLI ran past its timeout (or a previous attempt did). The variant's own network
(fp32 CPU, preprocessed with its plans, no crop cascade) runs on the middle sliding-window tile of the sample at
the task's patch size. Fold 0 per-stage outputs go to $DATA/goldens_specialists/<job>/<model id>/ (not
committed, sha256 in the entry); the fold-ensemble logits and argmax sha256 are recorded. A tile entry is the
golden the TT engine needs for that model, not a task output.
"""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from tt_totalseg import config
from tt_totalseg.variants.registry import load_registry

SAMPLES_JSON = config.PORT_ROOT / "code" / "tt_totalseg" / "specialist_samples.json"
SAMPLE_DIR = config.DATA_ROOT / "specialist_samples"
OUT_DIR = config.PORT_ROOT / "eval" / "preds" / "specialists"
LOG_DIR = config.PORT_ROOT / "eval" / "logs" / "specialists"
GOLDEN_DIR = config.DATA_ROOT / "goldens_specialists"
RESULTS = config.PORT_ROOT / "eval" / "specialists" / "results.json"
DEFAULT_TIMEOUT_S = 5400.0   # per-task CPU wall budget; past it the job falls back to a tile reference
THREADS = 4                  # torch threads per job; the simulator VM shares this host, so run at most -j 2
# The CLI sets torch threads to multiprocessing.cpu_count() on CPU (totalsegmentator/nnunet.py); cap it there.
# Upstream 2.18.0 bug: a task with a crop_model (teeth) re-enters totalsegmentator() with
# convert_device_to_string("cpu"), which returns None for a str and fails validate_device_type_api. The wrapper
# passes a str through unchanged; it touches no computation.
CLI_WRAPPER = ("import sys, multiprocessing; n = int(sys.argv.pop(1)); multiprocessing.cpu_count = lambda: n; "
               "import totalsegmentator.python_api as api; _c = api.convert_device_to_string; "
               "api.convert_device_to_string = lambda d: d if isinstance(d, str) else _c(d); "
               "from totalsegmentator.bin.TotalSegmentator import main; sys.exit(main())")
SAMPLE_FOR = {
    "lung_vessels": "ct_body_s0802", "lung_vessels_LEGACY": "ct_body_s0802", "cerebral_bleed": "ct_head",
    "hip_implant": "ct_hip", "vertebrae_mr": "mr_spine", "pleural_pericard_effusion": "ct_body_s0802",
    "liver_vessels": "ct_body_s0802", "head_glands_cavities": "ct_head", "headneck_bones_vessels": "ct_thorax_neck",
    "head_muscles": "ct_head", "headneck_muscles": "ct_thorax_neck", "oculomotor_muscles": "ct_head",
    "lung_nodules": "ct_body_s0802", "kidney_cysts": "ct_body_s0802", "breasts": "ct_body_s0802", "ventricle_parts": "ct_head",
    "liver_segments": "ct_body_s0802", "liver_segments_mr": "mr_abdomen_s1204", "liver_lesions": "ct_body_s0802",
    "liver_lesions_mr": "mr_abdomen_s1204", "craniofacial_structures": "ct_head", "abdominal_muscles": "ct_body_s0802",
    "teeth": "ct_head", "trunk_cavities": "ct_body_s0802", "brain_aneurysm": "mr_tof", "vertebrae_body": "ct_body_s0802",
    "vertebrae_pp": "ct_body_s0802", "vertebrae_pp_refined": "ct_body_s0802",
    "body/default": "ct_body_s0802", "body/fast": "ct_body_s0802", "body_mr/default": "mr_abdomen_s1204", "body_mr/fast": "mr_abdomen_s1204",
}
CONTROLS = {"cerebral_bleed": ["ct_head_bleed_s0865", "ct_head_bleed_s1325", "ct_head_bleed_s0208"],
            "kidney_cysts": ["ct_body_s0235", "ct_body_s0450", "ct_body_s0735", "ct_body_s0829", "ct_body_s1176"],
            "liver_lesions": ["ct_body_s1176", "ct_body_s0829"]}   # meta.csv pathology tumor, location abdomen
TIMEOUT_S = {}
NOTES = {"teeth": "model trained on CBCT (ToothFairy3, registration-gated); run on a public head CT instead. The upstream "
                  "2.18.0 CLI fails this task on any device given as a string (crop_model path, convert_device_to_string "
                  "returns None); the runner's CLI wrapper passes the string through",
         "hip_implant": "sample has no known implant (meta.csv pathology trauma); an empty output is the expected reference",
         "cerebral_bleed": "sample s1410 has no pathology listed in meta.csv; positive controls are every meta.csv bleeding/head subject. An empty reference is the model's answer on this sample, not a broken run, when a positive control below is non-empty; with no ground truth it is not proven correct.",
         "kidney_cysts": "no ground truth for cysts in the TotalSegmentator dataset; positive controls are the other eval CTs. An empty reference is the model's answer on this sample, not a broken run, when a positive control below is non-empty; with no ground truth it is not proven correct.",
         "liver_lesions": "s0802 meta.csv tumor location is throat,thorax, not liver; no lesion ground truth in the dataset; positive controls are the abdominal-tumor eval CTs. An empty reference is the model's answer on this sample, not a broken run, when a positive control below is non-empty; with no ground truth it is not proven correct."}


def timeout_for(variant: str, override: float = None) -> float:
    return override or TIMEOUT_S.get(variant, DEFAULT_TIMEOUT_S)


def job_id(variant: str, sample: str) -> str:
    return variant if SAMPLE_FOR.get(variant) == sample else f"{variant}@{sample}"


def all_jobs() -> dict:
    jobs = {job_id(v, s): (v, s, "reference") for v, s in SAMPLE_FOR.items()}
    jobs.update({job_id(v, s): (v, s, "positive_control") for v, ss in CONTROLS.items() for s in ss})
    return jobs


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def is_valid(entry: dict, timeout: float) -> bool:
    """True when the entry's recorded artifacts exist on disk with the recorded hashes. A tile entry also needs its
    full-volume attempt to have had at least `timeout`, so raising the timeout retries the full run."""
    if not entry:
        return False
    if entry.get("reference_level") == "full":
        out = config.PORT_ROOT / entry["output"]
        return entry.get("full_attempt", {}).get("exit_code") == 0 and out.exists() and sha256_file(out) == entry["output_sha256"]
    if entry.get("reference_level") == "tile":
        parts = entry.get("tile_reference", {})
        return entry["full_attempt"]["timeout_s"] >= timeout and bool(parts) and all(p.get("logits_sha256") and all(
            (GOLDEN_DIR / f["file"]).exists() and (GOLDEN_DIR / f["file"]).stat().st_size == f["file_bytes"]
            for f in p.get("stages", [])) and p.get("stages") for p in parts.values())
    return False


def update_results(jid: str, entry: dict) -> None:
    """Read-merge-write under an exclusive lock, renamed into place, so parallel jobs never drop each other's entry."""
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        results[jid] = entry
        tmp = RESULTS.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(dict(sorted(results.items())), indent=1) + "\n")
        tmp.replace(RESULTS)


def run_cli(cmd: list, timeout: float, log: Path) -> dict:
    """Own process group, so a timeout also kills nnU-Net's multiprocessing workers. Output streams to the log."""
    log.parent.mkdir(parents=True, exist_ok=True)
    t0, load0 = time.perf_counter(), os.getloadavg()[0]
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        env = {**os.environ, "OMP_NUM_THREADS": str(THREADS), "MKL_NUM_THREADS": str(THREADS)}
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, text=True, start_new_session=True, env=env)
        try:
            code, timed_out = proc.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            code, timed_out = None, True
    return {"command": "TotalSegmentator " + " ".join(cmd[4:]), "torch_threads": THREADS, "exit_code": code, "timed_out": timed_out, "timeout_s": timeout,
            "seconds_wall": round(time.perf_counter() - t0, 1), "loadavg_1m_before": round(load0, 1),
            "log": str(log.relative_to(config.PORT_ROOT))}


def full_fields(v, out: Path) -> dict:
    seg = np.asanyarray(nib.load(out).dataobj)
    labels, counts = np.unique(seg, return_counts=True)
    return {"reference_level": "full", "output": str(out.relative_to(config.PORT_ROOT)), "output_sha256": sha256_file(out),
            "labels_sha256": sha256_array(seg), "labels_dtype": str(seg.dtype), "output_shape": list(seg.shape),
            "labels_present": {v.output_classes.get(int(l), str(int(l))): int(c) for l, c in zip(labels, counts) if l != 0},
            "n_output_classes": len(v.output_classes)}


def tile_reference(reg, v, img_path: Path, jid: str) -> dict:
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_family_goldens import forward_with_stages, tile_for
    from tt_totalseg.host.variant_pipeline import load_part
    torch.set_num_threads(THREADS)
    out = {}
    for part in v.parts:
        rt = load_part(reg, part)
        tile, info = tile_for(v, rt, img_path)
        t0 = time.perf_counter()
        stages = forward_with_stages(reg.build_network(rt.part, rt.part.folds[0]).eval(), tile)
        d = GOLDEN_DIR / jid.replace("/", "_") / part.key.split(":")[0]
        d.mkdir(parents=True, exist_ok=True)
        files = []
        for name, t in stages.items():
            a = t.numpy()
            p = d / f"{name}.npy"
            np.save(p, a)
            files.append({"file": str(p.relative_to(GOLDEN_DIR)), "stage": name, "shape": list(a.shape), "dtype": str(a.dtype),
                          "file_bytes": p.stat().st_size, "sha256": sha256_file(p), "abs_max": float(np.abs(a).max())})
        logits = stages["logits"] if len(rt.forwards) == 1 else sum(f(tile) for f in rt.forwards) / len(rt.forwards)
        am = logits.argmax(1)[0].to(torch.uint8).numpy()
        labels, counts = np.unique(am, return_counts=True)
        out[part.key] = {**info, "patch_size": list(part.patch_size), "folds": part.folds, "seconds": round(time.perf_counter() - t0, 1),
                         "logits_abs_max": float(logits.abs().max()), "logits_sha256": sha256_array(logits.numpy()),
                         "labels_sha256": sha256_array(am), "stage_fold": rt.part.folds[0], "stages": files,
                         "tile_labels_present": {v.output_classes.get(int(l), str(int(l))): int(c) for l, c in zip(labels, counts) if l != 0}}
    return out


def run_job(reg, samples, jid: str, job: tuple, prev: dict, timeout: float) -> str:
    vname, skey, role = job
    v = reg.variant(vname)
    s = samples[skey]
    img = SAMPLE_DIR / s["file"]
    entry = {"job": jid, "variant": vname, "task": v.task, "role": role, "modality": v.modality, "sample": skey,
             "sample_file": s["file"], "sample_sha256": s["sha256"], "sample_license": s["license"],
             "parts": [{"key": q.key, "folds": q.folds} for q in v.parts], "note": NOTES.get(vname) if role == "reference" else s.get("note")}
    attempt = prev.get("full_attempt")
    if not (attempt and attempt["timed_out"] and attempt["timeout_s"] >= timeout):
        out = OUT_DIR / f"{jid.replace('/', '_')}.nii.gz"
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-c", CLI_WRAPPER, str(THREADS), "-i", str(img), "-o", str(out), "--ml", "-d", "cpu", "-ta", v.task]
        cmd += {"fast": ["--fast"], "fastest": ["--fastest"]}.get(v.sub_mode, [])
        attempt = run_cli(cmd, timeout, LOG_DIR / f"{jid.replace('/', '_')}.log")
        if attempt["exit_code"] == 0:
            entry.update(full_fields(v, out))
    entry["full_attempt"] = attempt
    if attempt["timed_out"]:
        entry["reference_level"] = "tile"
        entry["tile_reference"] = tile_reference(reg, v, img, jid)
    update_results(jid, entry)
    level = entry.get("reference_level", "none")
    found = entry.get("labels_present") if level == "full" else {k: len(p["tile_labels_present"]) for k, p in entry.get("tile_reference", {}).items()}
    return f"{jid}: {level}, exit {attempt['exit_code']}, timed_out {attempt['timed_out']}, {attempt['seconds_wall']:.0f}s, {found}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="*", help="job ids (variant, or variant@sample); default: all")
    ap.add_argument("-j", "--parallel", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=None, help=f"override; default {DEFAULT_TIMEOUT_S:.0f} s, per-task TIMEOUT_S")
    ap.add_argument("--reconcile", action="store_true", help="recompute full-run fields from disk, report invalid entries, run nothing")
    args = ap.parse_args()
    reg = load_registry()
    samples = json.loads(SAMPLES_JSON.read_text())
    jobs = all_jobs()
    want = args.jobs or list(jobs)
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    if args.reconcile:
        for jid in want:
            e = results.get(jid)
            if e and e.get("reference_level") == "full" and (config.PORT_ROOT / e["output"]).exists():
                v = reg.variant(e["variant"])
                update_results(jid, {**e, "task": v.task, "role": jobs[jid][2], "modality": v.modality,
                                     "note": NOTES.get(e["variant"]) if jobs[jid][2] == "reference" else samples[jobs[jid][1]].get("note"),
                                     **full_fields(v, config.PORT_ROOT / e["output"])})
            ok = is_valid(json.loads(RESULTS.read_text()).get(jid), timeout_for(jobs[jid][0], args.timeout))
            print(f"{jid}: {'valid' if ok else 'INVALID or missing'}")
        return
    todo = [j for j in want if not is_valid(results.get(j), timeout_for(jobs[j][0], args.timeout))]
    print(f"{len(want) - len(todo)} valid, running {len(todo)}: {todo}", flush=True)
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futs = [ex.submit(run_job, reg, samples, j, jobs[j], results.get(j, {}), timeout_for(jobs[j][0], args.timeout))
                for j in todo]
        for j, f in zip(todo, futs):
            try:
                print(f.result(), flush=True)
            except Exception as e:   # one job's crash must not hide the others' results; it stays invalid and reruns
                print(f"{j}: FAILED {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
