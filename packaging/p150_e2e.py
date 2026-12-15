#!/usr/bin/env python3
"""End to end on a p150: every served variant in both profiles, plus one fast negative control per architecture family
(and F9 in accurate too), each job one device process under the card lock; then the harvest and a summary.

    python packaging/p150_e2e.py jobs       # jobs/p150_e2e.jobs (runner list) + jobs/p150_e2e.json (metadata)
    python packaging/p150_e2e.py harvest    # finished runs -> packaging/evidence/p150/e2e/results_tt_*.json
    python packaging/p150_e2e.py summary    # packaging/evidence/p150/e2e/summary.json, one row per run
    python packaging/p150_e2e.py --run fused jobs   # the same suite with the fused InstanceNorm kernel (RUNS below)
    python packaging/p150_e2e.py --run wavefive jobs   # the fused suite again on the WAVEFIVE test PC (the default run)

Jobs, units and the combine are the ttsim queue's (jobs/make_jobs.py, packaging/harvest_e2e.py). The summary applies
the frozen end-to-end thresholds (test_e2e_variants.gates.json) to each p150 run and says whether its label map is
sha256-equal to the ttsim map of the same run. The runner, from code/, with the log dir the harvest reads:

    MAX=1 POLL=5 LOGDIR=../packaging/evidence/p150/e2e/logs bash ../jobs/run_queue.sh ../jobs/p150_e2e.jobs
"""
import argparse
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


mj = _load("make_jobs_p150", ROOT / "jobs" / "make_jobs.py")


@dataclass(frozen=True)
class Run:
    """One pass of the suite. Every job sets $TT_TOTALSEG_FUSED_NORM, so a run means one norm path whatever the
    profile default is; `suffix` keeps its raw logits and job list apart from the other runs, and `evidence` names
    its folder under packaging/evidence/p150/ (logs, results, summary)."""
    name: str
    fused_norm: bool
    suffix: str
    evidence: str

    @property
    def raw_dir(self) -> Path:
        return ROOT / "eval" / "preds" / f"p150_raw{self.suffix}"

    @property
    def combined_dir(self) -> Path:
        return ROOT / "eval" / "preds" / f"p150_combined{self.suffix}"

    @property
    def out_dir(self) -> Path:
        return ROOT / "packaging" / "evidence" / "p150" / self.evidence

    @property
    def logdir(self) -> Path:
        return self.out_dir / "logs"

    @property
    def jobs_list(self) -> Path:
        return ROOT / "jobs" / f"p150_e2e{self.suffix}.jobs"

    @property
    def meta(self) -> Path:
        return ROOT / "jobs" / f"p150_e2e{self.suffix}.json"


RUNS = {"composite": Run("composite", False, "", "e2e"), "fused": Run("fused", True, "_fused", "e2e_fused"),
        "wavefive": Run("wavefive", True, "_fused_wavefive", "wavefive-r7-9700x/e2e_fused")}
CARD_RUN = RUNS["wavefive"]   # the shipped norm path on the WAVEFIVE PC
OUT_DIR = CARD_RUN.out_dir
REF_DIR = ROOT / "eval" / "variants"
TTSIM_DIR = ROOT / "eval" / "sim" / "variants"
GATES = ROOT / "code" / "tt_totalseg" / "tests" / "test_e2e_variants.gates.json"
TIMEOUT_S = 3600
LAST = "brain_aneurysm"
SUMMARY_NOTE = ("p150a, worker dispatch; each row one end-to-end run compared with the fp32 CPU map of the same variant "
                "and subject, against the frozen thresholds of test_e2e_variants.gates.json (not loosened). "
                "label_map_equals_ttsim compares with the ttsim run of the same name when one exists. seconds_wall of a "
                "row with units null is the segment_variant wall time of one process, after the model load; it can "
                "include the device program build, depending on the kernel cache on disk. A row with units N is an "
                "ensemble run as N separate unit processes: seconds_wall is the sum of their resample, preprocessing "
                "and sliding-window times; the model load, the host combine and the output resample are not counted.")
NEGCTL = [("total/fastest", None, "fast")] + [(v, p, "fast") for v, p in mj.CHEAP_NEGCTL + mj.LATE_NEGCTL] + \
         [("body_mr/fast", None, "accurate")]   # F3, F4 F9 F11, F1 F2 F7 F5; F9 again in accurate (its fast control passes)


def build_jobs() -> list:
    from tt_totalseg.variants.registry import load_registry
    reg = load_registry()
    served = _served()
    rank = {v: i for i, v in enumerate(["total/fast"] + mj.ORDER)}
    order = sorted((v for v in served if v != LAST), key=lambda v: rank.get(v, len(rank)))
    jobs = []
    for v in order:
        for profile in ("accurate", "fast"):
            jobs += mj._units(reg, v, profile)
    for v, part, profile in NEGCTL:
        jobs += mj._units(reg, v, profile, neg_part=part or "")
    for profile in ("accurate", "fast"):
        jobs += mj._units(reg, LAST, profile)
    return jobs


def _served() -> list:
    return _load("evidence_tiers_p150", ROOT / "tools" / "evidence_tiers.py").served_variants()


def command(j, run: Run = CARD_RUN) -> str:
    c = j.command().replace(str(mj.RAW_DIR), "../" + str(run.raw_dir.relative_to(ROOT)))
    return f"flock $HOME/.p150.lock timeout {TIMEOUT_S} env TT_TOTALSEG_FUSED_NORM={int(run.fused_norm)} {c}"


def ref_path(variant: str, subject: str, ref_dir: Path = REF_DIR) -> Optional[Path]:
    """The fp32 CPU run of (variant, subject): its own file, else the all-subjects run when it has that subject."""
    tag = variant.replace("/", "_").replace(":", "_")
    own = ref_dir / f"results_{tag}_{subject}.json"
    if own.exists():
        return own
    allp = ref_dir / f"results_{tag}.json"
    if allp.exists() and subject in json.loads(allp.read_text())["subjects"]:
        return allp
    return None


def summary_row(run: dict, ttsim: Optional[dict], thresholds: dict, tiles: Optional[int] = None) -> dict:
    (sid, s), = run["subjects"].items()
    d = s.get("mean_dice_delta_vs_cpu_fp32")
    agree = s["agreement_vs_cpu_fp32"]["voxel_label_agreement"]
    ok = agree >= thresholds["voxel_label_agreement_min"] and (d is None or abs(d) <= thresholds["mean_dice_abs_delta_max"])
    units = run.get("units") or None
    if units:
        tiles = sum(u["tiles"] for u in units)
    row = {"variant": run["variant"], "profile": run["profile"], "subject": sid, "neg_control": bool(run["neg_control"]),
           "voxel_label_agreement": agree, "mean_dice_abs_delta": None if d is None else abs(d),
           "passes_thresholds": ok, "seconds_wall": s["seconds_wall"], "units": len(units) if units else None, "tiles": tiles,
           "seconds_per_tile": round(s["seconds_wall"] / tiles, 2) if tiles else None,
           "label_map_sha256": s["label_map_sha256"],
           "label_map_equals_ttsim": None if ttsim is None else ttsim["subjects"][sid]["label_map_sha256"] == s["label_map_sha256"],
           "ttsim_voxel_label_agreement": None if ttsim is None else ttsim["subjects"][sid]["agreement_vs_cpu_fp32"]["voxel_label_agreement"]}
    if row["neg_control"]:
        row["controls_the_gate"] = not ok
    return row


def _cell(r) -> str:
    if r is None:
        return "not run"
    c = f"{r['voxel_label_agreement']:.5f}"
    if r["mean_dice_abs_delta"] is not None:
        c += f", \\|Δ\\| {r['mean_dice_abs_delta']:.4f}"
    c += "" if r["passes_thresholds"] else " (FAIL)"
    c += f", {r['seconds_wall']:.1f} s" + (f" (sum of {r['units']} units)" if r.get("units") else "")
    return c + (", = ttsim map" if r["label_map_equals_ttsim"] else "")


def card_table(rows, variants) -> str:
    """Markdown: one row per served variant, accurate and fast cells (clean runs only)."""
    by = {(r["variant"], r["profile"]): r for r in rows if not r["neg_control"]}
    out = ["| variant | subject | accurate: agreement, mean Dice \\|Δ\\|, time | fast: same | tiles |",
           "| --- | --- | --- | --- | --- |"]
    for v in variants:
        a, f = by.get((v, "accurate")), by.get((v, "fast"))
        any_r = a or f
        out.append(f"| `{v}` | {any_r['subject'] if any_r else '–'} | {_cell(a)} | {_cell(f)} | "
                   f"{any_r['tiles'] if any_r else '–'} |")
    return "\n".join(out)


def write_jobs(run: Run):
    jobs = build_jobs()
    head = (f"# <id> <ttsim estimate s> <command, run from code/>  (generated by packaging/p150_e2e.py --run {run.name} "
            "jobs; run with MAX=1)")
    run.jobs_list.write_text("\n".join([head] + [f"{j.id} {j.est_s} {command(j, run)}" for j in jobs]) + "\n")
    run.meta.write_text(json.dumps({"generated_by": "packaging/p150_e2e.py", "run": run.name, "max_parallel": 1,
                                    "timeout_s": TIMEOUT_S,
                                    "jobs": [{**asdict(j), "id": j.id, "command": command(j, run)} for j in jobs]},
                                   indent=1) + "\n")
    print(f"wrote {run.jobs_list.name} and {run.meta.name}: {len(jobs)} jobs")


def harvest(run: Run):
    hv = _load("harvest_e2e_p150", ROOT / "packaging" / "harvest_e2e.py")
    from tt_totalseg.variants.registry import load_registry
    reg = load_registry()
    meta = json.loads(run.meta.read_text())["jobs"]
    parts = {v: [p.key for p in reg.variant(v).parts] for v in {j["variant"] for j in meta}}
    jobs = {j["id"]: j for j in meta}
    run.out_dir.mkdir(parents=True, exist_ok=True)
    for g in hv.groups(meta, run.logdir, parts):
        name = hv.result_name(g)
        if (run.out_dir / name).exists():
            continue
        if not g.ready:
            print(f"{'failed ' if g.failed else 'waiting'}  {name}: missing {len(g.missing)}, failed {g.failed}")
            continue
        ref = ref_path(g.variant, g.subject)
        if ref is None:
            print(f"no ref   {name}")
            continue
        res = hv.build_result(g, jobs, reg, json.loads(ref.read_text()), raw_dir=run.raw_dir, combined_dir=run.combined_dir,
                              compare_to=ref)
        (run.out_dir / name).write_text(json.dumps(res, indent=1) + "\n")
        s = res["subjects"][g.subject]
        print(f"wrote    {name}: agreement {s['agreement_vs_cpu_fp32']['voxel_label_agreement']:.5f}, "
              f"mean Dice delta {s.get('mean_dice_delta_vs_cpu_fp32')}")


def _tiles(run, reg) -> Optional[int]:
    from tt_totalseg.host.sliding_window import plan_tiles
    v = reg.variant(run["variant"])
    (s,) = run["subjects"].values()
    return sum(len(plan_tiles(s["network_input_shapes"][p.key], p.patch_size, v.step_size).slicers) * len(p.folds)
               for p in v.parts if p.key in s.get("network_input_shapes", {})) or None


def summary(run: Run):
    from tt_totalseg.variants.registry import load_registry
    reg = load_registry()
    th = json.loads(GATES.read_text())["thresholds"]
    rows = []
    for p in sorted(run.out_dir.glob("results_tt_*.json")):
        res = json.loads(p.read_text())
        ttsim = TTSIM_DIR / p.name
        row = summary_row(res, json.loads(ttsim.read_text()) if ttsim.exists() else None, th,
                          None if res.get("units") else _tiles(res, reg))
        rows.append({"source": str(p.relative_to(ROOT)), **row})
    out = {"note": SUMMARY_NOTE, "thresholds": th, "rows": rows}
    if run.fused_norm:
        out["fused_norm"] = True
    (run.out_dir / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    (run.out_dir / "card_table.md").write_text(card_table(rows, _served()) + "\n")
    for r in rows:
        print(f"{r['profile']:8s} {r['variant']:24s} {'NEG ' if r['neg_control'] else '    '}agree {r['voxel_label_agreement']:.5f} "
              f"dDice {r['mean_dice_abs_delta']} pass {r['passes_thresholds']} ttsim= {r['label_map_equals_ttsim']} "
              f"{r['seconds_wall']}s tiles {r['tiles']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=sorted(RUNS), default=CARD_RUN.name)
    ap.add_argument("action", choices=["jobs", "harvest", "summary"])
    a = ap.parse_args()
    {"jobs": write_jobs, "harvest": harvest, "summary": summary}[a.action](RUNS[a.run])


if __name__ == "__main__":
    main()
