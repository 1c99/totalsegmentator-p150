#!/usr/bin/env python3
"""Op tables from a profile: a tt-metal device-profiler ops CSV, or the op-count JSON of `profile_ops.py --mode sim`.

    python code/scripts/profile_summary.py <profile_ops_sim_*.json>           # op counts per op type
    python code/scripts/profile_summary.py <ops_perf_results_*.csv> [--top 20] # device time per op code (a p150)

The CSV form needs the `OP CODE` and `DEVICE KERNEL DURATION [ns]` columns that tt-metal's process_ops_logs.py
writes. On ttsim no device profiler exists, so only the op-count form applies there.
"""
import argparse
import collections
import csv
import json
from pathlib import Path


def from_json(path: Path, top: int) -> str:
    d = json.loads(path.read_text())
    counts = d["op_counts"]
    lines = [f"{d.get('n_ops', sum(counts.values()))} TTNN ops per {'x'.join(map(str, d.get('tile', [])))} tile "
             f"(profile {d.get('profile')}, mode {d.get('mode')})", "", "| op | count | share |", "| --- | --- | --- |"]
    total = sum(counts.values())
    for op, n in sorted(counts.items(), key=lambda kv: -kv[1])[:top]:
        lines.append(f"| `{op}` | {n} | {n / total:.1%} |")
    return "\n".join(lines)


def from_csv(path: Path, top: int) -> str:
    dur, n = collections.Counter(), collections.Counter()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ns = row.get("DEVICE KERNEL DURATION [ns]") or ""
            if ns.strip():
                dur[row["OP CODE"]] += float(ns)
                n[row["OP CODE"]] += 1
    total = sum(dur.values())
    lines = [f"device kernel time {total / 1e6:.3f} ms over {sum(n.values())} ops", "",
             "| op code | calls | device ms | share |", "| --- | --- | --- | --- |"]
    for op, ns in dur.most_common(top):
        lines.append(f"| `{op}` | {n[op]} | {ns / 1e6:.3f} | {ns / total:.1%} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", type=Path)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    print(from_json(a.profile, a.top) if a.profile.suffix == ".json" else from_csv(a.profile, a.top))


if __name__ == "__main__":
    main()
