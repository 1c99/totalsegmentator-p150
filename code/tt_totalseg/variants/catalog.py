"""Which TotalSegmentator variants exist, derived from the installed upstream 2.18.0 config.

A variant is one user-selectable (task, sub_mode). It runs one or more model parts (task ids). Each task
id is one downloadable weights zip. Everything here is read from upstream tables, plus one hand-written
table for v1 (TotalSegmentator 1.x is not described by 2.18.0's TASK_CONFIGS).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from totalsegmentator.map_tasks_config import DEFAULT_CONFIG, TASK_CONFIGS, TASK_ID_WEIGHTS_CONFIGS

GITHUB_RELEASES = "https://github.com/wasserth/TotalSegmentator/releases/download"

# TotalSegmentator 1.5.x `--task total` (nnU-Net v1). Zenodo records are the original v1 hosting; the same
# zips are mirrored on the GitHub v1.5.6-weights release (same byte size, md5 checked by fetch script).
V1_PARTS: Dict[int, dict] = {
    251: {"foldername": "Task251_TotalSegmentator_part1_organs_1139subj", "zenodo_record": 6802342, "zenodo_md5": "c52859321b9a06ccb0e5add6f5764593"},
    252: {"foldername": "Task252_TotalSegmentator_part2_vertebrae_1139subj", "zenodo_record": 6802358, "zenodo_md5": "8592ddbaa948ee9f2f4dbd85ac18a13c"},
    253: {"foldername": "Task253_TotalSegmentator_part3_cardiac_1139subj", "zenodo_record": 6802360, "zenodo_md5": "967e421e89597a62adb4d7c13aff8a4d"},
    254: {"foldername": "Task254_TotalSegmentator_part4_muscles_1139subj", "zenodo_record": 6802366, "zenodo_md5": "c7188a54a6e506590e2f30cb48854eb8"},
    255: {"foldername": "Task255_TotalSegmentator_part5_ribs_1139subj", "zenodo_record": 6802452, "zenodo_md5": "ec5a3d1f7f64d9d8072b4e51ffa8cdc8"},
    256: {"foldername": "Task256_TotalSegmentator_3mm_1139subj", "zenodo_record": 6802052, "zenodo_md5": "a9b8bacff0ba0a2edd903e53a97720f1"},
}
V1_RELEASE = "v1.5.6-weights"

# Specialist tasks whose name marks them as superseded or test-only. Kept out unless trivially available.
LEGACY_OR_TEST = {"lung_vessels_LEGACY", "test", "total_highres_test"}
GENERATION_OF_TASK = {"total": "v2", "total_mr": "v2", "body": "v2", "body_mr": "v2", "total_v3": "v3"}
# python_api.get_task_config: `--model_size small` swaps the plans for total_v3 only. The v3 zips ship both.
MODEL_SIZE_PLANS = {"total_v3": {"small": "nnUNetResEncUNetLPlans_8"}}


@dataclass(frozen=True)
class Asset:
    task_id: int
    foldername: str
    release_tag: str
    url: str
    zenodo_record: Optional[int] = None
    zenodo_md5: Optional[str] = None


@dataclass
class VariantSpec:
    name: str                       # "<task>/<sub_mode>" or "<task>"
    task: str
    sub_mode: Optional[str]
    generation: str                 # v1 | v2 | v3 | specialist
    task_ids: List[int]
    config: dict                    # upstream get_task_config result (DEFAULT_CONFIG overlaid)
    notes: List[str] = field(default_factory=list)


def asset_for(task_id: int) -> Optional[Asset]:
    if task_id in V1_PARTS:
        p = V1_PARTS[task_id]
        return Asset(task_id, p["foldername"], V1_RELEASE, f"{GITHUB_RELEASES}/{V1_RELEASE}/{p['foldername']}.zip",
                     p["zenodo_record"], p["zenodo_md5"])
    info = TASK_ID_WEIGHTS_CONFIGS.get(task_id)
    if info is None or info.get("version") in (None, "TODO") or info.get("commercial"):
        return None
    return Asset(task_id, info["foldername"], info["version"], f"{GITHUB_RELEASES}/{info['version']}/{info['foldername']}.zip")


def _as_list(task_id) -> List[int]:
    return list(task_id) if isinstance(task_id, (list, tuple)) else [task_id]


def _v1_variants() -> List[VariantSpec]:
    # TotalSegmentator 1.5.x python_api: total -> [251..255] at 1.5 mm, --fast -> 256 at 3 mm. The v1 inference
    # path (2.18.0 nnunet.py nnUNet_predict, same as 1.5.x) hardcodes step_size 0.5 and tta off.
    base = dict(DEFAULT_CONFIG)
    return [
        VariantSpec("total_v1/default", "total_v1", "default", "v1", [251, 252, 253, 254, 255],
                    {**base, "resample": 1.5, "trainer": None, "plans": "nnUNetPlansv2.1"},
                    ["nnU-Net v1 Generic_UNet; converted to PlainConvUNet by variants/v1_convert.py"]),
        VariantSpec("total_v1/fast", "total_v1", "fast", "v1", [256],
                    {**base, "resample": 3.0, "trainer": None, "plans": "nnUNetPlansv2.1"},
                    ["nnU-Net v1 Generic_UNet; converted to PlainConvUNet by variants/v1_convert.py"]),
    ]


def all_variants() -> Tuple[List[VariantSpec], List[dict]]:
    """(included variants, excluded entries with reasons). Order: v1, v2/v3 sub-mode tasks, specialists."""
    included, excluded = _v1_variants(), []
    for task, raw in TASK_CONFIGS.items():
        if "sub_modes" in raw:
            for mode, sub in raw["sub_modes"].items():
                cfg = {**DEFAULT_CONFIG, **sub}
                included.append(VariantSpec(f"{task}/{mode}", task, mode, GENERATION_OF_TASK[task], _as_list(sub["task_id"]), cfg))
                for size, plans in MODEL_SIZE_PLANS.get(task, {}).items():
                    included.append(VariantSpec(f"{task}/{mode}:{size}", task, mode, GENERATION_OF_TASK[task],
                                                _as_list(sub["task_id"]), {**cfg, "plans": plans}, [f"--model_size {size}"]))
            continue
        cfg = {**DEFAULT_CONFIG, **{k: v for k, v in raw.items() if k not in ("disallow_fast", "commercial", "info_msg")}}
        ids = _as_list(raw["task_id"])
        if raw.get("commercial"):
            excluded.append({"task": task, "task_ids": ids, "reason": "commercial: true in TASK_CONFIGS; weights served only from the license server (backend.totalsegmentator.com) with a license key"})
            continue
        missing = [t for t in ids if asset_for(t) is None]
        if missing:
            excluded.append({"task": task, "task_ids": ids, "reason": f"no public weights URL for task ids {missing} (TASK_ID_WEIGHTS_CONFIGS version missing or 'TODO')"})
            continue
        spec = VariantSpec(task, task, None, "specialist", ids, cfg)
        if task in LEGACY_OR_TEST:
            spec.notes.append("LEGACY entry; included because its v2.0.0 weights are publicly downloadable")
        included.append(spec)
    return included, excluded


def all_task_ids(variants: List[VariantSpec]) -> List[int]:
    seen: List[int] = []
    for v in variants:
        for t in v.task_ids:
            if t not in seen:
                seen.append(t)
    return seen
