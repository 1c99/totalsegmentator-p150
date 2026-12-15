"""Pins and paths shared by every script. Weights are fetched from upstream, never rehosted."""
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

PORT_ROOT = Path(__file__).resolve().parents[2]


def _default_data_root() -> Path:
    """$TT_TOTALSEG_DATA, else the development checkout's sibling data/ directory, else ~/.cache/tt_totalseg."""
    dev = PORT_ROOT.parent.parent / "data" / "totalsegmentator-p150"
    return dev if dev.is_dir() else Path.home() / ".cache" / "tt_totalseg"


DATA_ROOT = Path(os.environ.get("TT_TOTALSEG_DATA") or _default_data_root())
WEIGHTS_DIR = DATA_ROOT / "weights"
EVAL_DATA_DIR = DATA_ROOT / "eval_cts"
# Full-size task-297 golden tensors (4.8 GB, never shipped); the manifest and the small crops are committed.
GOLDENS_DIR = Path(os.environ.get("TT_TOTALSEG_GOLDENS") or DATA_ROOT / "goldens_297")
COMMITTED_GOLDENS_DIR = Path(__file__).resolve().parent / "tests" / "goldens"
# The 8^3 center crops (<sample or family>.small.npz) sit outside code/: derived tensors stay out of the image and the
# public repository.
GOLDEN_CROPS_DIR = PORT_ROOT / "eval" / "golden_crops"
SPLITS_JSON = PORT_ROOT / "code" / "tt_totalseg" / "eval_splits.json"


def device_report_dir(sub: str = "") -> Path:
    """Where a device test writes its stage report: $TOTALSEG_STAGE_OUT when set (to record evidence, for example
    eval/sim under ttsim), else a directory under the system temp dir, so a plain test run never rewrites tracked
    evidence."""
    out = os.environ.get("TOTALSEG_STAGE_OUT")
    base = Path(out) if out else Path(tempfile.gettempdir()) / "tt_totalseg" / "stage_pcc"
    return base / sub if sub else base


def device_time_note() -> str:
    if os.environ.get("TT_METAL_SIMULATOR"):
        return "sim_seconds are ttsim wall times on the Lima VM, not hardware latency"
    return "sim_seconds are host wall times on Tenstorrent hardware (build; forward with every stage read back)"


@dataclass(frozen=True)
class WeightsPin:
    task_id: int
    url: str
    release_tag: str
    release_tag_commit: str
    zip_sha256: str
    zip_bytes: int
    model_subdir: str
    checkpoint_sha256: str
    plans_sha256: str
    dataset_json_sha256: str


TOTAL_FAST = WeightsPin(
    task_id=297,
    url="https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/"
        "Dataset297_TotalSegmentator_total_3mm_1559subj.zip",
    release_tag="v2.0.0-weights",
    release_tag_commit="d0eb302278588eade4dcc33093d141fe57a3ca90",
    zip_sha256="0baa2c8de2975600eb31801dd5c1825cd2b356f794498659cf3348714c073394",
    zip_bytes=135386075,
    model_subdir="Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres",
    checkpoint_sha256="1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac",
    plans_sha256="d1cb3c15f53dc36fdb618e0f9082573d1f50b74a9b5fa73094ac8680845839f1",
    dataset_json_sha256="e804e08ad8912e3a6f541741c8c78799d75acbd3f4f3f18ff5f211bbd3da961a",
)

MODEL_DIR = WEIGHTS_DIR / TOTAL_FAST.model_subdir

# Upstream TotalSegmentator 2.18.0 settings for `--task total --fast` (nnunet.py / map_tasks_config.py).
TARGET_SPACING_MM = 3.0
INPUT_RESAMPLING_ORDER = 1
TILE_STEP_SIZE = 0.8
USE_GAUSSIAN = True
USE_MIRRORING = False

DATASET_URL = "https://zenodo.org/records/10047292/files/Totalsegmentator_dataset_v201.zip"
DATASET_RECORD = "https://zenodo.org/records/10047292"
DATASET_MD5 = "fe250e5718e0a3b5df4c4ea9d58a62fe"


def configure_upstream_env() -> None:
    """Point upstream TotalSegmentator at our pinned weights so it never downloads on its own, and turn
    off its anonymous usage statistics (on by default upstream, sent on every CLI/python_api run)."""
    import json
    os.environ.setdefault("TOTALSEG_WEIGHTS_PATH", str(WEIGHTS_DIR))
    home = Path(os.environ.setdefault("TOTALSEG_HOME_DIR", str(DATA_ROOT / "totalseg_home")))
    try:
        home.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    cfg_path = home / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        cfg = {"totalseg_id": "totalseg_offline", "prediction_counter": 0, "statistics_disclaimer_shown": True}
    if cfg.get("send_usage_stats") is False:
        return
    cfg["send_usage_stats"] = False
    # several processes import this at once; write-then-rename so none reads a half-written file
    tmp = cfg_path.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(cfg, indent=4))
        os.replace(tmp, cfg_path)
    except OSError:
        pass


configure_upstream_env()
