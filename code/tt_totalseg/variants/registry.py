"""Typed view of registry.json: every TotalSegmentator variant, its model parts, and how to build them.

  from tt_totalseg.variants.registry import load_registry
  reg = load_registry()
  v = reg.variant("total_v3/fast")
  net = reg.build_network(v.parts[0], fold=0)      # torch module, weights loaded strict=True, fp32 CPU, eval

The architecture block (network_class_name, arch_kwargs, _kw_requires_import, as in nnU-Net v2 plans) is the contract the TT
engine consumes: the same triple nnU-Net v2's get_network_from_plans takes. v1 models carry a converted
PlainConvUNet block; their checkpoints are remapped at load time.
"""
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Dict, List, Optional

REGISTRY_JSON = Path(__file__).resolve().parent / "registry.json"


@dataclass(frozen=True)
class Checkpoint:
    fold: int
    path: str          # relative to the weights root
    sha256: str
    bytes: int


@dataclass(frozen=True)
class ModelPart:
    key: str
    task_id: int
    dataset_name: str
    url: str
    zip_sha256: str
    model_dir: str
    format: str                       # "nnunetv2" | "nnunetv1 (...)"
    checkpoints: tuple                # Checkpoint per fold
    trainer: str
    plans_name: str
    configuration: str
    network_class_name: str
    arch_kwargs: dict
    arch_kwargs_req_import: tuple
    patch_size: tuple
    spacing_zyx: tuple
    num_input_channels: int
    num_classes: int
    labels: dict
    normalization_schemes: tuple
    raw: dict

    @property
    def is_v1(self) -> bool:
        return self.format.startswith("nnunetv1")

    @property
    def folds(self) -> List[int]:
        return [c.fold for c in self.checkpoints]

    @property
    def family_signature(self) -> str:
        """Architecture identity independent of weights and output classes (see ARCH_FAMILIES.md)."""
        k = self.arch_kwargs
        blocks = k.get("n_blocks_per_stage", k.get("n_conv_per_stage"))
        return json.dumps([self.network_class_name.rsplit(".", 1)[-1], k["features_per_stage"], k["kernel_sizes"],
                           k["strides"], blocks, k["n_conv_per_stage_decoder"], self.num_input_channels])


@dataclass(frozen=True)
class Variant:
    name: str
    task: str
    sub_mode: Optional[str]
    generation: str
    model_size: Optional[str]
    modality: str
    license: str
    resample_mm_xyz: Optional[tuple]
    step_size: float
    crop: Optional[list]
    parts: tuple                      # ModelPart, in upstream combine order
    output_classes: Dict[int, str]
    raw: dict


def _part(d: dict) -> ModelPart:
    w = d["weights"]
    cks = tuple(Checkpoint(int(f), c["path"], c["sha256"], c["bytes"]) for f, c in sorted(w["checkpoints"].items(), key=lambda kv: int(kv[0])))
    return ModelPart(d["key"], d["task_id"], d["dataset_name"], w["url"], w["zip_sha256"], w["model_dir"], w["format"], cks,
                     d["trainer"], d["plans_name"], d["configuration"], d["network_class_name"], d["arch_kwargs"],
                     tuple(d["_kw_requires_import"]), tuple(d["patch_size"]), tuple(d["spacing_zyx"]),
                     d["num_input_channels"], d["num_classes"], d["labels"], tuple(d["normalization_schemes"]), d)


class Registry:
    def __init__(self, data: dict, weights_root: Path):
        self.data = data
        self.weights_root = weights_root
        self.models: Dict[str, ModelPart] = {k: _part(v) for k, v in data["models"].items()}
        self.variants: Dict[str, Variant] = {}
        for v in data["variants"]:
            res = v["resample_mm_xyz"]
            self.variants[v["name"]] = Variant(
                v["name"], v["task"], v["sub_mode"], v["generation"], v["model_size"], v["modality"], v["license"],
                None if res is None else tuple(res), v["step_size"], v["crop"], tuple(self.models[k] for k in v["parts"]),
                {int(k): n for k, n in v["output_classes"].items()}, v)

    def variant(self, name: str) -> Variant:
        return self.variants[name]

    @cached_property
    def excluded(self) -> List[dict]:
        return list(self.data["excluded"])

    def checkpoint_path(self, part: ModelPart, fold: int) -> Path:
        (c,) = [c for c in part.checkpoints if c.fold == fold]
        return self.weights_root / c.path

    def build_network(self, part: ModelPart, fold: Optional[int] = None):
        """fp32 CPU eval-mode network for one fold, weights loaded strict=True."""
        import torch
        from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
        fold = part.folds[0] if fold is None else fold
        path = self.checkpoint_path(part, fold)
        if part.is_v1:
            from tt_totalseg.variants.v1_convert import convert, load_v1
            net, _ = convert(load_v1(path.parents[1], fold))
            return net.float().eval()
        net = get_network_from_plans(part.network_class_name, part.arch_kwargs, list(part.arch_kwargs_req_import),
                                     part.num_input_channels, part.num_classes, allow_init=False, deep_supervision=False)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["network_weights"], strict=True)
        return net.float().eval()


def load_registry(path: Path = REGISTRY_JSON, weights_root: Optional[Path] = None) -> Registry:
    from tt_totalseg.config import WEIGHTS_DIR
    return Registry(json.loads(path.read_text()), weights_root or WEIGHTS_DIR)
