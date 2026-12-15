"""Host pipeline for any registry variant: one or more model parts, each with one or more folds.

Generalizes host/pipeline.py (which is `total --fast` only and stays unchanged) along the axes the
registry varies: target spacing and input resampling order, step size, per-part plans, fold averaging,
and the multi-part label combine of totalsegmentator 2.18.0 nnunet.py (part label maps written in task-id
order through a name lookup table, later parts overwrite). v1 parts run through a synthesized nnU-Net v2
plans/dataset pair and aggregate softmax probabilities, as nnU-Net v1 does.

Not covered (upstream features no headline eval needs): crop / crop_model cascades, roi_subset,
remove_outside, triple split of very large images, task-specific postprocessing.
"""
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import nibabel as nib
import numpy as np
import torch
from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from totalsegmentator.alignment import as_closest_canonical, undo_canonical
from totalsegmentator.resampling import change_spacing

from tt_totalseg.host.pipeline import _nifti_roundtrip, _read_like_nnunet, _write_like_nnunet
from tt_totalseg.host.sliding_window import NonFiniteOutput, all_finite, sliding_window_logits
from tt_totalseg.reference.model import PatchForward
from tt_totalseg.variants.registry import ModelPart, Registry, Variant

TRIPLE_SPLIT_VOXELS = 512 * 512 * 900   # nnunet.py nr_voxels_thr


@dataclass
class PartRuntime:
    part: ModelPart
    plans_manager: PlansManager
    configuration_manager: ConfigurationManager
    dataset_json: dict
    forwards: List[PatchForward]          # one per fold, averaged
    softmax_aggregate: bool               # nnU-Net v1 blends probabilities, v2 blends logits

    @property
    def num_classes(self) -> int:
        return self.plans_manager.get_label_manager(self.dataset_json).num_segmentation_heads


def v1_plans_and_dataset(part: ModelPart, plans_pkl: dict) -> (dict, dict):
    """nnU-Net v2 plans.json / dataset.json equivalent of a v1 plans.pkl (single 3d_fullres stage).

    nnU-Net v1 takes the argmax and then resamples the label map (order 0); this port resamples probabilities and
    takes the argmax after. They agree only while the plan neither transposes nor resamples, so anything else is
    refused here and in segment_variant instead of silently diverging from v1."""
    st = plans_pkl["plans_per_stage"][0]
    transpose = [int(t) for t in plans_pkl.get("transpose_forward", [0, 1, 2])]
    spacing = tuple(float(s) for s in st["current_spacing"])
    if transpose != [0, 1, 2] or spacing != tuple(part.spacing_zyx):
        raise NotImplementedError(f"{part.key}: nnU-Net v1 plan with transpose {transpose} and spacing {spacing} "
                                  f"(registry {tuple(part.spacing_zyx)}); only an identity plan matches v1's "
                                  "argmax-then-resample order")
    ip = plans_pkl["dataset_properties"]["intensityproperties"][0]
    plans = {
        "dataset_name": part.dataset_name, "plans_name": part.plans_name,
        "original_median_spacing_after_transp": [float(s) for s in st["current_spacing"]],
        "original_median_shape_after_transp": [int(s) for s in st["median_patient_size_in_voxels"]],
        "image_reader_writer": "NibabelIOWithReorient", "transpose_forward": [0, 1, 2], "transpose_backward": [0, 1, 2],
        "experiment_planner_used": "converted from nnU-Net v1 plans.pkl", "label_manager": "LabelManager",
        "foreground_intensity_properties_per_channel": {"0": {
            "mean": float(ip["mean"]), "std": float(ip["sd"]), "median": float(ip["median"]), "min": float(ip["mn"]),
            "max": float(ip["mx"]), "percentile_00_5": float(ip["percentile_00_5"]), "percentile_99_5": float(ip["percentile_99_5"])}},
        "configurations": {"3d_fullres": {
            "data_identifier": "v1", "preprocessor_name": "DefaultPreprocessor", "batch_size": int(st["batch_size"]),
            "patch_size": list(part.patch_size), "median_image_size_in_voxels": [float(s) for s in st["median_patient_size_in_voxels"]],
            "spacing": list(part.spacing_zyx), "normalization_schemes": ["CTNormalization"], "use_mask_for_norm": [False],
            "resampling_fn_data": "resample_data_or_seg_to_shape", "resampling_fn_seg": "resample_data_or_seg_to_shape",
            "resampling_fn_data_kwargs": {"is_seg": False, "order": 3, "order_z": 0, "force_separate_z": None},
            "resampling_fn_seg_kwargs": {"is_seg": True, "order": 1, "order_z": 0, "force_separate_z": None},
            "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
            "resampling_fn_probabilities_kwargs": {"is_seg": False, "order": 1, "order_z": 0, "force_separate_z": None},
            "architecture": {"network_class_name": part.network_class_name, "arch_kwargs": part.arch_kwargs,
                             "_kw_requires_import": list(part.arch_kwargs_req_import)},
            "batch_dice": False}},
    }
    assert [str(v) for v in plans_pkl["normalization_schemes"].values()] == ["CT"], "v1 TotalSegmentator models are CT"
    dataset = {"channel_names": {"0": "CT"}, "labels": part.labels, "file_ending": ".nii.gz",
               "overwrite_image_reader_writer": "NibabelIOWithReorient"}
    return plans, dataset


def load_part(reg: Registry, part: ModelPart,
              forward_factory: Optional[Callable[[torch.nn.Module], PatchForward]] = None) -> PartRuntime:
    """fp32 CPU forwards by default; a backend passes forward_factory(network) -> PatchForward."""
    import json
    import pickle
    model_dir = reg.weights_root / part.model_dir
    if part.is_v1:
        plans, ds = v1_plans_and_dataset(part, pickle.load(open(model_dir / "plans.pkl", "rb")))
    else:
        plans, ds = json.loads((model_dir / "plans.json").read_text()), json.loads((model_dir / "dataset.json").read_text())
    pm = PlansManager(plans)
    cm = pm.get_configuration(part.configuration)
    forwards = []
    for fold in part.folds:
        net = reg.build_network(part, fold)
        forwards.append(forward_factory(net) if forward_factory else _fp32_forward(net))
    return PartRuntime(part, pm, cm, ds, forwards, part.is_v1)


def _fp32_forward(net: torch.nn.Module) -> PatchForward:
    @torch.inference_mode()
    def forward(x: torch.Tensor) -> torch.Tensor:
        return net(x.float())
    return forward


@dataclass
class VariantResult:
    seg: nib.Nifti1Image
    part_segs_resampled: Dict[str, np.ndarray] = field(default_factory=dict)
    timings_s: Dict[str, float] = field(default_factory=dict)
    network_input_shapes: Dict[str, list] = field(default_factory=dict)


def _lut(rt: PartRuntime, variant: Variant) -> np.ndarray:
    """Part label index -> variant output index. Single-part variants keep indices (upstream names them
    by class_map[task] index); multi-part variants map by class name, as nnunet.py does."""
    n = rt.num_classes
    if len(variant.parts) == 1:
        return np.arange(n, dtype=np.uint8)
    inv = {name: idx for idx, name in variant.output_classes.items()}
    lut = np.zeros(n, dtype=np.uint8)
    for name, idx in rt.part.labels.items():
        if name != "background" and name in inv:
            lut[int(idx)] = inv[name]
    return lut


def resample_input(img: nib.Nifti1Image, variant: Variant):
    """(canonical image, image resampled to the variant's spacing) as nnunet.py builds them before any part runs."""
    if img.ndim != 3:
        raise ValueError(f"expected a 3D image, got shape {img.shape}")
    img_in = nib.Nifti1Image(img.get_fdata(), img.affine)
    img_can = as_closest_canonical(img_in)
    if variant.resample_mm_xyz is not None:
        img_rsp = change_spacing(img_can, list(variant.resample_mm_xyz), order=variant.raw["input_resampling_order"],
                                 dtype=np.int32, nr_cpus=1)
    else:
        img_rsp = img_can
    return img_can, _nifti_roundtrip(img_rsp)


def preprocess_part(img_rsp: nib.Nifti1Image, rt: PartRuntime):
    """(network input [1, X, Y, Z] float32, nnU-Net properties) of one part."""
    data, props = _read_like_nnunet(img_rsp)
    data, _, props = DefaultPreprocessor(verbose=False).run_case_npy(
        data, None, props, rt.plans_manager, rt.configuration_manager, rt.dataset_json)
    return torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32)), props


def fold_forward(rt: PartRuntime, fwd: PatchForward) -> PatchForward:
    return (lambda x: torch.softmax(fwd(x), 1)) if rt.softmax_aggregate else fwd


def _window(part_key, fold, data, f, patch_size, num_classes, step, use_gaussian, accum_dtype):
    return sliding_window_logits(data, f, patch_size, num_classes, step, use_gaussian, accum_dtype)


def argmax_classes(logits) -> np.ndarray:
    """Class axis argmax of [C, X, Y, Z] logits, first maximum on ties: nnU-Net's numpy argmax, on torch threads."""
    return torch.as_tensor(logits).argmax(0).numpy()


def label_manager(rt: PartRuntime):
    """The part's nnU-Net LabelManager; without regions its logits-to-labels step is argmax_classes."""
    lm = rt.plans_manager.get_label_manager(rt.dataset_json)
    if not lm.has_regions:
        lm.convert_logits_to_segmentation = argmax_classes
    return lm


def segment_variant(img: nib.Nifti1Image, variant: Variant, runtimes: List[PartRuntime],
                    accum_dtype: torch.dtype = torch.half, keep_part_segs: bool = False,
                    window: Callable = _window) -> VariantResult:
    """`window(part_key, fold_index, data, forward, ...)` returns one fold's sliding-window logits; the default runs
    them, packaging/harvest_e2e.py passes the logits saved by per-unit device jobs."""
    assert [rt.part.key for rt in runtimes] == [p.key for p in variant.parts]
    for p in variant.parts:
        if p.is_v1 and variant.resample_mm_xyz != tuple(reversed(p.spacing_zyx)):
            raise NotImplementedError(f"{variant.name}: nnU-Net v1 part {p.key} plans {p.spacing_zyx} mm (z, y, x) but the "
                                      f"variant resamples to {variant.resample_mm_xyz} mm (x, y, z); v1's "
                                      "argmax-then-resample order is reproduced only when they match")
    res = VariantResult(seg=None)
    t0 = time.perf_counter()
    img_can, img_rsp = resample_input(img, variant)
    if len(variant.parts) > 1 and np.prod(img_rsp.shape) > TRIPLE_SPLIT_VOXELS and img_rsp.shape[2] > 200:
        raise NotImplementedError("upstream would triple-split this image; not reproduced here")
    res.timings_s["resample_in"] = time.perf_counter() - t0

    combined = None
    for rt in runtimes:
        t0 = time.perf_counter()
        data, props = preprocess_part(img_rsp, rt)
        res.network_input_shapes[rt.part.key] = list(data.shape[1:])
        logits = None
        for i, fwd in enumerate(rt.forwards):
            out = window(rt.part.key, i, data, fold_forward(rt, fwd), rt.part.patch_size, rt.num_classes,
                         variant.step_size, True, accum_dtype)
            logits = out if logits is None else logits + out
        if len(rt.forwards) > 1:
            logits /= len(rt.forwards)
            if not all_finite(logits):
                raise NonFiniteOutput(f"part {rt.part.task_id}: fold-averaged logits are not finite")
        seg = convert_predicted_logits_to_segmentation_with_correct_shape(
            logits.numpy(), rt.plans_manager, rt.configuration_manager, label_manager(rt), props,
            return_probabilities=False)
        part_img = _write_like_nnunet(seg, props)
        part_seg = np.asanyarray(part_img.dataobj).astype(np.uint8)
        mapped = _lut(rt, variant)[part_seg]
        if combined is None:
            combined = np.zeros(part_seg.shape, dtype=np.uint8)
        np.copyto(combined, mapped, where=mapped != 0)
        if keep_part_segs:
            res.part_segs_resampled[rt.part.key] = part_seg
        res.timings_s[f"part_{rt.part.task_id}"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    # nnunet.py: a multi-part combine is saved with the resampled image's affine; a single part keeps the
    # affine nnU-Net wrote.
    img_pred = nib.Nifti1Image(combined, img_rsp.affine if len(runtimes) > 1 else part_img.affine)
    if variant.resample_mm_xyz is not None:
        img_pred = change_spacing(img_pred, list(variant.resample_mm_xyz), img_can.shape, order=0, dtype=np.uint8,
                                  nr_cpus=1, force_affine=img_can.affine)
    img_pred = undo_canonical(img_pred, img)
    res.seg = nib.Nifti1Image(img_pred.get_fdata().astype(np.uint8), img_pred.affine)
    res.timings_s["resample_out"] = time.perf_counter() - t0
    return res
