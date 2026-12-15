"""Pre/post-processing for `TotalSegmentator --task total --fast`, in memory, using upstream functions.

Mirrors totalsegmentator 2.18.0 `nnUNet_predict_image` (no crop, no ROI subset, no body_seg) plus the
nnU-Net 2.8.1 predictor it calls. The only difference from upstream is that the network call is a
pluggable PatchForward, so the TT backend reuses everything here.

Geometry chain (forward / inverse):
  original NIfTI -> as_closest_canonical -> change_spacing(3 mm, order 1, int32) -> NIfTI byte roundtrip
  -> NibabelIOWithReorient read (RAS, transpose to z,y,x) -> crop_to_nonzero -> CTNormalization
  -> (resample to plan spacing, identity here) -> sliding window
  logits -> resample to cropped shape -> argmax -> uncrop -> transpose back -> reorient
  -> change_spacing(original shape, order 0, force_affine) -> undo_canonical
"""
import time
from dataclasses import dataclass, field
from typing import Dict

import nibabel as nib
import numpy as np
import torch
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from totalsegmentator.alignment import as_closest_canonical, undo_canonical
from totalsegmentator.resampling import change_spacing

from tt_totalseg import config
from tt_totalseg.host.sliding_window import sliding_window_logits
from tt_totalseg.reference.model import PatchForward, ReferenceBundle


@dataclass
class Prepared:
    data: np.ndarray                 # [1, X', Y', Z'] float32, normalized, nnU-Net axis order, cropped
    properties: dict                 # nnU-Net properties (crop bbox, shapes, spacing, affines)
    img_orig: nib.Nifti1Image        # caller's image, for undo_canonical
    img_canonical: nib.Nifti1Image   # canonical, original resolution, for the resample back
    timings_s: Dict[str, float] = field(default_factory=dict)


def _nifti_roundtrip(img: nib.Nifti1Image) -> nib.Nifti1Image:
    """Upstream saves the resampled image to s01_0000.nii.gz and nnU-Net reloads it. Header float32
    casts of the affine happen in that roundtrip, so it is reproduced in memory."""
    return nib.Nifti1Image.from_bytes(img.to_bytes())


def _read_like_nnunet(img: nib.Nifti1Image):
    """NibabelIOWithReorient.read_images for one in-memory image."""
    original_affine = img.affine
    reoriented = img.as_reoriented(io_orientation(original_affine))
    props = {
        "nibabel_stuff": {"original_affine": original_affine, "reoriented_affine": reoriented.affine},
        "spacing": [float(i) for i in reoriented.header.get_zooms()[::-1]],
    }
    data = np.vstack([reoriented.get_fdata().transpose((2, 1, 0))[None]], dtype=np.float32, casting="unsafe")
    return data, props


def _write_like_nnunet(seg: np.ndarray, props: dict) -> nib.Nifti1Image:
    """NibabelIOWithReorient.write_seg, returning the image instead of saving it."""
    seg = seg.transpose((2, 1, 0)).astype(np.uint8 if np.max(seg) < 255 else np.uint16, copy=False)
    seg_nib = nib.Nifti1Image(seg, affine=props["nibabel_stuff"]["reoriented_affine"])
    from_canonical = ornt_transform(axcodes2ornt("RAS"), io_orientation(props["nibabel_stuff"]["original_affine"]))
    return _nifti_roundtrip(seg_nib.as_reoriented(from_canonical))


def preprocess(img_orig: nib.Nifti1Image, bundle: ReferenceBundle) -> Prepared:
    t = {}
    t0 = time.perf_counter()
    if img_orig.ndim != 3:
        raise ValueError(f"expected a 3D CT, got shape {img_orig.shape}")
    img_in = nib.Nifti1Image(img_orig.get_fdata(), img_orig.affine)
    img_can = as_closest_canonical(img_in)
    spacing = [config.TARGET_SPACING_MM] * 3
    img_rsp = change_spacing(img_can, spacing, order=config.INPUT_RESAMPLING_ORDER, dtype=np.int32, nr_cpus=1)
    img_rsp = _nifti_roundtrip(img_rsp)
    t["resample_in"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    data, props = _read_like_nnunet(img_rsp)
    pre = DefaultPreprocessor(verbose=False)
    data, _, props = pre.run_case_npy(data, None, props, bundle.plans_manager, bundle.configuration_manager,
                                      bundle.dataset_json)
    t["nnunet_preprocess"] = time.perf_counter() - t0
    return Prepared(np.ascontiguousarray(data, dtype=np.float32), props, img_orig, img_can, t)


def postprocess(logits: torch.Tensor, prep: Prepared, bundle: ReferenceBundle) -> nib.Nifti1Image:
    t0 = time.perf_counter()
    logits_np = logits.cpu().detach().numpy()
    label_manager = bundle.plans_manager.get_label_manager(bundle.dataset_json)
    seg = convert_predicted_logits_to_segmentation_with_correct_shape(
        logits_np, bundle.plans_manager, bundle.configuration_manager, label_manager, prep.properties,
        return_probabilities=False)
    img_pred = _write_like_nnunet(seg, prep.properties)
    img_pred = change_spacing(img_pred, [config.TARGET_SPACING_MM] * 3, prep.img_canonical.shape, order=0,
                              dtype=np.uint8, nr_cpus=1, force_affine=prep.img_canonical.affine)
    img_pred = undo_canonical(img_pred, prep.img_orig)
    out = nib.Nifti1Image(img_pred.get_fdata().astype(np.uint8), img_pred.affine)
    prep.timings_s["postprocess"] = time.perf_counter() - t0
    return out


def segment(img: nib.Nifti1Image, bundle: ReferenceBundle, patch_forward: PatchForward,
            accum_dtype: torch.dtype = torch.half):
    """Full `--task total --fast` inference. Returns (uint8 label image in input geometry, Prepared)."""
    prep = preprocess(img, bundle)
    t0 = time.perf_counter()
    logits = sliding_window_logits(torch.from_numpy(prep.data), patch_forward, bundle.patch_size,
                                   bundle.num_classes, config.TILE_STEP_SIZE, config.USE_GAUSSIAN, accum_dtype)
    prep.timings_s["network_sliding_window"] = time.perf_counter() - t0
    return postprocess(logits, prep, bundle), prep
