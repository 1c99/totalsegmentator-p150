"""Write the nnU-Net v2 architecture blocks the engine tests use to code/tt_totalseg/tests/arch_blocks/.

  .venv/bin/python code/scripts/export_arch_blocks.py

297_3d_fullres / 297_2d come from the pinned Dataset297 plans through nnU-Net's own ConfigurationManager
(old-format plans are converted there). resenc_small is a hand-written ResidualEncoderUNet block with
anisotropic first stages, sized for the simulator, in the shape nnUNetPlannerResEncL emits.
"""
import json
from pathlib import Path

from batchgenerators.utilities.file_and_folder_operations import load_json
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

from tt_totalseg.config import MODEL_DIR, TOTAL_FAST

OUT = Path(__file__).resolve().parents[1] / "tt_totalseg" / "tests" / "arch_blocks"


def block(cm) -> dict:
    return {"network_class_name": cm.network_arch_class_name, "arch_kwargs": cm.network_arch_init_kwargs,
            "_kw_requires_import": list(cm.network_arch_init_kwargs_req_import)}


def main():
    pm = PlansManager(load_json(str(MODEL_DIR / "plans.json")))
    for cfg in ("3d_fullres", "2d"):
        cm = pm.get_configuration(cfg)
        b = block(cm)
        b["_source"] = {"plans": f"{TOTAL_FAST.model_subdir}/plans.json", "plans_sha256": TOTAL_FAST.plans_sha256,
                        "configuration": cfg, "patch_size": list(cm.patch_size)}
        (OUT / f"297_{cfg}.json").write_text(json.dumps(b, indent=1) + "\n")
    resenc = {
        "network_class_name": "dynamic_network_architectures.architectures.unet.ResidualEncoderUNet",
        "arch_kwargs": {
            "n_stages": 4, "features_per_stage": [32, 64, 128, 256], "conv_op": "torch.nn.modules.conv.Conv3d",
            "kernel_sizes": [[1, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]],
            "strides": [[1, 1, 1], [1, 2, 2], [2, 2, 2], [2, 2, 2]],
            "n_blocks_per_stage": [1, 2, 2, 2], "n_conv_per_stage_decoder": [1, 1, 1], "conv_bias": True,
            "norm_op": "torch.nn.modules.instancenorm.InstanceNorm3d", "norm_op_kwargs": {"eps": 1e-05, "affine": True},
            "dropout_op": None, "dropout_op_kwargs": None, "nonlin": "torch.nn.LeakyReLU", "nonlin_kwargs": {"inplace": True}},
        "_kw_requires_import": ["conv_op", "norm_op", "dropout_op", "nonlin"],
        "_source": {"hand_written": "ResidualEncoderUNet test block, anisotropic kernel and stride in early stages"},
    }
    (OUT / "resenc_small.json").write_text(json.dumps(resenc, indent=1) + "\n")
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
