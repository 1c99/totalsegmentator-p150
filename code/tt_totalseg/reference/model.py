"""fp32 CPU golden: the upstream PlainConvUNet built from the pinned plans.json and checkpoint.

The network class comes from dynamic_network_architectures exactly as nnU-Net builds it at
inference time (deep supervision off). Nothing here reimplements the network.
"""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, List

import torch

from tt_totalseg.config import MODEL_DIR

if TYPE_CHECKING:
    from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager

PatchForward = Callable[[torch.Tensor], torch.Tensor]
"""[1, 1, 112, 112, 128] float32 normalized CT tile -> [1, 118, 112, 112, 128] float32 logits."""


@dataclass
class ReferenceBundle:
    network: torch.nn.Module
    plans_manager: "PlansManager"
    configuration_manager: "ConfigurationManager"
    dataset_json: dict

    @property
    def patch_size(self) -> List[int]:
        return list(self.configuration_manager.patch_size)

    @property
    def num_classes(self) -> int:
        return self.plans_manager.get_label_manager(self.dataset_json).num_segmentation_heads


def set_deterministic(num_threads: int = 8) -> None:
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(num_threads)


def load_reference(model_dir=MODEL_DIR) -> ReferenceBundle:
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    plans_manager = PlansManager(load_json(str(model_dir / "plans.json")))
    dataset_json = load_json(str(model_dir / "dataset.json"))
    ckpt = torch.load(model_dir / "fold_0" / "checkpoint_final.pth", map_location="cpu", weights_only=False)
    cm = plans_manager.get_configuration(ckpt["init_args"]["configuration"])
    num_out = plans_manager.get_label_manager(dataset_json).num_segmentation_heads
    net = get_network_from_plans(
        cm.network_arch_class_name, cm.network_arch_init_kwargs, cm.network_arch_init_kwargs_req_import,
        determine_num_input_channels(plans_manager, cm, dataset_json), num_out,
        allow_init=False, deep_supervision=False,
    )
    net.load_state_dict(ckpt["network_weights"])
    net = net.to(dtype=torch.float32, device="cpu").eval()
    return ReferenceBundle(net, plans_manager, cm, dataset_json)


def make_patch_forward(network: torch.nn.Module, dtype: torch.dtype = torch.float32) -> PatchForward:
    """Backend `cpu_fp32` (dtype=float32) or `cpu_bf16` (dtype=bfloat16).

    cpu_bf16 is emulated: weights are rounded to bf16 once, and every leaf op's input and output is
    rounded to bf16, while the arithmetic inside an op stays fp32. That is the TTNN contract with
    bf16 tensors and fp32_dest_acc_en=True. Native torch bf16 conv3d is not used because on this CPU
    build it runs ~100x slower than fp32 (eval/logs/bench_cpu_bf16_conv3d.log)."""
    if dtype == torch.float32:
        net = network
    elif dtype == torch.bfloat16:
        net = bf16_emulated_network(network)
    else:
        raise ValueError(f"unsupported dtype {dtype}")

    @torch.inference_mode()
    def forward(x: torch.Tensor) -> torch.Tensor:
        return net(x.float())

    return forward


def _round_bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).float()


def bf16_emulated_network(network: torch.nn.Module) -> torch.nn.Module:
    import copy
    net = copy.deepcopy(network)
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(_round_bf16(p))
    for m in net.modules():
        if next(m.children(), None) is None:
            m.register_forward_pre_hook(lambda mod, args: tuple(_round_bf16(a) for a in args))
            m.register_forward_hook(lambda mod, args, out: _round_bf16(out))
    return net


def stage_names(network: torch.nn.Module) -> Dict[str, torch.nn.Module]:
    """Named major blocks, in execution order. These are the per-stage PCC checkpoints."""
    named = {}
    if getattr(network.encoder, "stem", None) is not None:
        named["stem"] = network.encoder.stem
    for i, st in enumerate(network.encoder.stages):
        named[f"enc{i}"] = st
    dec = network.decoder
    for i in range(len(dec.stages)):
        named[f"dec{i}.up"] = dec.transpconvs[i]
        named[f"dec{i}"] = dec.stages[i]
    named["logits"] = dec.seg_layers[-1]
    return named


@torch.inference_mode()
def forward_with_stages(network: torch.nn.Module, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {"input": x.clone()}
    handles = []
    for name, mod in stage_names(network).items():
        handles.append(mod.register_forward_hook(lambda m, i, o, name=name: out.__setitem__(name, o.detach().clone())))
    try:
        final = network(x)
    finally:
        for h in handles:
            h.remove()
    assert torch.equal(final, out["logits"]), "logits hook must equal network output"
    return out
