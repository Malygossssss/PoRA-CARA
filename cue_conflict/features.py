"""Load the formal C0 and sample the task decoder inputs in label coordinates."""

from contextlib import contextmanager
import logging

import torch
import torch.nn.functional as F

from kernel_stage_search.protocol import TASKS


def load_c0_model(config, device, *, freeze=True):
    from models import build_model, build_mtl_model
    from stage_ablation import configure_stage_ablation
    from utils import load_checkpoint

    candidate = config.clone()
    candidate.defrost()
    candidate.TRAIN.USE_CHECKPOINT = False
    candidate.freeze()
    model = build_mtl_model(build_model(candidate), candidate)
    configure_stage_ablation(model, candidate)
    load_checkpoint(candidate, model, None, None, None, logging.getLogger(__name__), quiet=True,
                    initialization_path=candidate.MODEL.INIT_CHECKPOINT)
    if freeze:
        model.requires_grad_(False)
    return model.to(device=device, dtype=torch.float32).eval()


@contextmanager
def capture_decoder_inputs(model, tasks=TASKS):
    maps, handles = {}, []

    def capture(task):
        def hook(module, args):
            if task in maps:
                raise ValueError(f"Decoder was called more than once: {task}")
            if len(args) != 1 or not isinstance(args[0], (tuple, list)) or len(args[0]) != 4:
                raise ValueError(f"Decoder must receive four task feature maps: {task}")
            if any(not isinstance(stage, torch.Tensor) or stage.ndim != 4 for stage in args[0]):
                raise ValueError(f"Expected [B,C,H,W] decoder input: {task}")
            maps[task] = tuple(args[0])
        return hook

    try:
        for task in tasks:
            handles.append(model.decoders.decoders[task].register_forward_pre_hook(capture(task)))
        yield maps
        if maps.keys() != set(tasks):
            raise ValueError(f"Missing decoder call(s): {sorted(set(tasks) - maps.keys())}")
    finally:
        for handle in handles:
            handle.remove()
        maps.clear()


def multiscale_pair_distances(stages, batch_index, points, label_shape):
    """Return one distance per pair of label pixel centers at the four input scales."""
    height, width = label_shape
    coords = stages[0].new_tensor(points)
    if (coords.ndim != 3 or coords.shape[1:] != (2, 2) or len(stages) != 4
            or any(stage.shape[0] != stages[0].shape[0] for stage in stages)
            or not 0 <= batch_index < stages[0].shape[0]):
        raise ValueError("Expected four aligned feature maps and [pairs,2,2] label coordinates")
    if ((coords < 0) | (coords >= coords.new_tensor([height, width]))).any():
        raise ValueError("Pair coordinate outside transformed label geometry")
    # Invert the align_corners=False feature-to-label resize at each label pixel center.
    grid = (2 * (coords.flip(-1) + 0.5) / coords.new_tensor([width, height]) - 1).reshape(1, -1, 1, 2)
    distances = []
    for stage in stages:
        sampled = F.grid_sample(stage[batch_index:batch_index + 1], grid, mode="bilinear",
                                padding_mode="border", align_corners=False)[0, :, :, 0].T
        if not torch.isfinite(sampled).all():
            raise ValueError("Non-finite sampled decoder features")
        vectors = F.normalize(sampled, p=2, dim=-1, eps=1e-8).reshape(-1, 2, sampled.shape[-1])
        distances.append((vectors[:, 0] - vectors[:, 1]).square().sum(dim=-1) / 2)
    return torch.stack(distances).mean(dim=0)
