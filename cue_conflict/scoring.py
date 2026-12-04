"""Matched AUC, image-cluster bootstrap, and full-image frozen task metrics."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import time

import numpy as np
import torch

from compute_delta_m import compute_delta_m
from evaluation.evaluate_utils import PerformanceMeter, get_output
from kernel_stage_search.checkpoint import state_digest
from kernel_stage_search.data import index_by_id, sample_fingerprint, valid_labels
from kernel_stage_search.policy import temporary_stage_modes
from kernel_stage_search.protocol import TASKS, content_hash
from kernel_stage_search.reporting import UNITS

from .features import capture_decoder_inputs, multiscale_pair_distances
from .pairs import CELLS, DISTRACTORS, POSITIVES
from .protocol import DELTA_TASKS


ARMS = ("conflict", "random")
ROLES = ("positive", "distractor")
METRIC_KEYS = {"semseg": "semseg_miou", "human_parts": "human_miou", "sal": "saliency_miou", "normals": "normals_mean"}


def rank_comparison(positive, distractor):
    positive, distractor = np.asarray(positive), np.asarray(distractor)
    if not (np.isfinite(positive).all() and np.isfinite(distractor).all()):
        raise ValueError("Matched AUC requires finite values")
    return (positive > distractor).astype(np.float64) + 0.5 * (positive == distractor)


@dataclass
class ComparisonIndex:
    cell_keys: tuple
    cell_indices: np.ndarray
    image_indices: np.ndarray
    counts: np.ndarray
    weights: np.ndarray
    confidence: float

    @classmethod
    def from_plan(cls, plan, bootstrap_replicates, confidence, seed):
        records, images = plan["records"], plan["image_ids"]
        if not images or not records or len(set(images)) != len(images):
            raise ValueError("Cannot score an empty or duplicated image plan")
        cell_keys = tuple("/".join(cell) for cell in CELLS)
        cell_lookup = {key: i for i, key in enumerate(cell_keys)}
        image_lookup = {key: i for i, key in enumerate(images)}
        cells = np.array([cell_lookup["/".join(row["cell"])] for row in records])
        image_indices = np.array([image_lookup[row["image_id"]] for row in records])
        counts = np.zeros((len(images), len(cell_keys)), dtype=np.int64)
        np.add.at(counts, (image_indices, cells), 1)
        if (counts.sum(axis=0) == 0).any() or (counts.sum(axis=1) == 0).any():
            raise ValueError("Bootstrap needs all quota cells and the exact union of their images")
        # Resample whole images from the shared image union. Redraw if a replicate omits a cell.
        rng = np.random.default_rng(seed)
        weights = np.empty((bootstrap_replicates, len(images)), dtype=np.int64)
        probabilities = np.full(len(images), 1 / len(images))
        filled = 0
        while filled < len(weights):
            draws = rng.multinomial(len(images), probabilities, size=max(128, len(weights) - filled))
            valid = draws[((draws @ counts) > 0).all(axis=1)][:len(weights) - filled]
            weights[filled:filled + len(valid)] = valid
            filled += len(valid)
        return cls(cell_keys, cells, image_indices, counts, weights, confidence)

    def _interval(self, scores):
        tail = (1 - self.confidence) / 2
        return np.quantile(scores, [tail, 1 - tail]).tolist()

    def summarize(self, values):
        values = np.asarray(values)
        if values.shape != self.cell_indices.shape or not np.isin(values, (0, 0.5, 1)).all():
            raise ValueError("Each locked comparison needs one AUC contribution")
        totals = np.zeros_like(self.counts, dtype=float)
        np.add.at(totals, (self.image_indices, self.cell_indices), values)
        means = totals.sum(axis=0) / self.counts.sum(axis=0)
        resampled = (self.weights @ totals) / (self.weights @ self.counts)
        cells, tasks = {}, {}
        for i, key in enumerate(self.cell_keys):
            cell_values = values[self.cell_indices == i]
            counts = {"wins": int(np.sum(cell_values == 1)), "ties": int(np.sum(cell_values == 0.5)),
                      "losses": int(np.sum(cell_values == 0))}
            cells[key] = {"auc": float(means[i]), "interval": self._interval(resampled[:, i]), **counts,
                          "tie_rate": counts["ties"] / len(cell_values)}
        shaped = means.reshape(len(TASKS), len(POSITIVES), len(DISTRACTORS))
        boot_shaped = resampled.reshape(-1, *shaped.shape)
        for i, task in enumerate(TASKS):
            tasks[task] = {"auc": float(shaped[i].mean()), "interval": self._interval(boot_shaped[:, i].mean(axis=(1, 2))),
                           **{f"{kind}_auc": float(shaped[i, j].mean()) for j, kind in enumerate(POSITIVES)},
                           **{f"{kind}_interval": self._interval(boot_shaped[:, i, j].mean(axis=1))
                              for j, kind in enumerate(POSITIVES)}}
        return {"auc": float(shaped.mean()), "interval": self._interval(resampled.mean(axis=1)),
                "tie_rate": float(np.mean(values == 0.5)), "comparisons": len(values), "cells": cells, "tasks": tasks}


def contrast_diagnostic(plan, scoring, seed, *, quota_complete=True):
    """Score RGB contrast with the same comparison rule before any model forward."""
    records = plan["records"]
    observed = {arm: rank_comparison([row[arm]["positive"]["contrast"] for row in records],
                                    [row[arm]["distractor"]["contrast"] for row in records]) for arm in ARMS}
    per_cell = {arm: {"/".join(cell): float(values[mask].mean()) if any(mask) else None
                      for cell in CELLS for mask in [np.array([row["cell"] == list(cell) for row in records], dtype=bool)]}
                for arm, values in observed.items()}
    complete_cells = all(value is not None for value in per_cell["conflict"].values())
    if not (quota_complete and complete_cells):
        return {"complete_cells": complete_cells, "cells": per_cell, "separated_arms": []}
    layout = ComparisonIndex.from_plan(plan, scoring["bootstrap_replicates"], scoring["bootstrap_confidence"], seed)
    summary = {arm: layout.summarize(values) for arm, values in observed.items()}
    return {"complete_cells": True, "arms": summary, "separated_arms": [arm for arm, report in summary.items()
                                                                          if not report["interval"][0] <= 0.5 <= report["interval"][1]]}


def delta_metrics(raw_metrics, reference):
    if set(raw_metrics) != UNITS.keys():
        raise ValueError("Frozen Delta m requires exactly the four Pascal metrics")
    values = {}
    for name, unit in UNITS.items():
        raw = float(raw_metrics[name])
        if not np.isfinite(raw) or not 0 <= raw <= (1 if unit == "fraction" else 180):
            raise ValueError(f"Invalid raw metric or unit for {name}: {raw}")
        values[name] = raw * 100 if unit == "fraction" else raw
    return {"raw_metrics": raw_metrics, "raw_units": UNITS, "metrics": values,
            "units": {name: "percent" if unit == "fraction" else unit for name, unit in UNITS.items()},
            "delta_m_percent": compute_delta_m(values, reference, list(DELTA_TASKS))}


class FrozenMetrics:
    def __init__(self, config):
        self.meter = PerformanceMeter(config, config.DATA.DBNAME)
        self.valid_pixels = dict.fromkeys(TASKS, 0)

    def update(self, outputs, samples):
        predictions = {task: get_output(outputs[task], task).cpu() for task in TASKS}
        # Preserve image-wise reduction order, especially for the normals angular sum.
        for index, sample in enumerate(samples):
            targets = {task: torch.as_tensor(sample[task]).unsqueeze(0).cpu() for task in TASKS}
            for task, target in targets.items():
                _, valid = valid_labels(task, target[0])
                self.valid_pixels[task] += int(valid.sum())
                if task == "normals" and not valid.all():
                    targets[task] = target.masked_fill(~torch.from_numpy(valid)[None, None], 255)
            self.meter.update({task: prediction[index:index + 1] for task, prediction in predictions.items()}, targets)

    def summarize(self, reference):
        if not all(self.valid_pixels.values()):
            raise ValueError(f"Missing valid full-image labels: {self.valid_pixels}")
        metrics = self.meter.get_score(verbose=False)
        raw = {key: float(metrics[task]["mean" if task == "normals" else "mIoU"]) for task, key in METRIC_KEYS.items()}
        counts = {task: {name: getattr(self.meter.meters[task], name) for name in ("tp", "fp", "fn")}
                  for task in ("semseg", "human_parts")}
        saliency = self.meter.meters["sal"].no_beta
        counts["sal"] = {"images": sum(map(len, saliency.all_jacards)), "thresholds": saliency.mask_thres.tolist(),
                         "jaccard_sums": np.concatenate(saliency.all_jacards).sum(axis=0).tolist()}
        counts["normals"] = dict(self.meter.meters["normals"].v1.eval_dict)
        return {**delta_metrics(raw, reference), "valid_pixels": self.valid_pixels, "metric_counts": counts}


def checked_sample(dataset, indices, plan, name):
    sample = dataset[indices[name]]
    if (str(sample["meta"]["image"]) != name or list(sample["image"].shape[-2:]) != plan["label_shapes"][name]
            or sample_fingerprint(sample) != plan["fingerprints"][name]):
        raise ValueError(f"Transformed sample drift for {name}")
    return sample


def _images_to_device(samples, device):
    return torch.stack([torch.as_tensor(sample["image"]) for sample in samples]).to(device, dtype=torch.float32)


def _append_tensor(digest, tensor):
    contiguous = tensor.detach().cpu().contiguous()
    if not torch.isfinite(contiguous).all():
        raise ValueError("Non-finite model readout")
    digest.update(str(tuple(contiguous.shape)).encode())
    digest.update(contiguous.numpy().tobytes())


def frozen_state_digest(model):
    persistent = model.state_dict().keys()
    extra = hashlib.sha256()
    for name, buffer in model.named_buffers(remove_duplicate=False):
        if name not in persistent:
            extra.update(name.encode())
            extra.update(buffer.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return content_hash([state_digest(model), extra.hexdigest()])


def evaluate_candidate(model, config, dataset, plan, layout, modes, device, batch_size, reference, *, progress=None):
    indices = index_by_id(dataset)
    image_ids = plan["image_ids"]
    grouped = defaultdict(list)
    for index, row in enumerate(plan["records"]):
        grouped[(row["image_id"], row["task"])].append((index, row))
    distances = np.empty((len(plan["records"]), len(ARMS), len(ROLES)), dtype=np.float32)
    metrics, digest = FrozenMetrics(config), hashlib.sha256()
    forward_seconds, forward_calls = 0.0, 0
    device = torch.device(device)
    start = time.perf_counter()
    with temporary_stage_modes(model, config, modes), torch.inference_mode():
        for offset in range(0, len(image_ids), batch_size):
            names = image_ids[offset:offset + batch_size]
            samples = [checked_sample(dataset, indices, plan, name) for name in names]
            images = _images_to_device(samples, device)
            with capture_decoder_inputs(model) as maps:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                started = time.perf_counter()
                forward_calls += 1
                try:
                    outputs = model(images)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                finally:
                    forward_seconds += time.perf_counter() - started
                    if progress is not None:
                        progress.update(forward_calls=forward_calls, forward_seconds=forward_seconds)
                for task in TASKS:
                    _append_tensor(digest, outputs[task])
                    for i, name in enumerate(names):
                        rows = grouped[(name, task)]
                        if not rows:
                            continue
                        pairs = [row[arm][role]["points"] for _, row in rows for arm in ARMS for role in ROLES]
                        values = multiscale_pair_distances(maps[task], i, pairs, plan["label_shapes"][name])
                        distances[[index for index, _ in rows]] = values.cpu().numpy().reshape(len(rows), len(ARMS), len(ROLES))
            metrics.update(outputs, samples)
            del outputs
    _append_tensor(digest, torch.from_numpy(distances))
    scores = {name: layout.summarize(rank_comparison(distances[:, i, 0], distances[:, i, 1]))
              for i, name in enumerate(ARMS)}
    return {**scores, "frozen_delta_m": metrics.summarize(reference), "readout_hash": digest.hexdigest(),
            "cost": {"images": len(image_ids), "forward_calls": forward_calls,
                     "forward_seconds": forward_seconds, "elapsed_seconds": time.perf_counter() - start}}


def check_stage_roundtrip(model, config, dataset, plan, device, batch_size):
    names = plan["image_ids"][:batch_size]
    indices = index_by_id(dataset)
    images = _images_to_device([checked_sample(dataset, indices, plan, name) for name in names], device)
    baseline, differences = {}, []
    start = time.perf_counter()
    with torch.inference_mode():
        for modes in ("BBBB", "PBBB", "GBBB", "BBBB"):
            with temporary_stage_modes(model, config, modes), capture_decoder_inputs(model) as maps:
                outputs = model(images)
                if not baseline:
                    baseline = {task: ([stage.cpu().clone() for stage in maps[task]], outputs[task].cpu().clone())
                                for task in TASKS}
                else:
                    differences.append({"modes": modes, "tasks": {
                        task: {"feature_max_abs": [float((a.cpu() - b).abs().max()) for a, b in zip(maps[task], baseline[task][0])],
                               "logit_max_abs": float((outputs[task].cpu() - baseline[task][1]).abs().max())} for task in TASKS}})
                del outputs
    repeat_identical = all(row["logit_max_abs"] == 0 and not any(row["feature_max_abs"])
                           for row in differences[-1]["tasks"].values())
    return {"sequence": ["BBBB", "PBBB", "GBBB", "BBBB"], "forward_calls": 4, "images_per_forward": len(names),
            "elapsed_seconds": time.perf_counter() - start,
            "image_ids": names, "differences_from_first_bbbb": differences, "repeated_bbbb_identical": repeat_identical}
