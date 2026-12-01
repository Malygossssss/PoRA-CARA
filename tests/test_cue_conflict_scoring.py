from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from cue_conflict.protocol import DELTA_BASELINE
from cue_conflict.scoring import (ComparisonIndex, check_stage_roundtrip, delta_metrics, evaluate_candidate,
                                  frozen_state_digest, rank_comparison)
from evaluation.evaluate_utils import PerformanceMeter, get_output
from kernel_stage_search.cli import load_config
from kernel_stage_search.protocol import TASKS

from test_cue_conflict_pairs import ToyDataset, plan_fixture


BASELINE = Path(__file__).resolve().parents[1] / "configs/stage_ablation/swin_t/resolved_baseline.yaml"


class ToyBackbone(nn.Module):
    def set_shared_lora_enabled(self, stage, enabled):
        self.shared_lora_enabled = enabled


class ToyHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, stages):
        return stages[0][:, :1].expand(-1, self.channels, -1, -1)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = ToyBackbone()
        self.decoders = nn.Module()
        self.decoders.decoders = nn.ModuleDict({task: ToyHead(count) for task, count in
                                              zip(TASKS, (21, 3, 1, 7))})
        self.register_buffer("state", torch.tensor(1.))
        self.register_buffer("runtime_state", torch.tensor(2.), persistent=False)
        self.calls = 0

    def forward(self, images):
        self.calls += 1
        value = {"B": 1., "P": 2., "G": 3.}[self.backbone.stage_ablation_modes[0]]
        features = images[:, :2] * 0 + self.state * value
        return {task: self.decoders.decoders[task]([features] * 4) for task in TASKS}


class ScoringTests(unittest.TestCase):
    def test_rank_values_and_equal_task_weights(self):
        np.testing.assert_array_equal(rank_comparison([2., 1., 0.], [1., 1., 1.]), [1., 0.5, 0.])
        plan, _ = plan_fixture()
        values = np.asarray([1. if row["task"] == "semseg" else 0. for row in plan["records"]])
        layout = ComparisonIndex.from_plan(plan, 32, 0.95, 0)
        self.assertEqual(layout.summarize(values)["auc"], 0.25)
        self.assertEqual(layout.weights.sum(axis=1).tolist(), [len(plan["image_ids"])] * 32)
        duplicate = values.astype(bool)
        more = {**plan, "records": [*plan["records"], *(row for row in plan["records"] if row["task"] == "semseg")]}
        larger = ComparisonIndex.from_plan(more, 32, 0.95, 0)
        self.assertEqual(larger.summarize(np.r_[values, values[duplicate]])["auc"], 0.25)
        np.testing.assert_array_equal(layout.weights, larger.weights)

    def test_frozen_metrics_batch_one_and_multiple_share_one_forward_per_batch(self):
        config = load_config(BASELINE)
        dataset = ToyDataset()
        plan, _ = plan_fixture(dataset)
        layout = ComparisonIndex.from_plan(plan, 32, 0.95, 0)
        model = ToyModel().eval()
        state = frozen_state_digest(model)
        one = evaluate_candidate(model, config, dataset, plan, layout, "BBBB", "cpu", 1, DELTA_BASELINE)
        self.assertEqual(model.calls, 3)
        several = evaluate_candidate(model, config, dataset, plan, layout, "BBBB", "cpu", 2, DELTA_BASELINE)
        self.assertEqual(model.calls, 5)
        for key in ("conflict", "random", "frozen_delta_m"):
            self.assertEqual(one[key], several[key])
        self.assertEqual(one["conflict"]["auc"], 0.5)
        self.assertEqual(one["conflict"]["tie_rate"], 1.0)
        diagnostic = check_stage_roundtrip(model, config, dataset, plan, "cpu", 2)
        self.assertTrue(diagnostic["repeated_bbbb_identical"])
        self.assertEqual(diagnostic["differences_from_first_bbbb"][0]["tasks"]["sal"]["feature_max_abs"], [1.] * 4)
        self.assertEqual(diagnostic["differences_from_first_bbbb"][1]["tasks"]["semseg"]["logit_max_abs"], 2.)
        self.assertEqual(frozen_state_digest(model), state)
        model.runtime_state.zero_()
        self.assertNotEqual(frozen_state_digest(model), state)

    def test_saliency_output_and_meter_preserve_batch_and_ignore_labels(self):
        logits = torch.tensor([[[[20., -20., 20.]]], [[[20., 20., -20.]]]])
        gt = torch.tensor([[[[1., 0., 255.]]], [[[0., 1., 1.]]]])
        config = SimpleNamespace(TASKS=["sal"])
        single, batch = [PerformanceMeter(config, "PASCALContext") for _ in range(2)]
        for i in range(2):
            output = get_output(logits[i:i + 1], "sal")
            self.assertEqual(output.shape, (1, 1, 3))
            single.update({"sal": output}, {"sal": gt[i:i + 1]})
        batch.update({"sal": get_output(logits, "sal")}, {"sal": gt})
        self.assertEqual(single.get_score(False), batch.get_score(False))
        self.assertAlmostEqual(batch.get_score(False)["sal"]["mIoU"], (1 + 1 / 3) / 2)

    def test_delta_units_and_negative_direction_for_normals(self):
        metrics = {"semseg_miou": 0.6721, "human_miou": 0.6193, "saliency_miou": 0.6235, "normals_mean": 8.985}
        delta = delta_metrics(metrics, DELTA_BASELINE)
        self.assertAlmostEqual(delta["delta_m_percent"], 12.5)
        self.assertAlmostEqual(delta["metrics"]["semseg_miou"], 67.21)
        self.assertEqual(delta["metrics"]["normals_mean"], 8.985)
