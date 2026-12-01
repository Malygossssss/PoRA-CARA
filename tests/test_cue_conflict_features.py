from types import SimpleNamespace
import unittest

import torch
from torch import nn

from cue_conflict.features import capture_decoder_inputs, multiscale_pair_distances


class Head(nn.Module):
    def forward(self, stages):
        return stages[0]


class FeatureTests(unittest.TestCase):
    def test_pixel_center_bilinear_border_and_equal_stage_weight(self):
        stage = torch.tensor([[[[1., 0.]], [[0., 1.]]]])
        constant = torch.tensor([[[[1.]], [[2.]], [[3.]]]])
        stages = [stage, constant, constant, constant]
        values = multiscale_pair_distances(stages, 0, [[[0, 0], [0, 3]], [[0, 0], [0, 1]]], (1, 4))
        expected = torch.tensor([0.25, (1 - 0.75 / (0.75 ** 2 + 0.25 ** 2) ** 0.5) / 4])
        torch.testing.assert_close(values, expected)
        with self.assertRaisesRegex(ValueError, "outside"):
            multiscale_pair_distances(stages, 0, [[[0, 0], [0, 4]]], (1, 4))

    def test_hook_rejects_duplicate_missing_and_cleans_up_on_failure(self):
        head = Head()
        model = SimpleNamespace(decoders=SimpleNamespace(decoders={"sal": head}))
        stages = [torch.zeros(1, 2, 1, 1)] * 4
        with capture_decoder_inputs(model, ("sal",)) as captured:
            head(stages)
            self.assertIs(captured["sal"][2], stages[2])
        self.assertFalse(head._forward_pre_hooks)
        with self.assertRaisesRegex(ValueError, "more than once"), capture_decoder_inputs(model, ("sal",)):
            head(stages)
            head(stages)
        self.assertFalse(head._forward_pre_hooks)
        with self.assertRaisesRegex(ValueError, "Missing decoder"), capture_decoder_inputs(model, ("sal",)):
            pass
        self.assertFalse(head._forward_pre_hooks)
        with self.assertRaisesRegex(RuntimeError, "head failure"), capture_decoder_inputs(model, ("sal",)):
            raise RuntimeError("head failure")
        self.assertFalse(head._forward_pre_hooks)
