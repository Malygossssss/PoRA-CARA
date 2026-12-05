import copy
from pathlib import Path
import unittest

import numpy as np
import torch
import yaml

from cue_conflict.calibration import training_iqr
from cue_conflict.pairs import (CELLS, CHANGED, MEAN, STABLE, STD, LatticePairs, _draw_image_matches,
                                build_matched_plan, build_random_control, classify_pair, fit_contrast_bins)
from cue_conflict.scoring import contrast_diagnostic


PARTNERS = {"semseg": "human_parts", "human_parts": "semseg", "normals": "sal", "sal": "normals"}


def settings_fixture():
    path = Path(__file__).resolve().parents[1] / "configs/cue_conflict/swin_t_pascal.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["matching"].update(gaps=[2], directions=["horizontal"], comparisons_per_cell=6,
                              min_images_per_cell=2, max_comparisons_per_image_cell=2,
                              contrast_samples_per_image_gap=64)
    config["scoring"].update(device="cpu", batch_size=2, bootstrap_replicates=32)
    return config


class ToyDataset:
    def __init__(self, names=("a", "b", "c")):
        self.im_ids = list(names)
        a = np.repeat([1, 2, 1, 1, 1, 2, 1], 4)[None, :].repeat(4, axis=0)
        b = np.repeat([1, 1, 2, 1, 1, 2, 2], 4)[None, :].repeat(4, axis=0)
        normals = np.stack((a == 1, a == 2, np.zeros_like(a)))
        self.sample = {"image": torch.zeros(3, *a.shape), "semseg": torch.from_numpy(a[None]).double(),
                       "human_parts": torch.from_numpy(b[None]).double(), "sal": torch.from_numpy(b[None] - 1).double(),
                       "normals": torch.from_numpy(normals).double()}

    def __getitem__(self, index):
        return {**copy.deepcopy(self.sample), "meta": {"image": self.im_ids[index]}}


def plan_fixture(dataset=None):
    dataset = ToyDataset() if dataset is None else dataset
    settings = settings_fixture()["matching"]
    bins = fit_contrast_bins(dataset, dataset.im_ids, settings)
    return build_matched_plan(dataset, dataset.im_ids, PARTNERS, settings, bins)


class PairTests(unittest.TestCase):
    def test_gap_iqr_comes_from_the_archived_training_bin_quartiles(self):
        bins = {"8": {"edges": [.0625, .125, .25, .375]}, "16": {"edges": [.0625, .25, .375, .75]}}
        self.assertEqual(training_iqr(bins, {"contrast_quantiles": [.1, .25, .5, .75]}), {"8": .25, "16": .5})

    def test_bounds_both_replacements_and_keeps_unmatched_controls_out(self):
        indices = np.arange(6)
        lattice = LatticePairs((indices, indices), (indices, indices + 1), np.array([.10, .11, .30, .50, .51, .80]),
                               {"semseg": np.array([CHANGED, STABLE, CHANGED, CHANGED, STABLE, STABLE]),
                                "human_parts": np.array([STABLE, CHANGED, CHANGED, CHANGED, STABLE, STABLE])},
                               "horizontal", 1)

        class FirstDraw:
            def choice(self, pool):
                return pool[0]

            def integers(self, size):
                self.size = size
                return 0

        rng = FirstDraw()  # Force the ordinary sampler to use its exact sparse fallback.
        used = (set(), set())
        options = {"replace_positive": True, "replace_negative": True, "used": used, "tolerance": .02}
        result = build_random_control(lattice, "semseg", "human_parts", 0, 1, np.array([0, 2, 3]), np.array([1, 4, 5]),
                                      rng, **options)
        self.assertEqual(rng.size, 1)
        self.assertEqual([result[role]["points"][0][0] for role in ("positive", "distractor")], [3, 4])
        self.assertEqual(result["positive"]["partner_relation"], "changed")
        self.assertEqual(result["distractor"]["partner_relation"], "stable")
        self.assertEqual(used, ({3}, {4}))
        self.assertIsNone(build_random_control(lattice, "semseg", "human_parts", 0, 1, np.array([0, 2, 3]),
                                               np.array([1, 4, 5]), rng, **options))
        self.assertEqual(used, ({3}, {4}))

    def test_bounded_image_draw_rejects_unmatched_pairs_and_shares_texture_rows(self):
        indices = np.arange(4)
        lattice = LatticePairs((indices, indices), (indices, indices + 2), np.array([.10, .16, .11, .90]),
                               {task: np.array([CHANGED, CHANGED, STABLE, STABLE])
                                for task in ("semseg", "human_parts")}, "horizontal", 2)
        entry = (lattice, 0, np.array([0, 1]), np.array([0, 1]), np.array([2, 3]), {True: (2, np.array([2, 3]))})
        rows = _draw_image_matches("scene", ("semseg", "shared", "texture"), "human_parts", [entry], 2,
                                   np.random.default_rng(0), {"2": .02})
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertTrue(row["conflict"]["distractor"]["interior_texture"])
        for role in ("positive", "distractor"):
            self.assertEqual(row["conflict"][role]["points"], row["random"][role]["points"])
        self.assertLessEqual(abs(row["contrast_difference"]["conflict"]), .02)

    def test_bounded_complete_plan_keeps_quotas_and_is_reproducible(self):
        dataset = ToyDataset()
        settings = settings_fixture()
        matching = settings["matching"]
        bins = fit_contrast_bins(dataset, dataset.im_ids, matching)
        args = (dataset, dataset.im_ids, PARTNERS, matching, bins)
        plan, report = build_matched_plan(*args, tolerance_by_gap={"2": 0.0})
        self.assertEqual(build_matched_plan(*args, tolerance_by_gap={"2": 0.0}), (plan, report))
        self.assertTrue(report["quota_complete"])
        self.assertEqual(len(plan["records"]), 16 * matching["comparisons_per_cell"])
        self.assertEqual(contrast_diagnostic(plan, settings["scoring"], 0)["separated_arms"], [])
        for row in plan["records"]:
            self.assertEqual(list(row["contrast_difference"].values()), [0.0, 0.0])

    def test_head_torso_and_outline_change_roles(self):
        labels = {"semseg": np.array([[15, 15, 0, 255]]), "human_parts": np.array([[1, 2, 0, 0]])}
        self.assertEqual(classify_pair("human_parts", "semseg", labels, (0, 0), (0, 1)), ("changed", "stable"))
        self.assertEqual(classify_pair("semseg", "human_parts", labels, (0, 0), (0, 1)), ("stable", "changed"))
        self.assertEqual(classify_pair("semseg", "human_parts", labels, (0, 1), (0, 2)), ("changed", "changed"))
        self.assertEqual(classify_pair("semseg", "human_parts", labels, (0, 2), (0, 3)), ("invalid", "stable"))
        labels["human_parts"][:] = 255
        self.assertEqual(classify_pair("human_parts", "semseg", labels, (0, 0), (0, 1)), ("invalid", "stable"))

    def test_normals_inclusive_angles_and_invalid_vectors(self):
        angles = np.deg2rad([0, 10, 20, 30, 90, 90, 90])
        normals = np.stack((np.cos(angles), np.sin(angles), np.zeros(len(angles))))[:, None] * 5
        normals[:, 0, 4] = 0
        normals[:, 0, 5] = 255
        normals[2, 0, 6] = np.nan
        labels = {"normals": normals, "sal": np.zeros((1, len(angles)))}
        expected = ("stable", "ambiguous", "changed", "invalid", "invalid", "invalid")
        self.assertEqual([classify_pair("normals", "sal", labels, (0, 0), (0, col))[0]
                          for col in range(1, len(angles))], list(expected))

    def test_reproducible_controls_quotas_and_rgb_at_chance(self):
        plan, coverage = plan_fixture()
        self.assertEqual((plan, coverage), plan_fixture())
        self.assertTrue(coverage["quota_complete"])
        self.assertEqual(len(coverage["cells"]), 16)
        self.assertEqual(len(plan["records"]), 6 * len(CELLS))
        self.assertEqual(len({row["record_id"] for row in plan["records"]}), len(plan["records"]))
        for row in plan["records"]:
            _, kind, negative = row["cell"]
            for role, target, replace in (("positive", "changed", kind == "unique"),
                                          ("distractor", "stable", negative == "partner")):
                control, original = (row[arm][role] for arm in ("random", "conflict"))
                self.assertEqual(control["target_relation"], target)
                self.assertEqual(control["replaced"], replace)
                self.assertEqual(control["points"] == original["points"], not replace)
                self.assertNotEqual(control["partner_relation"], "invalid")
                self.assertEqual(control["points"][1][1] - control["points"][0][1], row["gap"])
        for key, cell in coverage["cells"].items():
            self.assertGreaterEqual(cell["independent_images"], 2)
            self.assertLessEqual(max(cell["image_counts"].values()), 2)
            if key.endswith("/texture"):
                self.assertGreaterEqual(cell["interior_texture_fraction"], 0.5)
        diagnostic = contrast_diagnostic(plan, settings_fixture()["scoring"], 0)
        self.assertEqual([arm["auc"] for arm in diagnostic["arms"].values()], [0.5, 0.5])
        self.assertEqual(diagnostic["separated_arms"], [])

    def test_stripes_are_interior_and_ignore_holes_break_the_line(self):
        dataset = ToyDataset()
        # All task labels are constant in the left four columns, where the strong stripe sits.
        rgb = np.broadcast_to(np.r_[0., 0., 1., 1., np.zeros(24)], (3, 4, 28)).copy()
        dataset.sample["image"] = torch.tensor((rgb - MEAN) / STD)
        settings = {**settings_fixture()["matching"], "gaps": [2], "comparisons_per_cell": 1}
        bins = {"2": {"edges": [], "ranges": [[0, 2]], "texture_minimum": 0.5}}
        plan, _ = build_matched_plan(dataset, dataset.im_ids, PARTNERS, settings, bins)
        interiors = [row for row in plan["records"] if row["conflict"]["distractor"]["interior_texture"]]
        self.assertTrue(interiors)
        for row in interiors:
            texture = row["conflict"]["distractor"]
            self.assertGreaterEqual(texture["contrast"], 0.5)
            (y, left), (_, right) = texture["points"]
            for x in range(left + 1, right + 1):
                self.assertEqual(classify_pair(row["task"], row["partner"], dataset.sample, (y, left), (y, x)),
                                 ("stable", "stable"))
        dataset.sample["human_parts"][:] = 255
        _, coverage = build_matched_plan(dataset, dataset.im_ids, PARTNERS, settings, bins)
        self.assertFalse(coverage["quota_complete"])
        self.assertEqual(coverage["cells"]["semseg/unique/texture"]["selected"], 0)
