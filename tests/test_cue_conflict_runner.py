from pathlib import Path, PurePath
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from cue_conflict import calibration, runner
from cue_conflict.protocol import ALL_MODES, DELTA_BASELINE, KIND, PILOT_MODES, _baseline_hashes
from cue_conflict.scoring import ComparisonIndex, evaluate_candidate
from kernel_stage_search.cli import load_config
from kernel_stage_search.protocol import content_hash, file_hash, make_manifest, read_json, resolved_identity, write_json
from kernel_stage_search.reporting import write_formal_endpoint
from stage_ablation import stage_ablation_metadata
from utils import scale_learning_rates

from test_cue_conflict_pairs import PARTNERS, ToyDataset, plan_fixture, settings_fixture
from test_cue_conflict_scoring import BASELINE, ToyModel


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = ToyDataset()
        self.plan, _ = plan_fixture(self.dataset)
        self.settings = settings_fixture()
        self.baseline_path = self.root / "baseline.yaml"
        c0 = self.root / "c0.pth"
        c0.write_bytes(b"fixture checkpoint")
        self.c0_hash = file_hash(c0)
        baseline = {"BASE": [str(BASELINE)], "MODEL": {"INIT_CHECKPOINT": str(c0), "INIT_CHECKPOINT_SHA256": self.c0_hash}}
        self.baseline_path.write_text(yaml.safe_dump(baseline), encoding="utf-8")
        self.config = load_config(self.baseline_path)
        self.semantic = {"pair_plan_hash": content_hash(self.plan), "c0_hash": self.c0_hash,
                         "identity": resolved_identity(self.config), "independent_images": len(self.plan["image_ids"]),
                         "settings": {key: self.settings[key] for key in ("scoring", "matching")},
                         "delta_baseline": DELTA_BASELINE, "delta_baseline_source": "fixture",
                         "views": {"fit": "meta-train", "score": "meta-val", "formal": "official-val"},
                         "split_counts": {"meta_train_ids": 3, "meta_val_ids": 3}}
        self.manifest = make_manifest(KIND, self.semantic, {"baseline": str(self.baseline_path)})

    def test_baseline_hashes_with_python_38_path_api(self):
        checkout = (self.root / "checkout").resolve()
        checkout.mkdir()
        baseline = checkout / "baseline.yaml"
        parent = checkout / "parent.yaml"
        parent.write_text("BASE: []\n", encoding="utf-8")
        baseline.write_text("BASE: [parent.yaml, ../baseline.yaml]\n", encoding="utf-8")
        with patch("cue_conflict.protocol.PROJECT_ROOT", checkout), \
                patch.object(PurePath, "is_relative_to", side_effect=AttributeError, create=True):
            hashes = _baseline_hashes(baseline)
        self.assertEqual(hashes["baseline.yaml"], file_hash(baseline))
        self.assertEqual(hashes["parent.yaml"], file_hash(parent))
        self.assertEqual(hashes[str(self.baseline_path.resolve())], file_hash(self.baseline_path))

    def test_resumes_after_interrupted_candidate_and_repairs_corrupted_record(self):
        model = ToyModel().eval()
        observed = []

        def interrupted(*args):
            mode = args[5]
            observed.append(mode)
            if mode == PILOT_MODES[2]:
                raise KeyboardInterrupt
            return evaluate_candidate(*args)

        with patch.object(runner, "load_c0_model", return_value=model):
            with patch.object(runner, "evaluate_candidate", side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
                runner._score_locked(self.root, self.manifest, self.plan, "single-stage", self.config, self.dataset)
            self.assertEqual(observed, list(PILOT_MODES[:3]))
            self.assertFalse((self.root / "winners.json").exists())
            kept = self.root / "scores" / f"{PILOT_MODES[0]}.json"
            before = kept.read_bytes()
            broken = self.root / "scores" / f"{PILOT_MODES[1]}.json"
            broken.write_text('{"identity":', encoding="utf-8")
            with patch.object(runner, "evaluate_candidate", wraps=evaluate_candidate) as scored:
                winners = runner._score_locked(self.root, self.manifest, self.plan, "single-stage", self.config, self.dataset)
                self.assertEqual([call.args[5] for call in scored.call_args_list], list(PILOT_MODES[1:]))
            self.assertEqual(kept.read_bytes(), before)
            self.assertEqual(winners["methods"]["conflict"]["modes"], "BBBB")
            self.assertEqual(winners["methods"]["conflict"]["ties"], list(PILOT_MODES))
            self.assertTrue((self.root / "rankings.csv").is_file())
        with patch.object(runner, "load_c0_model", side_effect=AssertionError("complete records should be reused")):
            repeated = runner._score_locked(self.root, self.manifest, self.plan, "single-stage", self.config, self.dataset)
        self.assertEqual(winners, repeated)

    def test_preflight_shortfall_is_coverage_only(self):
        dataset = ToyDataset(("a", "b", "c", "d", "e", "f"))
        dataset.sample["human_parts"][:] = 255
        split = {"meta_train_ids": ["a", "b", "c"], "meta_val_ids": ["d", "e", "f"]}
        semantic = {**self.semantic, "partners": PARTNERS}
        with patch.object(runner, "resolve_inputs", return_value=(self.config, split, semantic, {"source_split": "fixture"})), \
                patch.object(runner, "build_train_view", return_value=dataset), \
                patch.object(runner, "load_c0_model", side_effect=AssertionError("preflight forwarded")):
            coverage = runner.preflight(self.root / "settings.yaml", self.root)
        self.assertEqual(coverage["status"], "coverage_only")
        self.assertGreater(coverage["reports"]["meta_val"]["cells"]["semseg/unique/texture"]["deficits"]["comparisons"], 0)
        self.assertFalse((self.root / "protocol.json").exists())
        self.assertTrue((self.root / "coverage.json").is_file())

    def test_preflight_locks_only_meta_val_pairs_and_rejects_tampering(self):
        dataset = ToyDataset(("a", "b", "c", "d", "e", "f"))
        split = {"meta_train_ids": ["a", "b", "c"], "meta_val_ids": ["d", "e", "f"]}
        semantic = {**self.semantic, "partners": PARTNERS, "candidate_order": list(ALL_MODES)}
        with patch.object(runner, "resolve_inputs", return_value=(self.config, split, semantic, {"source_split": "fixture"})), \
                patch.object(runner, "build_train_view", return_value=dataset), \
                patch.object(runner, "dataset_content_hash", return_value="data hash"), \
                patch.object(runner, "implementation_provenance", return_value={"implementation_hash": "code hash"}):
            locked = runner.preflight(self.root / "settings.yaml", self.root)
        manifest, plan = runner._open_protocol(self.root)
        self.assertEqual(manifest, locked)
        self.assertEqual(plan["image_ids"], split["meta_val_ids"])
        plan["records"][0]["gap"] += 1
        write_json(self.root / "pair_plan.json", plan)
        with self.assertRaisesRegex(ValueError, "plan.*drift"):
            runner._open_protocol(self.root)

    def prepare_reference(self):
        dataset = ToyDataset(("a", "b", "c", "d", "e", "f"))
        split = {"meta_train_ids": ["a", "b", "c"], "meta_val_ids": ["d", "e", "f"]}
        semantic = {**self.semantic, "partners": PARTNERS, "candidate_order": list(ALL_MODES),
                    "split_id": content_hash(split), "input_hashes": {"grouping": "fixed", "settings": "original"},
                    "numeric_runtime": {"environment": "reference"}}
        del semantic["pair_plan_hash"], semantic["independent_images"]
        for name, kwargs in (
            ("resolve_inputs", {"side_effect": lambda *args, **kwargs: (self.config, split, dict(semantic),
                                                                       {"source_split": "fixture"})}),
            ("build_train_view", {"return_value": dataset}),
            ("dataset_content_hash", {"return_value": "data hash"}),
            ("implementation_provenance", {"return_value": {"implementation_hash": "code hash"}}),
        ):
            patcher = patch.object(runner, name, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)
        reference = self.root / "reference"
        runner.preflight(self.root / "settings.yaml", reference)
        return reference, split, semantic

    def test_reference_resampling_only_changes_meta_val_pairs(self):
        reference, split, semantic = self.prepare_reference()
        original, original_plan = runner._open_protocol(reference)
        old_coverage = (reference / "coverage.json").read_bytes()
        semantic["numeric_runtime"] = {"environment": "current"}
        semantic["input_hashes"] = {**semantic["input_hashes"], "settings": "relocated"}
        settings_path = self.root / "settings.yaml"
        results = []
        with patch.object(runner, "fit_contrast_bins", side_effect=AssertionError("must reuse reference bins")), \
                patch.object(runner, "build_matched_plan", wraps=runner.build_matched_plan) as paired, \
                patch.object(runner, "contrast_diagnostic", wraps=runner.contrast_diagnostic) as rgb:
            for seed in (0, 1, 1):
                output = self.root / f"seed{seed}"
                manifest = runner.preflight(settings_path, output, reference=reference, pair_seed=seed)
                locked, plan = runner._open_protocol(output)
                self.assertEqual(locked, manifest)
                results.append((manifest, plan))
            self.assertEqual([call.args[1] for call in paired.call_args_list], [split["meta_val_ids"]] * 3)
            self.assertEqual([call.args[3]["seed"] for call in paired.call_args_list], [0, 1, 1])
            self.assertEqual([call.args[2] for call in rgb.call_args_list], [0, 0, 0])

        self.assertEqual(results[0][1], original_plan)
        self.assertNotEqual(results[1][1], original_plan)
        self.assertEqual(results[1], results[2])
        for seed, (manifest, plan) in enumerate(results[:2]):
            locked = manifest["semantic"]
            self.assertEqual(locked["settings"]["matching"]["seed"], 0)
            self.assertEqual(locked["contrast_bins"], original["semantic"]["contrast_bins"])
            self.assertEqual(locked["pair_plan_hash"], content_hash(plan))
            self.assertEqual(locked["resampling"]["reference_protocol_id"], original["protocol_id"])
            self.assertEqual(locked["resampling"]["contrast_bins_hash"], content_hash(locked["contrast_bins"]))
            self.assertEqual(locked["resampling"]["pair_seed"], seed)
            self.assertEqual(locked["resampling"]["bootstrap_seed"], 0)
            coverage = read_json(self.root / f"seed{seed}" / "coverage.json")
            self.assertEqual(coverage["reports"]["meta_train"], read_json(reference / "coverage.json")["reports"]["meta_train"])
            self.assertEqual(coverage["image_ids"], plan["image_ids"])
        self.assertEqual((reference / "coverage.json").read_bytes(), old_coverage)

    def test_bounded_preflight_calibrates_on_train_before_scanning_scoring_ids(self):
        reference, split, semantic = self.prepare_reference()
        old_train = read_json(reference / "coverage.json")["reports"]["meta_train"]
        output = self.root / "bounded"
        ids_path = self.root / "score_ids.json"
        design = {"design_hash": "design", "split_hash": "split", "score_ids_hash": "score-ids", "pair_seed": 0,
                  "c0_hash": self.c0_hash, "input_hashes": semantic["input_hashes"], "pairing": calibration.RGB_PAIRING}
        splits = {"ids": {"score": split["meta_val_ids"], "train": split["meta_train_ids"]}}
        real_rgb = calibration.contrast_diagnostic
        for all_fail in (False, True):
            with self.subTest(all_fail=all_fail):
                path = output / ("fail" if all_fail else "pass")
                calls = []

                def train_rgb(*args, **kwargs):
                    report = real_rgb(*args, **kwargs)
                    calls.append(report)
                    if len(calls) == 1 or all_fail:
                        report["separated_arms"] = ["random"]
                    return report

                kwargs = {"reference": reference, "pair_seed": 0, "score_ids": ids_path}
                with patch.object(runner, "load_design", return_value=(design, splits, {"ids": splits["ids"]["score"]})), \
                        patch.object(runner, "split_payload", return_value=splits), \
                        patch.object(runner, "_label_counts", return_value={}) as label_counts, \
                        patch.object(calibration, "training_iqr", return_value={"2": 0.2}), \
                        patch.object(calibration, "build_matched_plan", wraps=calibration.build_matched_plan) as train_pairs, \
                        patch.object(calibration, "contrast_diagnostic", side_effect=train_rgb), \
                        patch.object(runner, "build_matched_plan", wraps=runner.build_matched_plan) as score_pairs, \
                        patch.object(runner, "load_c0_model", side_effect=AssertionError("preflight forwarded")):
                    result = runner.preflight(self.root / "settings.yaml", path, **kwargs)
                    locked = read_json(path / "calibration.json")
                    expected = [0.05, 0.10, 0.20] if all_fail else [0.05, 0.10]
                    self.assertEqual([trial["alpha"] for trial in locked["trials"]], expected)
                    self.assertEqual([call.args[1] for call in train_pairs.call_args_list],
                                     [split["meta_train_ids"]] * len(expected))
                    if all_fail:
                        score_pairs.assert_not_called()
                        label_counts.assert_not_called()
                        self.assertEqual(result["status"], "coverage_only")
                        self.assertNotIn("meta_val", result["reports"])
                        self.assertIsNone(locked["selected_alpha"])
                        self.assertFalse((path / "protocol.json").exists())
                        continue
                    self.assertEqual(locked["selected_alpha"], 0.10)
                    self.assertEqual(score_pairs.call_args.args[1], split["meta_val_ids"])
                    self.assertEqual(score_pairs.call_args.kwargs["tolerance_by_gap"], locked["tolerance_by_gap"])
                    locked_protocol, _ = runner._open_protocol(path)
                    self.assertEqual(locked_protocol, result)
                    coverage = read_json(path / "coverage.json")
                    self.assertNotEqual(coverage["reports"]["meta_train"], old_train)
                    sampling = result["semantic"]["resampling"]
                    self.assertEqual(sampling["reference_meta_train_report_hash"], content_hash(old_train))
                    self.assertEqual(sampling["meta_train_report_hash"], content_hash(coverage["reports"]["meta_train"]))
                    self.assertEqual(runner.preflight(self.root / "settings.yaml", path, **kwargs), result)
                    self.assertEqual(train_pairs.call_count, len(expected))
                    write_json(path / "calibration.json", {**locked, "selected_alpha": 0.20})
                    with self.assertRaisesRegex(ValueError, "calibration.*differ"):
                        runner._open_protocol(path)

    def test_reference_rejects_tampered_coverage_and_input_drift(self):
        reference, _, semantic = self.prepare_reference()
        settings_path = self.root / "settings.yaml"
        output = self.root / "seed1"
        with self.assertRaisesRegex(ValueError, "reference.*pair.seed"):
            runner.preflight(settings_path, output, reference=reference)
        with self.assertRaisesRegex(ValueError, "separate.*reference"):
            runner.preflight(settings_path, reference, reference=reference, pair_seed=1)
        changed_settings = {**semantic["settings"], "matching": {**semantic["settings"]["matching"], "seed": 2}}
        changed_inputs = {"c0_hash": "changed", "split_id": "changed", "input_hashes": {"grouping": "changed"},
                          "settings": changed_settings}
        for field, value in changed_inputs.items():
            with self.subTest(field=field), patch.dict(semantic, {field: value}):
                with self.assertRaisesRegex(ValueError, f"Reference inputs differ.*{field}"):
                    runner.preflight(settings_path, output, reference=reference, pair_seed=1)
        with patch.object(runner, "dataset_content_hash", return_value="different bytes"), \
                self.assertRaisesRegex(ValueError, "Reference inputs differ.*data_hash"):
            runner.preflight(settings_path, output, reference=reference, pair_seed=1)
        coverage_path = reference / "coverage.json"
        coverage = read_json(coverage_path)
        coverage["reports"]["meta_train"]["images_scanned"] += 1
        write_json(coverage_path, coverage)
        with self.assertRaisesRegex(ValueError, "Reference coverage.*hash"):
            runner.preflight(settings_path, output, reference=reference, pair_seed=1)
        self.assertFalse(output.exists())

    def test_reference_resampling_keeps_rgb_failures_and_resumes_preflight(self):
        reference, _, _ = self.prepare_reference()
        settings_path = self.root / "settings.yaml"
        failed = self.root / "seed1"
        with patch.object(runner, "contrast_diagnostic", return_value={"separated_arms": ["random"]}):
            coverage = runner.preflight(settings_path, failed, reference=reference, pair_seed=1)
        self.assertEqual(coverage["status"], "coverage_only")
        self.assertEqual(coverage["resampling"]["pair_seed"], 1)
        self.assertEqual(read_json(failed / "coverage.json"), coverage)
        with self.assertRaisesRegex(ValueError, "did not lock"):
            runner._open_protocol(failed)

        output = self.root / "seed2"
        write_locked = runner.write_locked

        def interrupted(path, value):
            if path.name == "pair_plan.json":
                raise KeyboardInterrupt
            write_locked(path, value)

        with patch.object(runner, "write_locked", side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
            runner.preflight(settings_path, output, reference=reference, pair_seed=2)
        self.assertTrue((output / "coverage.json").is_file())
        self.assertFalse((output / "protocol.json").exists())
        manifest = runner.preflight(settings_path, output, reference=reference, pair_seed=2)
        self.assertEqual(runner._open_protocol(output)[0], manifest)

    def test_resampled_scoring_keeps_model_initialization_fixed_across_seeds(self):
        reference, _, _ = self.prepare_reference()
        settings_path = self.root / "settings.yaml"
        digests = []

        def initialize(*args):
            model = ToyModel().eval()
            model.runtime_state.copy_(torch.rand(()))
            return model

        with torch.random.fork_rng(devices=[]), patch.object(runner, "load_c0_model", side_effect=initialize):
            for seed in (0, 1):
                output = self.root / f"seed{seed}"
                runner.preflight(settings_path, output, reference=reference, pair_seed=seed)
                manifest, plan = runner._open_protocol(output)
                run = output / "run"
                run.mkdir()
                torch.default_generator.manual_seed(seed + 10)
                rng = torch.random.get_rng_state()
                with patch.object(ComparisonIndex, "from_plan", wraps=ComparisonIndex.from_plan) as layout:
                    runner._score_locked(run, manifest, plan, "single-stage", self.config, runner.build_train_view())
                self.assertEqual([call.args[3] for call in layout.call_args_list], [0])
                self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
                saved = read_json(run / "stage_roundtrip.json")
                self.assertTrue(saved["results"]["repeated_bbbb_identical"])
                digests.append(saved["c0_state_digest"])
        self.assertEqual(*digests)

    def test_full_ties_export_one_run_per_seed_and_summarize_shared_winners(self):
        run, formal = self.root / "run", self.root / "formal"
        layout = ComparisonIndex.from_plan(self.plan, 32, 0.95, 0)
        score = evaluate_candidate(ToyModel().eval(), self.config, self.dataset, self.plan, layout, "BBBB", "cpu", 2, DELTA_BASELINE)
        write_json(run / "resolved_protocol.json", self.manifest)
        execution = {"protocol_id": self.manifest["protocol_id"], "pair_plan_hash": self.semantic["pair_plan_hash"],
                     "candidate_set": "all", "candidate_order": list(ALL_MODES), "images": len(self.plan["image_ids"])}
        write_json(run / "run.json", execution)
        diagnostic = {"repeated_bbbb_identical": True}
        digest = "a" * 64
        write_json(run / "stage_roundtrip.json", runner._signed({"run": execution, "results": diagnostic, "c0_state_digest": digest}))
        records = {}
        for mode in ALL_MODES:
            records[mode] = runner._signed({"identity": runner._candidate_identity(self.manifest, mode),
                "scores": {method: score[method] for method in runner.METHODS}, "c0_state_digest": digest,
                "cost": score["cost"], "readout_hash": score["readout_hash"]})
            write_json(run / "scores" / f"{mode}.json", records[mode])
        _, winners = runner._winners(records, execution, diagnostic)
        write_json(run / "winners.json", winners)
        with patch.object(runner, "_check_inputs", return_value=self.config):
            exported = runner.export(run, formal)
            self.assertEqual(exported, runner.export(run, formal))
        self.assertEqual([row["run_id"] for row in exported["runs"]], ["BBBB_seed0", "BBBB_seed1", "BBBB_seed2"])
        self.assertTrue(all(len(row["groups"]) == 4 for row in exported["runs"]))
        with self.assertRaisesRegex(ValueError, "Missing="):
            runner.summarize(formal)
        for row in exported["runs"]:
            config = load_config(row["config"])
            scale_learning_rates(config, world_size=1)
            config.defrost()
            config.OUTPUT = str(Path(config.OUTPUT) / "run_synthetic")
            config.freeze()
            endpoint_dir = Path(config.OUTPUT)
            endpoint_dir.mkdir(parents=True)
            checkpoint = endpoint_dir / "ckpt_epoch_299.pth"
            torch.save({"epoch": 299, "stage_ablation": stage_ablation_metadata(config)}, checkpoint)
            write_formal_endpoint(config, 299, checkpoint, {"semseg": {"mIoU": 0.7}, "human_parts": {"mIoU": 0.6},
                                                           "sal": {"mIoU": 0.62}, "normals": {"mean": 17.}})
        result = runner.summarize(formal)
        self.assertEqual(result["unique_training_runs"], 3)
        self.assertEqual(result["paired_winner_comparisons"]["random_winner"][
            "conflict_minus_control_delta_m_percentage_points"]["mean"], 0.)
        self.assertTrue(result["paired_winner_comparisons"]["frozen_delta_m_winner"]["same_structure"])
