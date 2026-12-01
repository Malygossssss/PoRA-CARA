from pathlib import Path, PurePath
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from cue_conflict import runner
from cue_conflict.protocol import ALL_MODES, DELTA_BASELINE, KIND, PILOT_MODES, _baseline_hashes
from cue_conflict.scoring import ComparisonIndex, evaluate_candidate
from kernel_stage_search.cli import load_config
from kernel_stage_search.protocol import content_hash, file_hash, make_manifest, resolved_identity, write_json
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
