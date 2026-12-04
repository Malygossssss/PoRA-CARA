from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml

from cue_conflict import top2
from cue_conflict.design import B_MODES, split_payload
from cue_conflict.protocol import DELTA_BASELINE, KIND
from cue_conflict.search import exact_b_controls
from kernel_stage_search.cli import load_config
from kernel_stage_search.protocol import PROJECT_ROOT, content_hash, file_hash, make_manifest, read_json, resolved_identity, write_json
from stage_ablation import stage_ablation_metadata


def validation(value):
    return {"semseg": {"mIoU": value}, "human_parts": {"mIoU": 0.62},
            "sal": {"mIoU": 0.64}, "normals": {"mean": 18.0}}


class FormalTop2Tests(unittest.TestCase):
    def test_export_isolated_loaders_and_locked_official_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            data = root / "PASCAL"
            lists = data / "ImageSets" / "Context"
            lists.mkdir(parents=True)
            train, dev, official = ([f"train{n}" for n in range(3998)], [f"dev{n}" for n in range(1000)],
                                    [f"official{n}" for n in range(5105)])
            source = {"meta_train_ids": train, "meta_val_ids": dev, "official_train_ids": train + dev,
                      "official_val_ids": official}
            source_file = root / "meta_split.json"
            write_json(source_file, source)
            (lists / "train.txt").write_text("\n".join(train + dev), encoding="utf-8")
            (lists / "val.txt").write_text("\n".join(official), encoding="utf-8")
            splits = split_payload(source)
            subset = {"split_hash": content_hash(splits), "ids": splits["ids"]["score"]}
            c0 = root / "c0.pth"
            c0.write_bytes(b"fixture C0")
            c0_hash = file_hash(c0)
            baseline = root / "baseline.yaml"
            baseline.write_text(yaml.safe_dump({"BASE": [str(PROJECT_ROOT / "configs/stage_ablation/swin_t/resolved_baseline.yaml")],
                                                "MODEL": {"INIT_CHECKPOINT": str(c0), "INIT_CHECKPOINT_SHA256": c0_hash},
                                                "DATA": {"DATA_PATH": str(data), "PASCAL": str(data)}}), encoding="utf-8")
            config = load_config(baseline)
            spec = {"pool": list(B_MODES), "initial": list(B_MODES[:2]), "budget": 4}
            registration = top2._signed({"suites": {"B": spec}, "training_seeds": [0, 1, 2], "c0_hash": c0_hash,
                                         "split_hash": content_hash(splits), "score_ids_hash": content_hash(subset),
                                         "thresholds": {"official_gain_pp": 0.05, "positive_seeds": 2}}, "design_hash")
            design = root / "design.json"
            write_json(design, registration)
            write_json(root / "splits.json", splits)
            write_json(root / "score_ids.json", subset)
            semantic = {"c0_hash": c0_hash, "identity": resolved_identity(config), "delta_baseline": DELTA_BASELINE,
                        "design": {"design_hash": registration["design_hash"]}}
            scoring = make_manifest(KIND, semantic, {"baseline": str(baseline), "source_split": str(source_file)})
            write_json(root / "resolved_protocol.json", scoring)
            scores = {mode: 0.5 - index / 20 for index, mode in enumerate(B_MODES)}
            queries, direct, _, _ = exact_b_controls(scores, spec)
            first_two = [{"modes": list(B_MODES[:2]), "weight": 1.0}]
            policies = {"conflict": first_two, "random": first_two, "frozen_delta_m": first_two,
                        "random_proposal": queries, "direct_random": direct}
            efficiency = {"metric": "top2_gap", "passed": True, "conflict": 0.0, "random_proposal": 0.01}
            shortlists = {"suite": "B", "design_hash": registration["design_hash"], "protocol_id": scoring["protocol_id"],
                          "policies": policies, "exhaustive": None, "main_efficiency": efficiency, "logical_queries": {},
                          "unique_scores": 6, "actual_attempts": [], "preparation_costs": {}}
            write_json(root / "B" / "shortlists.json", top2._signed(shortlists, "shortlists_hash"))
            formal_dir = root / "formal"
            with patch("cue_conflict.runner._check_inputs", return_value=config):
                manifest = top2.export_top2(design, formal_dir)
                self.assertEqual(top2.export_top2(design, formal_dir), manifest)
            self.assertEqual(len(manifest["runs"]), 21)
            entry = manifest["runs"][0]
            exported = load_config(entry["config"])
            with patch("data.mtl_ds.get_mtl_val_dataset", side_effect=AssertionError("official view opened early")), \
                    patch("kernel_stage_search.data.build_train_view", return_value=SimpleNamespace(im_ids=train + dev)) as views, \
                    patch("data.mtl_ds.get_mtl_train_dataloader"), patch("data.mtl_ds.get_mtl_val_dataloader"):
                dataset_train, dataset_internal, *_ = top2.build_training_views(exported)
                self.assertEqual(len(dataset_train), 3998)
                self.assertEqual(len(dataset_internal), 500)
                self.assertEqual([call.kwargs.get("training", False) for call in views.call_args_list], [True, False])
            with patch("cue_conflict.top2._official_validation", side_effect=AssertionError("opened official scores too soon")):
                with self.assertRaises(FileNotFoundError):
                    top2.evaluate_official(formal_dir)
            with self.assertRaisesRegex(ValueError, "Missing internal"):
                top2.select_internal(formal_dir)

            paths = []
            for run in manifest["runs"]:
                run_config = load_config(run["config"])
                path = formal_dir / "training" / run["run_id"]
                path.mkdir(parents=True)
                run_config.defrost()
                run_config.OUTPUT = str(path)
                run_config.freeze()
                checkpoint = path / "ckpt_epoch_299.pth"
                torch.save({"epoch": 299, "stage_ablation": stage_ablation_metadata(run_config)}, checkpoint)
                paths.append(path / "internal_endpoint_299.json")
                score = 0.80 if run["modes"] == B_MODES[0] else 0.70
                top2.write_internal_endpoint(run_config, 299, checkpoint, validation(score))
            duplicate = formal_dir / "training" / "duplicate" / paths[0].name
            write_json(duplicate, read_json(paths[0]))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                top2.select_internal(formal_dir)
            duplicate.unlink()
            selections = top2.select_internal(formal_dir)
            self.assertEqual(selections["suites"]["B"]["conflict"][0]["winner"], B_MODES[0])
            raw = read_json(paths[0])
            changed = {name: value for name, value in raw.items() if name != "record_hash"}
            changed["view"] = "official"
            write_json(paths[0], top2._signed(changed, "record_hash"))
            with patch("cue_conflict.top2._official_validation", side_effect=AssertionError("opened official scores too soon")):
                with self.assertRaisesRegex(ValueError, "Invalid internal"):
                    top2.evaluate_official(formal_dir)
            write_json(paths[0], raw)

            def official_result(run_config, _, __):
                score = 0.50 if "".join(run_config.MODEL.STAGE_ABLATION.MODES) == B_MODES[0] else 0.90
                return validation(score)

            with patch("cue_conflict.top2._official_validation", side_effect=official_result) as evaluated:
                result = top2.evaluate_official(formal_dir)
                self.assertEqual(evaluated.call_count, result["official_runs"])
                self.assertLess(result["official_runs"], len(manifest["runs"]))
                top2.evaluate_official(formal_dir)
                self.assertEqual(evaluated.call_count, result["official_runs"])
            summary = top2.summarize_top2(formal_dir)
            self.assertEqual(summary["comparisons"]["B"]["random"]["mean_pp"], 0.0)
            self.assertLess(summary["comparisons"]["B"]["direct_random"]["mean_pp"], 0.0)
            self.assertFalse(summary["decisions"]["B"]["proposal_gain"])
