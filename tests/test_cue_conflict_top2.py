import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kernel_stage_search.protocol import content_hash, file_hash, make_manifest, read_json, write_json
from scripts.analyze_cue_conflict_top2 import main


ORDER = "BBBB BBBP BBBG BBPB BBGB BPBB BGBB PBBB GBBB".split()
SCORES = {
    "conflict": ("0.609375", "0.60693359375", "0.61181640625", "0.60498046875", "0.60791015625",
                 "0.60888671875", "0.60693359375", "0.607421875", "0.61181640625"),
    "random": ("0.67626953125", "0.67333984375", "0.6748046875", "0.66943359375", "0.669921875",
               "0.67626953125", "0.6728515625", "0.673828125", "0.67236328125"),
    "frozen_delta_m": ("-30.260710449219484", "-44.30185126851634", "-27.141492683889396", "-50.71615881540823",
                       "-36.700010210502654", "-30.850680766425796", "-30.80084925077655", "-30.248979860214632",
                       "-31.256061696870415"),
}


class HistoricalTop2Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name) / "pilot"
        self.run.mkdir()
        self.output = Path(tmp.name) / "top2_v1"
        self.rankings = self.run / "rankings.csv"
        self.winners = self.run / "winners.json"
        self.protocol = self.run / "resolved_protocol.json"
        self.scores = {method: dict(zip(ORDER, values)) for method, values in SCORES.items()}
        self.manifest = make_manifest("cue-conflict", {
            "candidate_order": ORDER, "data_hash": "data", "c0_hash": "c0", "implementation_hash": "impl",
            "numeric_runtime": {"device_type": "cuda"}, "settings": {"matching": {"seed": 0}},
            "split_id": "split", "pair_plan_hash": "pairs", "independent_images": 621,
            "coverage_hash": "coverage", "input_hashes": {"source_split": "source"},
        })
        write_json(self.protocol, self.manifest)
        self.write_run()

    def write_run(self):
        # Input rows are deliberately reversed. Exact ties follow the locked order.
        with self.rankings.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("method", "modes", "score"))
            for method, values in self.scores.items():
                for mode in reversed(ORDER):
                    writer.writerow((method, mode, values[mode]))
        methods = {
            "conflict": {"modes": "BBBG", "rank": 1, "score": 0.61181640625, "ties": ["BBBG", "GBBB"]},
            "random": {"modes": "BBBB", "rank": 1, "score": 0.67626953125, "ties": ["BBBB", "BPBB"]},
            "frozen_delta_m": {"modes": "BBBG", "rank": 1, "score": -27.141492683889396, "ties": ["BBBG"]},
        }
        if self.scores["conflict"]["BBBB"] == self.scores["conflict"]["BBBG"]:
            methods["conflict"]["modes"] = "BBBB"
            methods["conflict"]["ties"].insert(0, "BBBB")
        record = {
            "schema": 1,
            "run": {"candidate_set": "single-stage", "candidate_order": ORDER, "images": 621,
                    "protocol_id": self.manifest["protocol_id"], "pair_plan_hash": "pairs"},
            "methods": methods, "shared_cost": {"elapsed_seconds": 2230.189},
        }
        write_json(self.winners, {**record, "winners_hash": content_hash(record)})

    def analyze(self):
        main(["--run", str(self.run), "--output", str(self.output)])
        return read_json(self.output / "historical_top2.json")["pools"]

    def test_seed_zero_reproduces_shortlists_and_uniform_pair_baselines(self):
        pools = self.analyze()
        nine = pools["all_nine"]
        self.assertEqual(nine["candidate_order"], ORDER)
        for method, modes, loss in (
            ("conflict", ["BBBG", "GBBB"], 0),
            ("random", ["BBBB", "BPBB"], 0.177),
            ("frozen_delta_m", ["BBBG", "PBBB"], 0.349),
        ):
            selection = nine["methods"][method]
            self.assertEqual(selection["shortlist"], modes)
            self.assertEqual(selection["loss_pp"], loss)
        four = pools["single_stage_g"]
        self.assertEqual(four["candidate_order"], ["BBBG", "BBGB", "BGBB", "GBBB"])
        self.assertEqual(four["methods"]["random"]["shortlist"], ["BBBG", "BGBB"])
        self.assertEqual(four["methods"]["frozen_delta_m"]["shortlist"], ["BBBG", "BGBB"])
        for pool, hits, pairs, total_loss in ((nine, 8, 36, 5.325), (four, 3, 6, 0.244)):
            baseline = pool["uniform_random"]
            self.assertEqual(baseline["champion_hits"], hits)
            self.assertEqual(baseline["pair_count"], pairs)
            self.assertAlmostEqual(baseline["mean_loss_pp"], total_loss / pairs)

        manifest = read_json(self.output / "manifest.json")
        self.assertEqual(manifest["historical_run"]["protocol_id"], self.manifest["protocol_id"])
        self.assertEqual(manifest["historical_run"]["pair_seed"], 0)
        self.assertEqual(manifest["historical_run"]["bootstrap_seed"], 0)
        self.assertEqual(manifest["inputs"]["rankings.csv"]["sha256"], file_hash(self.rankings))
        with (self.output / "historical_delta_m.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 9)

    def test_three_way_tie_at_cutoff_records_all_modes_and_keeps_two(self):
        self.scores["conflict"]["BBBB"] = "0.61181640625"
        self.write_run()
        selection = self.analyze()["all_nine"]["methods"]["conflict"]
        self.assertEqual(selection["shortlist"], ["BBBB", "BBBG"])
        self.assertEqual(selection["boundary_ties"], ["BBBB", "BBBG", "GBBB"])

    def test_nearly_equal_scores_do_not_create_a_cutoff_tie(self):
        self.scores["conflict"]["BBBB"] = "0.6118164062499999"
        self.write_run()
        selection = self.analyze()["all_nine"]["methods"]["conflict"]
        self.assertEqual(selection["shortlist"], ["BBBG", "GBBB"])
        self.assertEqual(selection["boundary_ties"], [])

    def test_duplicate_or_missing_candidate_fails(self):
        original = self.rankings.read_text(encoding="utf-8").splitlines()
        cases = ((original + [original[-1]], "Duplicate ranking"), (original[:-1], "missing modes"))
        for rows, message in cases:
            with self.subTest(message=message):
                self.rankings.write_text("\n".join(rows) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    self.analyze()
                self.assertFalse(self.output.exists())

    def test_rankings_must_match_winners_record(self):
        self.scores["random"]["GBBB"] = "0.7"
        self.write_run()
        with self.assertRaisesRegex(ValueError, "winners.json disagrees"):
            self.analyze()


if __name__ == "__main__":
    unittest.main()
