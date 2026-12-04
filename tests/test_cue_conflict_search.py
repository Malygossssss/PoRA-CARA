import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cue_conflict.design import B_MODES, split_payload
from cue_conflict.protocol import ALL_MODES
from cue_conflict.search import exact_b_controls, propose, run_trajectory, search, shortlist
from kernel_stage_search import surrogate
from kernel_stage_search.protocol import read_json


B = {"pool": list(B_MODES), "initial": list(B_MODES[:2]), "budget": 4}


class SearchTests(unittest.TestCase):
    def test_b_ucb_depends_only_on_the_revealed_scalars(self):
        initial = list(zip(B["initial"], [0.1, 0.9]))
        args = (B["pool"], B["initial"], B["budget"])
        row = propose(*args, initial)
        self.assertNotEqual(row["mode"], propose(*args, [(mode, 1 - score) for mode, score in initial])["mode"])
        gram = np.array([[1 + 1e-6 + 1e-10, math.exp(-2)], [math.exp(-2), 1 + 1e-6 + 1e-10]])
        for option in row["options"]:
            cross = np.array([math.exp(-sum(a != b for a, b in zip(mode, option["mode"]))) for mode, _ in initial])
            self.assertAlmostEqual(option["ucb"], cross @ np.linalg.solve(gram, [-1, 1])
                                   + 2 * math.sqrt(1 - cross @ np.linalg.solve(gram, cross)))
        tables = [dict(zip(B_MODES, [0.1, 0.9, 0.2, 0.3, 0.4, 0.5])),
                  dict(zip(B_MODES, [0.1, 0.9, 0.99, 0.98, 0.97, 0.96]))]
        traces = [run_trajectory(B, lambda mode: (table[mode], {"arbitrary_archived_metadata": table})) for table in tables]
        self.assertEqual(traces[0]["steps"][2]["proposal"], traces[1]["steps"][2]["proposal"])

    def test_resume_preserves_pending_proposal_and_budget(self):
        table = dict(zip(B_MODES, np.linspace(0.1, 0.9, 6)))
        clean = run_trajectory(B, lambda mode: (table[mode], {}))
        for persist, failed_step in [(False, 0), (True, 2)]:
            with self.subTest(cache_written=persist), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "state.json"
                calls, cache = [], {}

                def interrupt(mode):
                    calls.append(mode)
                    if len(calls) == failed_step + 1:
                        if persist:
                            cache[mode] = table[mode]
                        raise KeyboardInterrupt
                    return table[mode], {}

                with self.assertRaises(KeyboardInterrupt):
                    run_trajectory(B, interrupt, state_path=path)
                saved = read_json(path)
                self.assertEqual(len(saved["steps"]), failed_step)
                self.assertEqual(saved["pending"], clean["steps"][failed_step]["proposal"])
                retried = []

                def resume(mode):
                    retried.append(mode)
                    return cache.get(mode, table[mode]), {}

                self.assertEqual(run_trajectory(B, resume, state_path=path), clean)
                self.assertEqual(retried[0], calls[-1])
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    run_trajectory(B, resume, state_path=path, identity="different objective")

    def test_c_agrees_with_existing_81_mode_gp(self):
        spec = {"pool": list(ALL_MODES), "initial": list(surrogate.INITIAL), "budget": 12}
        table = {mode: (index % 11) / 11 for index, mode in enumerate(ALL_MODES)}
        trace = run_trajectory(spec, lambda mode: (table[mode], {}))
        history = []
        for step in trace["steps"]:
            expected = surrogate.propose(history)
            mode = step["proposal"]["mode"]
            self.assertEqual(expected["modes"], mode)
            history.append({"modes": mode, "J": table[mode]})

    def test_exact_random_controls_and_all_score_ties(self):
        tables = ({mode: 0.5 for mode in B_MODES}, {mode: index / 10 for index, mode in enumerate(B_MODES)})
        for table in tables:
            terminal, direct, expectation, paths = exact_b_controls(table, B)
            self.assertEqual((len(terminal), len(direct), len(paths)), (6, 15, 12))
            self.assertEqual({frozenset(row["queried_modes"]) for row in terminal},
                             {frozenset(row["modes"]) for row in paths})
            for rows in (terminal, direct, paths):
                self.assertEqual(math.fsum(row["weight"] for row in rows), 1)
            trace = run_trajectory({**B, "budget": 6}, lambda mode: (table[mode], {}))
            self.assertEqual(trace["shortlist"], shortlist(B_MODES, list(table.items())))
        terminal, _, expectation, _ = exact_b_controls(tables[0], B)
        self.assertEqual(expectation[-1]["top2_gap"], 0)
        self.assertEqual((expectation[-1]["min_hits"], expectation[-1]["max_hits"]), (0, 2))
        self.assertEqual(terminal[0]["boundary_ties"], terminal[0]["queried_modes"])

    def test_rejects_invalid_observations_and_full_budget_stops(self):
        for history in [[(B_MODES[0], float("nan"))], [("BBBB", 1.0)], [(B_MODES[0], 1.0)] * 2]:
            with self.subTest(history=history), self.assertRaises(ValueError):
                propose(B["pool"], B["initial"], 4, history)
        self.assertIsNone(propose(B["pool"], B["initial"], 4, list(zip(B_MODES[:4], [0.0] * 4))))

    def test_audit_only_after_all_three_trajectories_are_sealed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            modes_seen = set()
            binding = {"design_hash": "design", "split_hash": "split", "score_ids_hash": "ids"}
            registration = {**binding, "suites": {"B": B}}

            class FrozenTable:
                def __init__(self):
                    self.records = {}

                def cached(self, mode):
                    return self.records[mode]

                def score(self, mode, source):
                    if source == "B/audit":
                        self.assert_frozen()
                    hit = mode in self.records
                    if not hit:
                        values = {"conflict": {"auc": 0.5}, "random": {"auc": 0.6},
                                  "frozen_delta_m": {"delta_m_percent": -30.0}}
                        self.records[mode] = {"scores": values, "record_hash": mode, "first_request": source,
                                              "cost": {"forward_calls": 1}, "trainable_parameters": 100}
                        modes_seen.add(mode)
                    return self.records[mode], hit

                @staticmethod
                def assert_frozen():
                    sealed = read_json(root / "B" / "trajectories.json")["trajectories"]
                    assert {name: row["logical_queries"] for name, row in sealed.items()} == {
                        "conflict": 4, "random": 4, "frozen_delta_m": 4}

            scorer = FrozenTable()
            with patch("cue_conflict.search.load_design", return_value=(registration, {}, {"ids": ["0001"]})), \
                    patch("cue_conflict.runner._open_protocol", return_value=(
                        {"semantic": {"design": binding}, "protocol_id": "protocol"}, {"image_ids": ["0001"]})), \
                    patch("cue_conflict.runner.CandidateScorer", return_value=scorer):
                first = search(root / "design.json", root / "protocol", "B")
                self.assertEqual(first, search(root / "design.json", root / "protocol", "B"))
            self.assertEqual(modes_seen, set(B_MODES))
            self.assertEqual(first["unique_scores"], 6)
            self.assertEqual(len(first["audit_modes"]), 2)
            self.assertFalse(first["main_efficiency"]["passed"])
            self.assertTrue((root / "B" / "search_curves.csv").is_file())

    def test_split_is_deterministic_and_rejects_overlap(self):
        train = [f"train{i}" for i in range(3998)]
        dev = [f"dev{i}" for i in range(1000)]
        source = {"meta_train_ids": train, "meta_val_ids": dev, "official_train_ids": train + dev,
                  "official_val_ids": [f"held{i}" for i in range(5105)]}
        splits = split_payload(source)
        shuffled = split_payload({**source, "meta_val_ids": list(reversed(dev))})
        self.assertEqual(splits["ids"], shuffled["ids"])
        self.assertEqual(len(splits["ids"]["score"]), 500)
        with self.assertRaises(ValueError):
            split_payload({**source, "official_val_ids": [*source["official_val_ids"][1:], train[0]]})
