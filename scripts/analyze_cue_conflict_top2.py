#!/usr/bin/env python3
"""Replay the seed-0 historical top-two comparison from saved cue-conflict scores."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
from itertools import combinations
from pathlib import Path
import platform
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kernel_stage_search.protocol import content_hash, file_hash, read_json, read_manifest, write_json


# Researcher-provided best-epoch Δm (%), frozen for the historical replay.
HISTORICAL_DELTA_M = {
    "GBBB": Decimal("5.488"),
    "BGBB": Decimal("5.421"),
    "BBGB": Decimal("5.378"),
    "BBBB": Decimal("5.311"),
    "BPBB": Decimal("5.193"),
    "PBBB": Decimal("5.139"),
    "BBBG": Decimal("5.133"),
    "BBBP": Decimal("5.114"),
    "BBPB": Decimal("2.572"),
}
METHODS = ("conflict", "random", "frozen_delta_m")


def read_rankings(path, candidate_order):
    scores = {method: {} for method in METHODS}
    with path.open(encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle)
        if not {"method", "modes", "score"}.issubset(rows.fieldnames or ()):
            raise ValueError(f"Missing method, modes or score columns in {path}")
        for row in rows:
            method, mode = row["method"], row["modes"]
            if method not in scores or mode not in candidate_order:
                raise ValueError(f"Unexpected ranking for {method}/{mode} in {path}")
            if mode in scores[method]:
                raise ValueError(f"Duplicate ranking for {method}/{mode} in {path}")
            try:
                score = Decimal(row["score"])
            except (InvalidOperation, TypeError) as exc:
                raise ValueError(f"Invalid score for {method}/{mode} in {path}") from exc
            if not score.is_finite():
                raise ValueError(f"Non-finite score for {method}/{mode} in {path}")
            scores[method][mode] = score
    for method, by_mode in scores.items():
        missing = set(candidate_order).difference(by_mode)
        if missing:
            raise ValueError(f"Ranking for {method} is missing modes in {path}: {sorted(missing)}")
    return scores


def rank_modes(scores, candidate_order):
    # Python's stable sort preserves candidate order for equal scores, as in runner._rank.
    return sorted(candidate_order, key=scores.__getitem__, reverse=True)


def summarize_pool(candidate_order, scores):
    champion = max(candidate_order, key=HISTORICAL_DELTA_M.__getitem__)
    best = HISTORICAL_DELTA_M[champion]
    methods = {}
    for method, by_mode in scores.items():
        ordered = rank_modes(by_mode, candidate_order)
        shortlist = ordered[:2]
        cutoff = by_mode[shortlist[-1]]
        ties = [mode for mode in ordered if by_mode[mode] == cutoff]
        shortlist_best = max(HISTORICAL_DELTA_M[mode] for mode in shortlist)
        methods[method] = {
            "shortlist": shortlist,
            "shortlist_scores": {mode: str(by_mode[mode]) for mode in shortlist},
            "boundary_ties": ties if len(ordered) > 2 and by_mode[ordered[2]] == cutoff else [],
            "best_delta_m_percent": float(shortlist_best),
            "loss_pp": float(best - shortlist_best),
        }

    pairs = list(combinations(candidate_order, 2))
    total_loss = sum(best - max(HISTORICAL_DELTA_M[a], HISTORICAL_DELTA_M[b]) for a, b in pairs)
    hits = sum(champion in pair for pair in pairs)
    mean_loss = total_loss / len(pairs)
    return {
        "candidate_order": candidate_order,
        "historical_champion": champion,
        "historical_best_delta_m_percent": float(best),
        "methods": methods,
        "uniform_random": {
            "pair_count": len(pairs),
            "champion_hits": hits,
            "champion_hit_rate": hits / len(pairs),
            "total_loss_pp": float(total_loss),
            "mean_loss_pp": float(mean_loss),
            "mean_best_delta_m_percent": float(best - mean_loss),
        },
    }


def analyze_historical_run(run_dir, output, command):
    started = time.perf_counter()
    run_dir, output = run_dir.resolve(), output.resolve()
    if output == run_dir or run_dir in output.parents:
        raise ValueError("Choose an output directory outside the historical run")

    rankings_path = run_dir / "rankings.csv"
    winners_path = run_dir / "winners.json"
    protocol_path = run_dir / "resolved_protocol.json"
    protocol = read_manifest(protocol_path, "cue-conflict")
    semantic = protocol["semantic"]
    winners = read_json(winners_path)
    if winners.get("winners_hash") != content_hash({key: value for key, value in winners.items()
                                                    if key != "winners_hash"}):
        raise ValueError(f"Artifact hash mismatch: {winners_path}")

    order = [mode for mode in semantic["candidate_order"] if mode in HISTORICAL_DELTA_M]
    seed = semantic["settings"]["matching"]["seed"]
    expected_run = {
        "candidate_set": "single-stage", "candidate_order": order, "images": semantic["independent_images"],
        "protocol_id": protocol["protocol_id"], "pair_plan_hash": semantic["pair_plan_hash"],
    }
    if (seed != 0 or len(order) != len(HISTORICAL_DELTA_M) or set(order) != set(HISTORICAL_DELTA_M)
            or winners["run"] != expected_run or set(winners["methods"]) != set(METHODS)):
        raise ValueError("Expected a locked seed-0 run with all nine historical candidates and three methods")

    scores = read_rankings(rankings_path, order)
    for method, by_mode in scores.items():
        ordered = rank_modes(by_mode, order)
        first = ordered[0]
        winner = winners["methods"][method]
        expected_ties = [mode for mode in ordered if by_mode[mode] == by_mode[first]]
        if (winner["modes"] != first or winner["rank"] != 1 or Decimal(str(winner["score"])) != by_mode[first]
                or winner["ties"] != expected_ties):
            raise ValueError(f"winners.json disagrees with rankings.csv for {method}")

    pools = {
        "all_nine": summarize_pool(order, scores),
        "single_stage_g": summarize_pool([mode for mode in order if "G" in mode], scores),
    }
    history_path = output / "historical_delta_m.csv"
    result_path = output / "historical_top2.json"
    output.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("modes", "historical_best_delta_m_percent"))
        writer.writerows(HISTORICAL_DELTA_M.items())
    write_json(result_path, {"schema": 1, "pair_seed": seed, "pools": pools})
    write_json(output / "manifest.json", {
        "schema": 1,
        "kind": "cue-conflict-top2-historical-replay",
        "history_source": "Researcher-provided best-epoch delta_m_percent per mode",
        "historical_run": {
            **expected_run,
            **{key: semantic[key] for key in ("c0_hash", "data_hash", "implementation_hash", "numeric_runtime",
                                              "split_id", "input_hashes", "coverage_hash")},
            "pair_seed": seed,
            "bootstrap_seed": seed,
            "shared_cost": winners["shared_cost"],
        },
        "continuation_thresholds": {
            "new_pair_seeds": [1, 2, 3, 4, 5],
            "minimum_ready_seeds": 4,
            "all_nine_mean_loss_pp_strictly_below": pools["all_nine"]["uniform_random"]["mean_loss_pp"],
            "all_nine_mean_loss_pp_at_most_methods": ["random", "frozen_delta_m"],
            "single_stage_g_mean_loss_pp_strictly_below": pools["single_stage_g"]["uniform_random"]["mean_loss_pp"],
        },
        "inputs": {path.name: {"path": str(path), "sha256": file_hash(path)}
                   for path in (rankings_path, winners_path, protocol_path)},
        "outputs": {path.name: file_hash(path) for path in (history_path, result_path)},
        "replay": {
            "script_sha256": file_hash(Path(__file__)),
            "runtime": {"python": platform.python_version(), "platform": platform.platform()},
            "command": command,
            "cwd": str(Path.cwd()),
            "elapsed_seconds": time.perf_counter() - started,
        },
    })
    return pools


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Directory of the completed seed-0 pilot")
    parser.add_argument("--output", type=Path, required=True, help="Separate directory for the replay artifacts")
    arguments = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(arguments)
    command = [sys.executable, str(Path(__file__).resolve()), *arguments]
    analyze_historical_run(args.run, args.output, command)
    print(f"Wrote historical top-two replay to {args.output / 'historical_top2.json'}")


if __name__ == "__main__":
    main()
