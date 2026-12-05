"""Budgeted categorical GP search, blind replay, and prospective audit."""

import csv
from functools import partial
from itertools import combinations, permutations
import math
from pathlib import Path
from statistics import mean

from filelock import FileLock

from kernel_stage_search import surrogate
from kernel_stage_search.protocol import content_hash, file_hash, read_json, write_json

from .design import B_MODES, TARGETS, load_design
from .protocol import ALL_MODES, PILOT_MODES, write_locked


def _validate(pool, initial, budget, history):
    if (len(pool) != len(set(pool)) or tuple(pool) != tuple(mode for mode in ALL_MODES if mode in pool)
            or not 2 <= len(initial) <= budget <= len(pool) or len(initial) != len(set(initial))
            or not set(initial).issubset(pool)):
        raise ValueError("Invalid ordered pool, initial sequence, or budget")
    modes = [mode for mode, _ in history]
    if (len(modes) != len(set(modes)) or not set(modes).issubset(pool) or len(modes) > budget
            or modes[:len(initial)] != list(initial[:len(modes)])
            or any(not math.isfinite(value) for _, value in history)):
        raise ValueError("Invalid observation order, mode, score, or budget")


def propose(pool, initial, budget, history, *, sequence=None):
    """The policy's input contains only this trajectory's revealed scalars."""
    _validate(pool, initial, budget, history)
    step = len(history)
    if step == budget:
        return None
    if step < len(initial):
        return {"mode": initial[step], "kind": "initial"}
    seen = {mode for mode, _ in history}
    remaining = [mode for mode in pool if mode not in seen]
    if sequence is not None:
        mode = sequence[step - len(initial)]
        if mode not in remaining:
            raise ValueError("Random sequence repeats or leaves the pool")
        return {"mode": mode, "kind": "random"}
    observations = [{"modes": mode, "J": value} for mode, value in history]
    means, stds, jitter = surrogate.posterior(observations, remaining)
    acquisition = means + 2.0 * stds
    options = [{"mode": mode, "mu": float(mu), "sigma": float(std), "ucb": float(ucb)}
               for mode, mu, std, ucb in zip(remaining, means, stds, acquisition)]
    return {**max(options, key=lambda row: row["ucb"]), "kind": "ucb", "jitter": jitter, "options": options}


def shortlist(pool, observations):
    values = dict(observations)
    if (len(values) != len(observations) or len(values) < 2 or set(values) - set(pool)
            or any(not math.isfinite(value) for value in values.values())):
        raise ValueError("Shortlist requires at least two distinct measured candidates from the pool")
    ordered = sorted((mode for mode in pool if mode in values), key=lambda mode: -values[mode])
    first, second = ordered[:2]
    ties = [mode for mode in ordered if values[mode] == values[second]]
    return {"modes": [first, second], "scores": [values[first], values[second]],
            "boundary_ties": ties if any(mode in ordered[2:] for mode in ties) else []}


def _save_state(path, state):
    if path is not None:
        write_json(path, {**state, "state_hash": content_hash(state)})


def run_trajectory(spec, reveal, *, state_path=None, identity=None, sequence=None, verify=None):
    pool, initial, budget = (spec[key] for key in ("pool", "initial", "budget"))
    binding = {"spec": spec, "identity": identity, "sequence": list(sequence) if sequence is not None else None}
    state = {"binding": binding, "steps": [], "pending": None}
    history = []
    if state_path is not None and state_path.exists():
        state = read_json(state_path)
        if state.pop("state_hash") != content_hash(state) or state["binding"] != binding:
            raise ValueError("Search state/configuration hash mismatch")
        for row in state["steps"]:
            expected = propose(pool, initial, budget, history, sequence=sequence)
            if expected is None or row["proposal"] != expected:
                raise ValueError("Recorded proposals differ from the revealed history")
            mode = expected["mode"]
            if verify is not None:
                verify(mode, row)
            history.append((mode, row["value"]))
    while True:
        proposal = propose(pool, initial, budget, history, sequence=sequence)
        if state["pending"] is not None and state["pending"] != proposal:
            raise ValueError("Pending proposal differs from the revealed history")
        if proposal is None:
            return {"steps": state["steps"], "shortlist": shortlist(pool, history), "logical_queries": len(history)}
        if state["pending"] is None:
            state["pending"] = proposal
            _save_state(state_path, state)
        mode = proposal["mode"]
        value, receipt = reveal(mode)
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite score for {mode}")
        history.append((mode, value))
        state["steps"].append({"proposal": proposal, "value": value, "receipt": receipt})
        state["pending"] = None
        _save_state(state_path, state)


def _table_reader(table):
    return lambda mode: (table[mode], {})


def _trajectory_modes(trajectory):
    return [row["proposal"]["mode"] for row in trajectory["steps"]]


def _curve(trajectory, pool, conflict, n_initial, reference=None):
    rows = []
    visit = _trajectory_modes(trajectory)
    elapsed, forward, calls = 0.0, 0.0, 0
    for index, record in enumerate(trajectory["steps"], start=1):
        cost = record["receipt"].get("charged_cost", {})
        elapsed += cost.get("elapsed_seconds", 0.0)
        forward += cost.get("forward_seconds", 0.0)
        calls += cost.get("forward_calls", 0)
        if index < n_initial:
            continue
        seen = set(visit[:index])
        best = shortlist(pool, [(mode, conflict[mode]) for mode in visit[:index]])
        row = {"step": index, "modes": "|".join(best["modes"]), "best_auc": best["scores"][0],
               "second_auc": best["scores"][1], "top2_mean_auc": mean(best["scores"]),
               "forward_calls": calls, "forward_seconds": forward, "elapsed_seconds": elapsed}
        if reference is not None:
            top = set(reference["modes"])
            tied = set(reference["boundary_ties"])
            fixed = top - tied
            slots = len(top & tied)
            row.update(best_gap=reference["scores"][0] - row["best_auc"],
                       top2_gap=mean(reference["scores"]) - row["top2_mean_auc"], exact_hits=len(top & seen),
                       min_hits=len(fixed & seen) + max(0, slots - len(tied - seen)),
                       max_hits=len(fixed & seen) + min(slots, len(tied & seen)))
        rows.append(row)
    return rows


def exact_b_controls(conflict, spec):
    pool, initial = spec["pool"], spec["initial"]
    if tuple(pool) != B_MODES or spec["budget"] != 4 or initial != list(B_MODES[:2]):
        raise ValueError("Exact B controls require the registered six-mode, four-query design")
    remainder = [mode for mode in pool if mode not in initial]
    reference = shortlist(pool, list(conflict.items()))
    trajectories = [run_trajectory(spec, _table_reader(conflict), sequence=order)
                    for order in permutations(remainder, 2)]
    curves = [_curve(trajectory, pool, conflict, len(initial), reference) for trajectory in trajectories]
    queries = [{**shortlist(pool, [(mode, conflict[mode]) for mode in [*initial, *tail]]),
                "queried_modes": [*initial, *tail], "weight": 1 / 6} for tail in combinations(remainder, 2)]
    direct = [{"modes": list(pair), "weight": 1 / 15} for pair in combinations(pool, 2)]
    metrics = ("best_auc", "second_auc", "top2_mean_auc", "best_gap", "top2_gap", "exact_hits", "min_hits", "max_hits")
    expectation = [{"step": rows[0]["step"], **{key: mean(row[key] for row in rows) for key in metrics}}
                   for rows in zip(*curves)]
    return queries, direct, expectation, [{"modes": _trajectory_modes(trajectory), "weight": 1 / 12,
                                           "curve": curve} for trajectory, curve in zip(trajectories, curves)]


def replay(design, archive):
    """Open each A score only through its per-mode, per-arm reader."""
    from scripts.analyze_cue_conflict_top2 import HISTORICAL_DELTA_M, read_rankings, summarize_pool

    registration, _, _ = load_design(design)
    archive = Path(archive)
    archive_summary = read_json(archive / "summary.json")
    pool, initial = list(PILOT_MODES), ["BBBB", "PBBB", "GBBB"]
    limited = {"pool": pool, "initial": initial, "budget": 5}
    full = {**limited, "budget": 9}
    result = {"design_hash": registration["design_hash"], "seed0_role": "regression", "runs": {}}
    for seed in range(6):
        path = archive / f"seed{seed}" / "run" / "rankings.csv"
        if file_hash(path) != archive_summary["runs"][str(seed)]["source_sha256"][f"seed{seed}/run/rankings.csv"]:
            raise ValueError(f"Archive ranking changed for A pair seed {seed}")
        tables = read_rankings(path, pool)
        runs = {}
        for arm in TARGETS:
            reveal = _table_reader(tables[arm])
            five = run_trajectory(limited, reveal)
            nine = run_trajectory(full, reveal)
            if _trajectory_modes(nine)[:5] != _trajectory_modes(five):
                raise ValueError("Budget changes earlier proposal decisions")
            runs[arm] = {"five": five, "nine": nine}
        expected = summarize_pool(pool, tables)
        for arm, traces in runs.items():
            if traces["nine"]["shortlist"]["modes"] != expected["methods"][arm]["shortlist"]:
                raise ValueError(f"Full-budget historical shortlist mismatch for {arm}, seed {seed}")
            best = max(HISTORICAL_DELTA_M[mode] for mode in traces["five"]["shortlist"]["modes"])
            traces["historical_loss_pp"] = float(max(HISTORICAL_DELTA_M.values()) - best)
        result["runs"][str(seed)] = runs
    write_locked(Path(design).parent / "replay.json", result)
    return result


def _search_trajectories(root, manifest, registration, suite, spec, scorer):
    results = {}
    base = {"design_hash": registration["design_hash"], "protocol_id": manifest["protocol_id"], "suite": suite,
            "search_hash": content_hash([file_hash(__file__), file_hash(surrogate.__file__)])}
    for policy, arm in [(name, name) for name in TARGETS] + ([('random_proposal', 'conflict')] if suite == "C" else []):
        metric = TARGETS[arm]

        def reveal(mode):
            source = f"{suite}/{policy}"
            record, cache_hit = scorer.score(mode, source)
            return record["scores"][arm][metric], {"cache_hit": cache_hit, "record_hash": record["record_hash"],
                    "charged_cost": record["cost"] if record["first_request"] == source else {}}

        def verify(mode, row):
            record = scorer.cached(mode)
            if (row["receipt"]["record_hash"] != record["record_hash"]
                    or row["value"] != record["scores"][arm][metric]):
                raise ValueError("Recorded query receipt differs from the frozen score")

        sequence = spec["random_next"] if policy == "random_proposal" else None
        results[policy] = run_trajectory(spec, reveal, state_path=root / f"trajectory_{policy}.json",
                                        identity={**base, "policy": policy, "arm": arm, "metric": metric},
                                        sequence=sequence, verify=verify)
    write_locked(root / "trajectories.json", {**base, "trajectories": results})
    return results


def _write_curves(path, curves):
    rows = [{"policy": policy, **row} for policy, curve in curves.items() for row in curve]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def search(design, protocol, suite):
    from .runner import CandidateScorer, _open_protocol

    registration, _, score_ids = load_design(design)
    if suite not in registration["suites"]:
        raise ValueError(f"Suite {suite} was not registered before scoring")
    spec = registration["suites"][suite]
    pool, initial = spec["pool"], spec["initial"]
    parent = Path(design).parent
    root = parent / suite
    root.mkdir(parents=True, exist_ok=True)
    manifest, plan = _open_protocol(Path(protocol))
    binding = {key: registration[key] for key in ("design_hash", "split_hash", "score_ids_hash")}
    semantic = manifest["semantic"]
    if (semantic.get("design") != binding or not set(plan["image_ids"]).issubset(score_ids["ids"])
            or semantic.get("resampling", {}).get("pairing") != registration.get("pairing")):
        raise ValueError("The scoring protocol does not match the registered scoring IDs")
    with FileLock(parent / ".search.lock", timeout=0):
        scorer = CandidateScorer(parent, manifest, plan)
        trajectories = _search_trajectories(root, manifest, registration, suite, spec, scorer)
        queried = {mode for trace in trajectories.values() for mode in _trajectory_modes(trace)}
        audit_modes = [mode for mode in pool if suite == "B" and mode not in queried]
        get_record = partial(scorer.score, source=f"{suite}/audit")
        records = {mode: get_record(mode)[0] for mode in pool if mode in queried or mode in audit_modes}
        scores = {arm: {mode: row["scores"][arm][metric] for mode, row in records.items()}
                  for arm, metric in TARGETS.items()}
        conflict = scores["conflict"]
        reference = shortlist(pool, list(conflict.items())) if suite == "B" else None
        curves = {policy: _curve(trace, pool, conflict, len(initial), reference)
                  for policy, trace in trajectories.items()}
        lists = {policy: [{**trace["shortlist"], "weight": 1.0}] for policy, trace in trajectories.items()}
        exhaustive = random_paths = None
        if suite == "B":
            lists["random_proposal"], lists["direct_random"], curves["random_proposal"], random_paths = exact_b_controls(conflict, spec)
            exhaustive = {arm: [{**shortlist(pool, list(table.items())), "weight": 1.0}]
                          for arm, table in scores.items()}
        else:
            lists["direct_random"] = [{"modes": spec["direct_random"], "weight": 1.0}]
            curves = {policy: [row for row in curve if row["step"] in (3, 6, 9, 12)]
                      for policy, curve in curves.items()}
        metric = "top2_gap" if suite == "B" else "top2_mean_auc"
        primary = curves["conflict"][-1][metric]
        random = curves["random_proposal"][-1][metric]
        main_modes = _trajectory_modes(trajectories["conflict"])
        same_visited = {arm: shortlist(pool, [(mode, table[mode]) for mode in main_modes])
                        for arm, table in scores.items()}
        main_list = set(same_visited["conflict"]["modes"])
        overlap = {arm: len(main_list.intersection(row["modes"])) for arm, row in same_visited.items()}
        attempts = read_json(parent / "score_attempts.json") if (parent / "score_attempts.json").exists() else []
        attempts = [row for row in attempts if row["source"].startswith(suite + "/")]
        cost_files = {"preflight": Path(protocol) / "preflight_cost.json", "roundtrip": parent / "stage_roundtrip.json"}
        preparation = {name: read_json(path) if path.is_file() else None for name, path in cost_files.items()}
        payload = {"schema": 1, "suite": suite, **binding, "protocol_id": manifest["protocol_id"],
                   "policies": lists, "exhaustive": exhaustive, "same_visited": same_visited, "same_visited_overlap": overlap,
                   "random_paths": random_paths, "audit_modes": audit_modes, "curves": curves,
                   "main_efficiency": {"metric": metric, "conflict": primary, "random_proposal": random,
                                       "passed": primary < random if suite == "B" else primary > random},
                   "logical_queries": {key: trace["logical_queries"] for key, trace in trajectories.items()},
                   "unique_scores": len(records), "actual_attempts": attempts, "preparation_costs": preparation,
                   "candidate_history": {mode: {"in_A": mode in PILOT_MODES, "in_B_pool": mode in B_MODES} for mode in records},
                   "trainable_parameters": {mode: row["trainable_parameters"] for mode, row in records.items()},
                   "score_hashes": {mode: row["record_hash"] for mode, row in records.items()}}
        write_locked(root / "shortlists.json", {**payload, "shortlists_hash": content_hash(payload)})
        _write_curves(root / "search_curves.csv", curves)
    return payload
