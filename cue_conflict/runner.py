"""Preflight, resumable scoring, rankings, and the paired formal comparison."""

from collections import defaultdict
import csv
import math
import os
from pathlib import Path
import statistics
import tempfile
import time

from filelock import FileLock
import torch

from kernel_stage_search.cli import load_config
from kernel_stage_search.data import build_train_view, dataset_content_hash, index_by_id, valid_labels
from kernel_stage_search.export import export_mode_seed_configs
from kernel_stage_search.features import scoring_numerics
from kernel_stage_search.policy import temporary_stage_modes
from kernel_stage_search.protocol import (TASKS, content_hash, file_hash, make_manifest, plain,
                                          read_json, read_manifest, resolved_identity, write_json)
from kernel_stage_search.reporting import load_formal_endpoint, summarize_records
from stage_ablation import disabled_adapter_parameters, prepare_trainable_parameters, stage_ablation_metadata

from .calibration import RGB_GATE, calibrate, passes_rgb_gate
from .features import load_c0_model
from .design import load_design, split_payload
from .pairs import CELLS, build_matched_plan, fit_contrast_bins
from .protocol import ALL_MODES, KIND, PILOT_MODES, implementation_provenance, load_pair_reference, resolve_inputs, write_locked
from .scoring import (ARMS, ComparisonIndex, check_stage_roundtrip, contrast_diagnostic,
                      delta_metrics, evaluate_candidate, frozen_state_digest)


METHODS = (*ARMS, "frozen_delta_m")
RANK_METRICS = {"conflict": "auc", "random": "auc", "frozen_delta_m": "delta_m_percent"}
CANDIDATES = {"single-stage": PILOT_MODES, "all": ALL_MODES}


def _signed(record, key="record_hash"):
    return {**record, key: content_hash(record)}


def _read_signed(path, key="record_hash"):
    record = read_json(path)
    if record.get(key) != content_hash({k: v for k, v in record.items() if k != key}):
        raise ValueError(f"Artifact hash mismatch: {path}")
    return record


def _label_counts(dataset, split):
    indices = index_by_id(dataset)
    counts = {}
    for subset in ("train", "score", "internal"):
        totals = {task: {"images": 0, "pixels": 0} for task in TASKS}
        for image_id in split["ids"][subset]:
            sample = dataset[indices[image_id]]
            for task, total in totals.items():
                _, valid = valid_labels(task, sample[task])
                pixels = int(valid.sum())
                total["images"] += int(pixels > 0)
                total["pixels"] += pixels
        counts[subset] = totals
    return counts


def preflight(cfg, output, *, reference=None, pair_seed=None, score_ids=None, dataset_root=None):
    started = time.perf_counter()
    if (reference is None) != (pair_seed is None):
        raise ValueError("Pass --reference and --pair-seed together to resample meta-val")
    root = Path(output).resolve()
    if reference is not None:
        reference = Path(reference).resolve()
        if type(pair_seed) is not int or pair_seed < 0:
            raise ValueError("Pair seed must be a nonnegative integer")
        if root == reference or reference in root.parents:
            raise ValueError("Use a separate output directory outside the reference protocol")

    if score_ids is not None and reference is None:
        raise ValueError("Registered score IDs require the original reference and registered pair seed")
    config, split, semantic, paths = resolve_inputs(cfg, check_dataset_files=True, dataset_root=dataset_root)
    selected_ids = split["meta_val_ids"]
    design_binding = pairing = None
    if score_ids is not None:
        score_ids = Path(score_ids).resolve()
        design, splits, score_manifest = load_design(score_ids.with_name("design.json"))
        if (score_ids.name != "score_ids.json" or splits != split_payload(split) or pair_seed != design["pair_seed"]
                or design["c0_hash"] != semantic["c0_hash"]
                or any(semantic["input_hashes"][key] != digest for key, digest in design["input_hashes"].items())):
            raise ValueError("Scoring inputs do not match the registered design")
        selected_ids = score_manifest["ids"]
        design_binding = {key: design[key] for key in ("design_hash", "split_hash", "score_ids_hash")}
        pairing = design.get("pairing")
        previous_coverage = root / "coverage.json"
        if pairing is not None and previous_coverage.is_file():
            saved = read_json(previous_coverage)
            if saved.get("design") != design_binding or saved.get("resampling", {}).get("pairing") != pairing:
                raise ValueError("Use a new output directory for the registered RGB pairing protocol")
    dataset = build_train_view(config, source_split=paths["source_split"])
    settings = semantic["settings"]
    matching, scoring = settings["matching"], settings["scoring"]
    bootstrap_seed = matching["seed"]
    score_matching = matching
    sampling = data_hash = calibration = tolerance_by_gap = provenance = None
    if reference is None:
        train_ids = split["meta_train_ids"]
        bins = fit_contrast_bins(dataset, train_ids, matching)
        train_plan, train_coverage = build_matched_plan(dataset, train_ids, semantic["partners"], matching, bins)
        train_coverage["rgb_contrast_auc"] = contrast_diagnostic(train_plan, scoring, bootstrap_seed,
                                                                quota_complete=train_coverage["quota_complete"])
    else:
        archived, train_coverage = load_pair_reference(reference, semantic)
        reference_inputs = archived["semantic"]
        data_hash = dataset_content_hash(dataset)
        if data_hash != reference_inputs["data_hash"]:
            raise ValueError("Reference inputs differ: data_hash")
        bins = reference_inputs["contrast_bins"]
        sampling = {
            "reference_protocol_id": archived["protocol_id"],
            "reference_coverage_hash": reference_inputs["coverage_hash"],
            "reference_pair_plan_hash": reference_inputs["pair_plan_hash"],
            "contrast_bins_hash": content_hash(bins),
            "meta_train_report_hash": content_hash(train_coverage),
            "pair_seed": pair_seed,
            "bootstrap_seed": bootstrap_seed,
            "model_seed": 0,
        }
        score_matching = {**matching, "seed": pair_seed}
        if pairing is not None:
            provenance = implementation_provenance()
            calibration_binding = {**design_binding, "reference_protocol_id": archived["protocol_id"],
                                   "reference_coverage_hash": reference_inputs["coverage_hash"], "data_hash": data_hash,
                                   "runtime": semantic["numeric_runtime"],
                                   "implementation_hash": provenance["implementation_hash"]}
            calibration, train_coverage = calibrate(root, dataset, split["meta_train_ids"], semantic["partners"],
                                                     matching, scoring, bins, pairing, calibration_binding)
            tolerance_by_gap = calibration["tolerance_by_gap"]
            sampling.update(pairing=pairing, calibration_hash=content_hash(calibration),
                            reference_meta_train_report_hash=sampling["meta_train_report_hash"],
                            meta_train_report_hash=content_hash(train_coverage))

    plan = None
    reports = {"meta_train": train_coverage}
    if calibration is None or calibration["selected_alpha"] is not None:
        options = {"tolerance_by_gap": tolerance_by_gap} if calibration is not None else {}
        plan, score_coverage = build_matched_plan(dataset, selected_ids, semantic["partners"], score_matching, bins, **options)
        if not set(plan["image_ids"]).issubset(selected_ids):
            raise ValueError("Pixel-pair plan includes an image outside the scoring split")
        score_coverage["rgb_contrast_auc"] = contrast_diagnostic(plan, scoring, bootstrap_seed,
                                                                quota_complete=score_coverage["quota_complete"])
        reports["meta_val"] = score_coverage
    ready = plan is not None and all(passes_rgb_gate(report) for report in reports.values())
    coverage = {"status": "ready" if ready else "coverage_only", "settings": matching, "reports": reports,
                "split_counts": semantic["split_counts"], "fit_view": semantic["views"]["fit"],
                "rgb_gate": RGB_GATE}
    if provenance is None and (ready or sampling is not None):
        provenance = implementation_provenance()
    pair_plan_hash = content_hash(plan) if plan is not None and (ready or sampling is not None) else None
    if sampling is not None:
        coverage.update(resampling=sampling, pair_plan_hash=pair_plan_hash, image_ids=[] if plan is None else plan["image_ids"],
                        data_hash=data_hash, implementation_hash=provenance["implementation_hash"],
                        numeric_runtime=semantic["numeric_runtime"])
        semantic["resampling"] = sampling
    if calibration is not None:
        coverage["rgb_calibration"] = calibration
        if plan is None:
            coverage["score_status"] = "not_attempted_training_calibration_failed"
    if design_binding is not None:
        semantic["design"] = design_binding
        coverage["design"] = design_binding
        if plan is not None:
            coverage["valid_labels"] = _label_counts(dataset, splits)

    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / ".preflight.lock", timeout=0):
        write_locked(root / "coverage.json", coverage)
        if design_binding is not None and not (root / "preflight_cost.json").is_file():
            write_json(root / "preflight_cost.json", {"elapsed_seconds": time.perf_counter() - started, **design_binding})
        if not ready:
            return coverage
        if data_hash is None:
            data_hash = dataset_content_hash(dataset)
        semantic.update({"data_hash": data_hash, "pair_plan_hash": pair_plan_hash,
                        "coverage_hash": content_hash(coverage), "contrast_bins": bins,
                        "implementation_hash": provenance["implementation_hash"],
                        "independent_images": len(plan["image_ids"])})
        manifest = make_manifest(KIND, semantic, paths, provenance)
        write_locked(root / "pair_plan.json", plan)
        manifest_path = root / "protocol.json"
        if manifest_path.exists():
            locked = read_manifest(manifest_path, KIND)
            if locked["protocol_id"] != manifest["protocol_id"] or locked["paths"] != manifest["paths"]:
                raise ValueError(f"Existing protocol differs: {manifest_path}. Use a new output directory.")
            return locked
        write_json(manifest_path, manifest)
        return manifest


def _open_protocol(root):
    path = root / "protocol.json"
    if not path.exists() and (root / "coverage.json").exists():
        raise ValueError(f"Preflight did not lock a scoring protocol. See {root / 'coverage.json'}")
    manifest = read_manifest(path, KIND)
    manifest_semantic = manifest["semantic"]
    plan, coverage = (read_json(root / name) for name in ("pair_plan.json", "coverage.json"))
    if (content_hash(plan) != manifest_semantic["pair_plan_hash"] or content_hash(coverage) != manifest_semantic["coverage_hash"]
            or coverage["status"] != "ready" or manifest_semantic["candidate_order"] != list(ALL_MODES)
            or len(plan["image_ids"]) != manifest_semantic["independent_images"]):
        raise ValueError("Scoring plan, coverage or candidate order drift")
    sampling = manifest_semantic.get("resampling")
    if sampling is not None and (sampling != coverage.get("resampling") or coverage.get("image_ids") != plan["image_ids"]
            or sampling["contrast_bins_hash"] != content_hash(manifest_semantic["contrast_bins"])
            or sampling["meta_train_report_hash"] != content_hash(coverage["reports"]["meta_train"])):
        raise ValueError("Resampling reference or coverage drift")
    if sampling is not None and "pairing" in sampling:
        locked = read_json(root / "calibration.json")
        tolerances = locked["tolerance_by_gap"]
        if (content_hash(locked) != sampling["calibration_hash"] or locked != coverage.get("rgb_calibration")
                or locked["selected_alpha"] is None or locked["identity"]["registration"] != sampling["pairing"]
                or locked["train_report_hash"] != sampling["meta_train_report_hash"]
                or any(tolerances != row.get("tolerance_by_gap") for row in coverage["reports"].values())
                or any(abs(row[arm]["positive"]["contrast"] - row[arm]["distractor"]["contrast"]) > tolerances[str(row["gap"])]
                       for row in plan["records"] for arm in ARMS)):
            raise ValueError("The locked calibration or scored RGB tolerances differ from preflight")
    if "design" in manifest_semantic and (manifest_semantic["design"] != coverage.get("design")
            or set(plan["image_ids"]) != {row["image_id"] for row in plan["records"]}):
        raise ValueError("Registered scoring view or pixel-pair images drifted")
    return manifest, plan


def _check_inputs(manifest, scoring_runtime):
    config, _, current, paths = resolve_inputs(manifest["paths"]["settings"], scoring_runtime=scoring_runtime,
                                               dataset_root=manifest["paths"].get("dataset_root"))
    if not scoring_runtime:
        current.pop("numeric_runtime")
    semantic = manifest["semantic"]
    if paths != manifest["paths"] or any(semantic[key] != value for key, value in current.items()):
        raise ValueError("Locked input hashes, model configuration or numerical runtime changed. Run a new preflight.")
    if semantic["implementation_hash"] != implementation_provenance()["implementation_hash"]:
        raise ValueError("Scoring implementation changed after preflight. Run a new preflight.")
    return config


def _candidate_identity(manifest, mode):
    return {"protocol_id": manifest["protocol_id"], "pair_plan_hash": manifest["semantic"]["pair_plan_hash"], "modes": mode}


def _check_candidate(record, identity, semantic):
    if record["identity"] != identity or set(record["scores"]) != set(METHODS):
        raise ValueError("Candidate identity or scoring methods differ")
    frozen = record["scores"]["frozen_delta_m"]
    expected_delta = delta_metrics(frozen["raw_metrics"], semantic["delta_baseline"])
    if any(expected_delta[key] != frozen[key] for key in expected_delta) or not all(
            frozen["valid_pixels"][task] > 0 and frozen["metric_counts"][task] for task in TASKS):
        raise ValueError("Candidate is missing full-image metrics or counts")
    quota = semantic["settings"]["matching"]["comparisons_per_cell"]
    keys = {"/".join(cell) for cell in CELLS}
    for arm in ARMS:
        report = record["scores"][arm]
        if set(report["cells"]) != keys or set(report["tasks"]) != set(TASKS) or report["comparisons"] != quota * len(keys):
            raise ValueError("Candidate is missing matched AUC cells or tasks")
        basic = ("auc", "interval", "tie_rate")
        task_fields = ("auc", "interval", "unique_auc", "unique_interval", "shared_auc", "shared_interval")
        for row, fields in [(report, basic), *((cell, basic) for cell in report["cells"].values()),
                            *((task, task_fields) for task in report["tasks"].values())]:
            for name in fields:
                value = row[name]
                bounds = value if name.endswith("interval") else [value, value]
                if len(bounds) != 2 or not 0 <= bounds[0] <= bounds[1] <= 1:
                    raise ValueError("Invalid candidate AUC or interval")
        if any(sum(report["cells"][key][count] for count in ("wins", "ties", "losses")) != quota for key in keys):
            raise ValueError("Missing locked comparison counts")
    cost = record["cost"]
    images = semantic["independent_images"]
    if (cost["images"] != images or cost["forward_calls"] != math.ceil(images / semantic["settings"]["scoring"]["batch_size"])
            or not 0 <= cost["forward_seconds"] <= cost["elapsed_seconds"] < math.inf
            or not isinstance(record["readout_hash"], str) or len(record["readout_hash"]) != 64
            or not isinstance(record["c0_state_digest"], str) or len(record["c0_state_digest"]) != 64):
        raise ValueError("Incomplete candidate readout or forward accounting")
    return record


def _candidate(root, manifest, mode, allow_retry):
    path = root / "scores" / f"{mode}.json"
    try:
        return _check_candidate(_read_signed(path), _candidate_identity(manifest, mode), manifest["semantic"])
    except (OSError, ValueError, KeyError, TypeError):
        if not allow_retry:
            raise
        return None


def _rank(records, modes):
    ranked = {}
    for method, metric in RANK_METRICS.items():
        values = {mode: records[mode]["scores"][method][metric] for mode in modes}
        ordered = sorted(modes, key=lambda mode: -values[mode])
        ties = defaultdict(list)
        for mode in ordered:
            ties[values[mode]].append(mode)
        ranks = {score: ordered.index(group[0]) + 1 for score, group in ties.items()}
        ranked[method] = [{"rank": ranks[values[mode]], "modes": mode, "score": values[mode],
                           "ties": ties[values[mode]]} for mode in ordered]
    return ranked


def _winners(records, execution, diagnostic):
    modes = execution["candidate_order"]
    ranked = _rank(records, modes)
    equivalent = defaultdict(list)
    for mode in modes:
        equivalent[records[mode]["readout_hash"]].append(mode)
    costs = {field: sum(records[mode]["cost"][field] for mode in modes)
             for field in ("images", "forward_calls", "forward_seconds", "elapsed_seconds")}
    winners = _signed({"schema": 1, "run": execution, "methods": {key: rows[0] for key, rows in ranked.items()},
                       "all_readouts_identical": len(equivalent) == 1,
                       "all_scores_tied": all(len(rows[0]["ties"]) == len(modes) for rows in ranked.values()),
                       "identical_readouts": [equal for equal in equivalent.values() if len(equal) > 1],
                       "score_hashes": {mode: records[mode]["record_hash"] for mode in modes},
                       "shared_cost": costs, "stage_roundtrip": diagnostic}, "winners_hash")
    return ranked, winners


def _write_rankings(path, ranked, records):
    fields = ["method", "rank", "modes", "score", "ties", "images", "forward_calls", "forward_seconds",
              "elapsed_seconds", "tie_rate", "interval_low", "interval_high",
              *[f"{task}_{kind}auc" for task in TASKS for kind in ("", "unique_", "shared_")],
              "semseg_miou", "human_miou", "saliency_miou", "normals_mean"]
    fd, temp = tempfile.mkstemp(prefix="rankings.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for method in METHODS:
                for row in ranked[method]:
                    candidate = records[row["modes"]]
                    score = candidate["scores"][method]
                    data = {"method": method, **row, "ties": "|".join(row["ties"]), **candidate["cost"]}
                    if method in ARMS:
                        low, high = score["interval"]
                        data.update({"tie_rate": score["tie_rate"], "interval_low": low, "interval_high": high})
                        data.update({f"{task}_{metric}": score["tasks"][task][metric] for task in TASKS
                                     for metric in ("auc", "unique_auc", "shared_auc")})
                    else:
                        data.update(score["raw_metrics"])
                    writer.writerow(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _score_locked(root, manifest, plan, candidate_set, config, dataset):
    modes = CANDIDATES[candidate_set]
    semantic = manifest["semantic"]
    settings = semantic["settings"]["scoring"]
    reference = semantic["delta_baseline"]
    execution = {"protocol_id": manifest["protocol_id"], "pair_plan_hash": semantic["pair_plan_hash"],
                 "candidate_set": candidate_set, "candidate_order": list(modes), "images": len(plan["image_ids"])}
    write_locked(root / "run.json", execution)
    records = {mode: _candidate(root, manifest, mode, allow_retry=True) for mode in modes}
    diagnostic_path = root / "stage_roundtrip.json"
    if diagnostic_path.is_file():
        saved = _read_signed(diagnostic_path)
        if saved["run"] != execution or not saved["results"]["repeated_bbbb_identical"]:
            raise ValueError("Invalid stage roundtrip for the locked run")
    else:
        saved = None
    if saved is None or None in records.values():
        sampling = semantic.get("resampling")
        bootstrap_seed = semantic["settings"]["matching"]["seed"] if sampling is None else sampling["bootstrap_seed"]
        layout = ComparisonIndex.from_plan(plan, settings["bootstrap_replicates"], settings["bootstrap_confidence"],
                                           bootstrap_seed)
        device, batch_size = settings["device"], settings["batch_size"]
        with scoring_numerics():
            if sampling is None:
                model = load_c0_model(config, device)
            else:
                # The model is initialized and loaded on CPU before moving to the scoring device.
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(sampling["model_seed"])
                    model = load_c0_model(config, device)
            state = frozen_state_digest(model)
            if any(record["c0_state_digest"] != state for record in records.values() if record is not None):
                raise ValueError("Cached candidates use a different loaded C0 state")
            if saved is None:
                diagnostic = check_stage_roundtrip(model, config, dataset, plan, device, batch_size)
                if not diagnostic["repeated_bbbb_identical"] or frozen_state_digest(model) != state:
                    write_json(root / "failed_stage_roundtrip.json", diagnostic)
                    raise ValueError("BBBB did not repeat exactly or the C0 state changed during the roundtrip")
                saved = _signed({"run": execution, "results": diagnostic, "c0_state_digest": state})
                write_json(diagnostic_path, saved)
            elif saved["c0_state_digest"] != state:
                raise ValueError("Cached stage roundtrip uses a different loaded C0 state")
            for mode, cached in records.items():
                if cached is not None:
                    continue
                scored = evaluate_candidate(model, config, dataset, plan, layout, mode, device, batch_size, reference)
                if frozen_state_digest(model) != state:
                    raise ValueError(f"Frozen C0 parameters or buffers changed during {mode}")
                scores = {method: scored[method] for method in METHODS}
                record = _signed({"identity": _candidate_identity(manifest, mode), "scores": scores, "c0_state_digest": state,
                                  "cost": scored["cost"], "readout_hash": scored["readout_hash"]})
                records[mode] = _check_candidate(record, record["identity"], semantic)
                write_json(root / "scores" / f"{mode}.json", record)
                print(f"Scored {mode} ({sum(value is not None for value in records.values())}/{len(modes)})", flush=True)
    if {record["c0_state_digest"] for record in records.values()} != {saved["c0_state_digest"]}:
        raise ValueError("Completed candidates do not share the roundtrip's C0 state")
    ranked, winners = _winners(records, execution, saved["results"])
    _write_rankings(root / "rankings.csv", ranked, records)
    write_json(root / "winners.json", winners)
    return winners


def score(protocol, candidate_set, output):
    protocol_root, root = Path(protocol).resolve(), Path(output).resolve()
    if root == protocol_root:
        raise ValueError("Use a separate output directory for candidate scores")
    manifest, plan = _open_protocol(protocol_root)
    config = _check_inputs(manifest, scoring_runtime=True)
    dataset = build_train_view(config, source_split=manifest["paths"]["source_split"])
    if dataset_content_hash(dataset) != manifest["semantic"]["data_hash"]:
        raise ValueError("Dataset source bytes changed after the protocol was locked")
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / ".score.lock", timeout=0):
        write_locked(root / "resolved_protocol.json", manifest)
        return _score_locked(root, manifest, plan, candidate_set, config, dataset)


class CandidateScorer:
    """Evaluate one requested mode and share only the validated full-score cache."""

    def __init__(self, output, manifest, plan):
        self.root, self.manifest, self.plan = Path(output), manifest, plan
        self.semantic = manifest["semantic"]
        self.settings = self.semantic["settings"]["scoring"]
        self.config = _check_inputs(manifest, scoring_runtime=True)
        write_locked(self.root / "resolved_protocol.json", manifest)
        self.model = None
        self.diagnostic_path = self.root / "stage_roundtrip.json"
        self.diagnostic = _read_signed(self.diagnostic_path) if self.diagnostic_path.exists() else None
        if self.diagnostic is not None and (self.diagnostic["protocol_id"] != manifest["protocol_id"]
                or not self.diagnostic["results"]["repeated_bbbb_identical"]):
            raise ValueError("Cached roundtrip does not match the scoring protocol")
        self.attempts_path = self.root / "score_attempts.json"
        self.attempts = read_json(self.attempts_path) if self.attempts_path.exists() else []
        interrupted = [row for row in self.attempts if row["status"] == "running"]
        for attempt in interrupted:
            mode = attempt["mode"]
            score_path = self.root / "scores" / f"{mode}.json"
            if score_path.exists():
                existing = self.cached(mode)
                if existing["first_request"] != attempt["source"]:
                    raise ValueError("Interrupted attempt has a different score-cache owner")
                attempt.update(status="complete", record_hash=existing["record_hash"], **existing["cost"])
            else:
                attempt["status"] = "interrupted"
        if interrupted:
            write_json(self.attempts_path, self.attempts)

    def _initialize(self):
        dataset = build_train_view(self.config, source_split=self.manifest["paths"]["source_split"])
        if dataset_content_hash(dataset) != self.semantic["data_hash"]:
            raise ValueError("Dataset source bytes changed after preflight")
        sample = self.semantic["resampling"]
        layout = ComparisonIndex.from_plan(self.plan, self.settings["bootstrap_replicates"],
                                           self.settings["bootstrap_confidence"], sample["bootstrap_seed"])
        device, batch_size = self.settings["device"], self.settings["batch_size"]
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(sample["model_seed"])
            model = load_c0_model(self.config, device, freeze=False)
        prepare_trainable_parameters(model, self.config)
        self.trainable = {id(value): value.numel() for value in model.parameters() if value.requires_grad}
        model.requires_grad_(False)
        state = frozen_state_digest(model)
        if self.diagnostic is None:
            results = check_stage_roundtrip(model, self.config, dataset, self.plan, device, batch_size)
            if not results["repeated_bbbb_identical"] or frozen_state_digest(model) != state:
                raise ValueError("Stage roundtrip changed the frozen model")
            self.diagnostic = _signed({"protocol_id": self.manifest["protocol_id"], "results": results,
                                       "c0_state_digest": state})
            write_json(self.diagnostic_path, self.diagnostic)
        elif self.diagnostic["c0_state_digest"] != state:
            raise ValueError("Loaded C0 does not match the cached roundtrip")
        self.model, self.dataset, self.layout = model, dataset, layout

    def cached(self, mode):
        record = _candidate(self.root, self.manifest, mode, allow_retry=False)
        if (self.diagnostic is None or record["c0_state_digest"] != self.diagnostic["c0_state_digest"]
                or type(record.get("trainable_parameters")) is not int or record["trainable_parameters"] < 1):
            raise ValueError("Cached score uses a different C0 or lacks a trainable parameter count")
        return record

    def score(self, mode, source):
        if mode not in ALL_MODES:
            raise ValueError(f"Unknown candidate: {mode}")
        score_path = self.root / "scores" / f"{mode}.json"
        if score_path.exists():
            return self.cached(mode), True
        attempt = {"mode": mode, "source": source, "status": "running"}
        self.attempts.append(attempt)
        write_json(self.attempts_path, self.attempts)
        start = time.perf_counter()
        try:
            with scoring_numerics():
                if self.model is None:
                    self._initialize()
                with temporary_stage_modes(self.model, self.config, mode):
                    disabled = {id(value) for value in disabled_adapter_parameters(self.model)}
                trainable = sum(size for key, size in self.trainable.items() if key not in disabled)
                scored = evaluate_candidate(self.model, self.config, self.dataset, self.plan, self.layout, mode,
                                            self.settings["device"], self.settings["batch_size"],
                                            self.semantic["delta_baseline"], progress=attempt)
                state = self.diagnostic["c0_state_digest"]
                if frozen_state_digest(self.model) != state:
                    self.model = None
                    raise ValueError(f"Frozen C0 changed during {mode}")
            identity = _candidate_identity(self.manifest, mode)
            record = _signed({"identity": identity, "c0_state_digest": state,
                              "scores": {method: scored[method] for method in METHODS},
                              "readout_hash": scored["readout_hash"], "cost": scored["cost"],
                              "trainable_parameters": trainable, "first_request": source})
            _check_candidate(record, identity, self.semantic)
            write_json(score_path, record)
            attempt.update(status="complete", record_hash=record["record_hash"], **record["cost"])
            return record, False
        except BaseException:
            attempt["status"] = "failed"
            raise
        finally:
            attempt["wall_seconds"] = time.perf_counter() - start
            write_json(self.attempts_path, self.attempts)


def export(run, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    manifest = read_manifest(run / "resolved_protocol.json", KIND)
    semantic = manifest["semantic"]
    execution = read_json(run / "run.json")
    if (execution != {"protocol_id": manifest["protocol_id"], "pair_plan_hash": semantic["pair_plan_hash"],
                      "candidate_set": "all", "candidate_order": list(ALL_MODES), "images": semantic["independent_images"]}):
        raise ValueError("Export requires the same locked protocol and all 81 candidates")
    records = {mode: _candidate(run, manifest, mode, allow_retry=False) for mode in ALL_MODES}
    saved = _read_signed(run / "stage_roundtrip.json")
    if (saved["run"] != execution or not saved["results"]["repeated_bbbb_identical"]
            or {record["c0_state_digest"] for record in records.values()} != {saved["c0_state_digest"]}):
        raise ValueError("Export requires the verified shared C0 and stage roundtrip")
    _, expected = _winners(records, execution, saved["results"])
    if _read_signed(run / "winners.json", "winners_hash") != expected:
        raise ValueError("Locked winners differ from the complete candidate records")
    config = _check_inputs(manifest, scoring_runtime=False)
    groups = {"BBBB": "BBBB", **{f"{method}_winner": expected["methods"][method]["modes"] for method in METHODS}}
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".export.lock", timeout=0):
        formal_path = output / "formal_runs.json"
        if formal_path.exists():
            formal = _read_signed(formal_path, "manifest_hash")
            if (formal["protocol_id"] != manifest["protocol_id"] or formal["winners_hash"] != expected["winners_hash"]
                    or any(file_hash(row["config"]) != row["config_hash"] for row in formal["runs"])):
                raise ValueError(f"Existing formal export differs: {formal_path}. Use a new output directory.")
            return formal
        runs = export_mode_seed_configs(output, Path(manifest["paths"]["baseline"]), config, semantic, groups,
                                        model_prefix="swin_t_cue_conflict_formal_")
        formal = _signed({"schema": 1, "protocol_id": manifest["protocol_id"], "c0_hash": semantic["c0_hash"],
                          "groups": groups, "runs": runs, "seeds": [0, 1, 2], "endpoint_epoch": 299,
                          "baseline_identity": semantic["identity"],
                          "winners_hash": expected["winners_hash"], "winner_scores": expected["methods"],
                          "search_costs": expected["shared_cost"], "stage_roundtrip": expected["stage_roundtrip"],
                          "matching": semantic["settings"]["matching"], "views": semantic["views"],
                          "independent_images": semantic["independent_images"], "split_counts": semantic["split_counts"],
                          "delta_baseline": semantic["delta_baseline"], "delta_baseline_source": semantic["delta_baseline_source"]},
                         "manifest_hash")
        write_json(formal_path, formal)
        return formal


def summarize(formal_dir):
    root = Path(formal_dir).resolve()
    manifest = _read_signed(root / "formal_runs.json", "manifest_hash")
    endpoints = defaultdict(list)
    for path in sorted((root / "training").rglob("formal_endpoint_299.json")):
        record = _read_signed(path)
        endpoints[(record["modes"], record["seed"])].append(path)
    needed = {(row["modes"], row["seed"]) for row in manifest["runs"]}
    missing, extra = needed - endpoints.keys(), endpoints.keys() - needed
    duplicates = [key for key, files in endpoints.items() if len(files) != 1]
    if missing or extra or duplicates:
        raise ValueError(f"Expected one epoch-299 endpoint per exported run. Missing={sorted(missing)}, "
                         f"unexpected={sorted(extra)}, duplicates={sorted(duplicates)}")
    records, training_costs = [], {}
    for row in manifest["runs"]:
        if file_hash(row["config"]) != row["config_hash"]:
            raise ValueError(f"Exported config hash changed for {row['run_id']}")
        config = load_config(row["config"])
        expected = manifest["baseline_identity"]
        expected_identity = {**expected, "training": {**expected["training"], "seed": row["seed"]}}
        if resolved_identity(config) != expected_identity:
            raise ValueError(f"Inherited baseline configuration changed for {row['run_id']}")
        path = endpoints[(row["modes"], row["seed"])][0]
        record = load_formal_endpoint(path)
        if record["c0_hash"] != manifest["c0_hash"] or record["training_identity"] != plain(stage_ablation_metadata(config)):
            raise ValueError(f"Endpoint does not match exported C0 and training configuration: {row['run_id']}")
        cost_path = path.parent / "training_cost.json"
        training_costs[row["run_id"]] = read_json(cost_path) if cost_path.exists() else None
        records.append(record)
    result = summarize_records(records, manifest["groups"])
    for group in result["groups"].values():
        rows = group["per_seed"]
        for row in rows:
            row["delta_m_percent"] = delta_metrics(row["metrics"], manifest["delta_baseline"])["delta_m_percent"]
        group["delta_m_percent"] = _seed_summary([row["delta_m_percent"] for row in rows])
    comparisons = {}
    conflict = result["groups"]["conflict_winner"]
    for name in ("random_winner", "frozen_delta_m_winner"):
        control = result["groups"][name]
        differences = [a["delta_m_percent"] - b["delta_m_percent"] for a, b in zip(conflict["per_seed"], control["per_seed"])]
        comparisons[name] = {"same_structure": conflict["modes"] == control["modes"],
                             "conflict_minus_control_delta_m_percentage_points": _seed_summary(differences)}
    result.update({key: manifest[key] for key in ("protocol_id", "matching", "views", "independent_images", "split_counts",
                   "search_costs", "stage_roundtrip", "delta_baseline", "delta_baseline_source", "winner_scores")})
    result.update({"training_costs": training_costs, "paired_winner_comparisons": comparisons,
                   "conclusion_scope": "Comparison of winner selection at official val epoch 299"})
    write_json(root / "summary.json", result)
    return result


def _seed_summary(values):
    return {"per_seed": dict(zip(("0", "1", "2"), values)), "mean": statistics.mean(values),
            "sample_std": statistics.stdev(values)}
