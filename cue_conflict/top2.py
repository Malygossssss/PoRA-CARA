"""Formal training views, locked internal selection, and delayed official evaluation."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import time

from filelock import FileLock

from kernel_stage_search.cli import load_config
from kernel_stage_search.data import load_source_split, subset_by_id
from kernel_stage_search.export import export_mode_seed_configs
from kernel_stage_search.protocol import content_hash, file_hash, plain, read_json, read_manifest, resolved_identity
from kernel_stage_search.reporting import METRICS, UNITS, load_formal_endpoint, write_formal_endpoint
from stage_ablation import stage_ablation_metadata

from .design import B_MODES, load_design, split_payload
from .protocol import ALL_MODES, KIND, write_locked
from .scoring import delta_metrics


def _signed(record, key):
    return {**record, key: content_hash(record)}


def _read_signed(path, key):
    row = read_json(path)
    if row.get(key) != content_hash({name: value for name, value in row.items() if name != key}):
        raise ValueError(f"Formal artifact hash mismatch: {path}")
    return row


def export_top2(design, output):
    from .runner import _check_inputs

    design_path, output = Path(design).resolve(), Path(output).resolve()
    registration, _, _ = load_design(design_path)
    source = design_path.parent
    scoring = read_manifest(source / "resolved_protocol.json", KIND)
    semantic = scoring["semantic"]
    if semantic.get("design", {}).get("design_hash") != registration["design_hash"]:
        raise ValueError("Formal export requires scores for the registered design")
    config = _check_inputs(scoring, scoring_runtime=False)
    suites = {}
    active = {"BBBB", *B_MODES}
    for name, spec in registration["suites"].items():
        row = _read_signed(source / name / "shortlists.json", "shortlists_hash")
        if (row["design_hash"] != registration["design_hash"] or row["protocol_id"] != scoring["protocol_id"]
                or row["suite"] != name):
            raise ValueError(f"Search shortlist identity drift for {name}")
        policies = dict(row["policies"])
        if row["exhaustive"] is not None:
            policies.update({f"exhaustive_{arm}": lists for arm, lists in row["exhaustive"].items()})
        for lists in policies.values():
            if (not lists or not math.isclose(math.fsum(entry["weight"] for entry in lists), 1.0)
                    or any(len(entry["modes"]) != 2 or len(set(entry["modes"])) != 2 or not set(entry["modes"]).issubset(spec["pool"])
                           or not 0.0 < entry["weight"] <= 1.0 for entry in lists)):
                raise ValueError(f"Invalid shortlisted modes or probability weights for {name}")
            active.update(mode for entry in lists for mode in entry["modes"])
        suites[name] = {"policies": policies, "search_hash": row["shortlists_hash"],
                        "main_efficiency": row["main_efficiency"], "logical_queries": row["logical_queries"],
                        "unique_scores": row["unique_scores"], "actual_attempts": row["actual_attempts"],
                        "preparation_costs": row["preparation_costs"]}
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".export.lock", timeout=0):
        path = output / "formal_runs.json"
        if path.exists():
            saved = _read_signed(path, "manifest_hash")
            _formal_context(path)
            if (saved["design"] != str(design_path) or saved["suites"] != suites
                    or saved["protocol_id"] != scoring["protocol_id"]):
                raise ValueError("Existing formal manifest differs from the locked search")
            return saved
        modes = {mode: mode for mode in ALL_MODES if mode in active}
        runs = export_mode_seed_configs(output, Path(scoring["paths"]["baseline"]), config, semantic, modes,
                                        model_prefix="swin_t_cue_conflict_top2_", formal_split=registration["split_hash"])
        result = _signed({"schema": 1, "design": str(design_path), "design_hash": registration["design_hash"],
                          "split_hash": registration["split_hash"], "protocol_id": scoring["protocol_id"],
                          "source_split": scoring["paths"]["source_split"], "dataset_root": config.DATA.DATA_PATH,
                          "baseline_identity": semantic["identity"], "delta_baseline": semantic["delta_baseline"],
                          "c0_hash": semantic["c0_hash"], "suites": suites, "runs": runs}, "manifest_hash")
        write_locked(path, result)
        return result


def _formal_context(path):
    manifest = _read_signed(path, "manifest_hash")
    design, splits, _ = load_design(manifest["design"])
    keys = [(row["modes"], row["seed"]) for row in manifest["runs"]]
    modes = {mode for mode, _ in keys}
    if (manifest["design_hash"] != design["design_hash"] or manifest["split_hash"] != design["split_hash"]
            or manifest["c0_hash"] != design["c0_hash"] or set(manifest["suites"]) != set(design["suites"])
            or len(keys) != len(set(keys)) or set(keys) != {(mode, seed) for mode in modes for seed in design["training_seeds"]}
            or any(file_hash(row["config"]) != row["config_hash"] for row in manifest["runs"])):
        raise ValueError("Formal design, configuration, or training seed drift")
    return manifest, design, splits


def training_context(config, cfg_path=None):
    formal = config.CUE_CONFLICT
    manifest, _, splits = _formal_context(formal.FORMAL_MANIFEST)
    path = Path(formal.RUN_CONFIG).resolve()
    rows = [row for row in manifest["runs"] if Path(row["config"]).resolve() == path]
    if len(rows) != 1 or (cfg_path is not None and Path(cfg_path).resolve() != path):
        raise ValueError("Training must use the exported config")
    run = rows[0]
    identity = manifest["baseline_identity"]
    expected = {**identity, "training": {**identity["training"], "seed": run["seed"]}}
    if (config.EVAL_MODE or config.THROUGHPUT_MODE or config.TRAIN.AUTO_RESUME or config.MODEL.RESUME_BACKBONE
            or (config.TRAIN.START_EPOCH != 0 and not config.MODEL.RESUME)
            or config.MODEL.INIT_CHECKPOINT_SHA256 != manifest["c0_hash"]
            or "".join(config.MODEL.STAGE_ABLATION.MODES) != run["modes"] or resolved_identity(config) != expected
            or formal.SPLIT_HASH != manifest["split_hash"] or config.DATA.DATA_PATH != manifest["dataset_root"]
            or split_payload(load_source_split(config, manifest["source_split"])) != splits):
        raise ValueError("Training settings or PASCAL IDs differ from the locked v2 run")
    return manifest, splits, run


def build_training_views(config):
    from data.mtl_ds import get_mtl_train_dataloader, get_mtl_val_dataloader
    from kernel_stage_search.data import build_train_view

    manifest, splits, _ = training_context(config)
    source = manifest["source_split"]
    train = subset_by_id(build_train_view(config, training=True, source_split=source), splits["ids"]["train"])
    internal = subset_by_id(build_train_view(config, source_split=source), splits["ids"]["internal"])
    return train, internal, get_mtl_train_dataloader(config, train), get_mtl_val_dataloader(config, internal), None


def _binding(manifest, run, view):
    return {"view": view, "split_hash": manifest["split_hash"], "config_hash": run["config_hash"],
            "manifest_hash": manifest["manifest_hash"]}


def write_internal_endpoint(config, epoch, checkpoint, validation):
    manifest, _, run = training_context(config)
    return write_formal_endpoint(config, epoch, checkpoint, validation, filename="internal_endpoint_299.json",
                                 binding=_binding(manifest, run, "internal"))


def _endpoint(path, manifest, run, view):
    row = load_formal_endpoint(path)
    expected = _binding(manifest, run, view)
    identity = row["training_identity"].get("cue_conflict", {})
    if (any(row.get(key) != value for key, value in expected.items()) or row["modes"] != run["modes"]
            or row["seed"] != run["seed"] or row["c0_hash"] != manifest["c0_hash"] or row["epoch"] != 299
            or identity.get("split_hash") != expected["split_hash"] or identity.get("config_hash") != expected["config_hash"]
            or row["units"] != UNITS or set(row["metrics"]) != set(METRICS)
            or any(not 0 <= value <= (180 if name == "normals_mean" else 1) for name, value in row["metrics"].items())):
        raise ValueError(f"Invalid {view} epoch-299 endpoint: {path}")
    return row


def _run_key(row):
    return row["modes"], row["seed"]


def _internal_records(root, manifest):
    paths = {}
    runs = {_run_key(run): run for run in manifest["runs"]}
    for path in sorted((root / "training").rglob("internal_endpoint_299.json")):
        key = _run_key(read_json(path))
        if key in paths or key not in runs:
            raise ValueError(f"Duplicate or unexpected internal endpoint: {key}")
        paths[key] = path
    if paths.keys() != runs.keys():
        raise ValueError(f"Missing internal epoch-299 endpoints: {sorted(runs.keys() - paths.keys())}")
    return {key: _endpoint(path, manifest, runs[key], "internal") for key, path in paths.items()}


def _select(manifest, design, records):
    seeds = design["training_seeds"]
    reference = manifest["delta_baseline"]
    by_mode = {mode: mean(delta_metrics(records[mode, seed]["metrics"], reference)["delta_m_percent"] for seed in seeds)
               for mode in {row["modes"] for row in manifest["runs"]}}
    suites = {}
    for name, suite in manifest["suites"].items():
        selected = {}
        for policy, lists in suite["policies"].items():
            selected[policy] = []
            for row in lists:
                winner = min(row["modes"], key=lambda mode: (-by_mode[mode], ALL_MODES.index(mode)))
                selected[policy].append({**row, "winner": winner, "internal_means": {mode: by_mode[mode] for mode in row["modes"]},
                                         "reason": "highest mean internal delta_m, ties by global order"})
        suites[name] = selected
    return _signed({"manifest_hash": manifest["manifest_hash"], "suites": suites, "baseline": "BBBB",
                    "endpoint_hashes": {f"{mode}_seed{seed}": row["record_hash"] for (mode, seed), row in records.items()}},
                   "selections_hash")


def select_internal(formal_dir):
    root = Path(formal_dir)
    manifest, design, _ = _formal_context(root / "formal_runs.json")
    with FileLock(root / ".selection.lock", timeout=0):
        selection = _select(manifest, design, _internal_records(root, manifest))
        write_locked(root / "selections.json", selection)
    return selection


def _official_validation(config, splits, checkpoint):
    import torch
    from data.build import build_mtl_eval_loader
    from evaluation.evaluate_utils import PerformanceMeter, get_output
    from models import build_model, build_mtl_model
    from stage_ablation import configure_stage_ablation

    if not torch.cuda.is_available():
        raise RuntimeError("Official evaluation requires a CUDA training host")
    dataset, loader = build_mtl_eval_loader(config, split="val")
    if len(dataset.im_ids) != len(splits["ids"]["official"]) or set(dataset.im_ids) != set(splits["ids"]["official"]):
        raise ValueError("Official evaluation IDs differ from the registered holdout")
    model = build_mtl_model(build_model(config), config)
    configure_stage_ablation(model, config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
    model.cuda().eval()
    meter = PerformanceMeter(config, config.DATA.DBNAME)
    with torch.inference_mode():
        for batch in loader:
            output = model(batch["image"].cuda(non_blocking=True))
            predictions = {task: get_output(output[task], task) for task in config.TASKS}
            targets = {task: batch[task].cuda(non_blocking=True) for task in config.TASKS}
            meter.update(predictions, targets)
    return meter.get_score(verbose=False)


def _official_inputs(root):
    manifest, design, splits = _formal_context(root / "formal_runs.json")
    locked = _read_signed(root / "selections.json", "selections_hash")
    records = _internal_records(root, manifest)
    if locked != _select(manifest, design, records):
        raise ValueError("Locked internal selections differ from the complete internal endpoints")
    winners = {"BBBB"}
    for suite in locked["suites"].values():
        winners.update(row["winner"] for lists in suite.values() for row in lists)
    return manifest, design, splits, locked, records, winners


def evaluate_official(formal_dir):
    root = Path(formal_dir)
    with FileLock(root / ".official.lock", timeout=0):
        manifest, _, splits, locked, records, winners = _official_inputs(root)
        count = 0
        for run in manifest["runs"]:
            if run["modes"] not in winners:
                continue
            internal = records[_run_key(run)]
            checkpoint = Path(internal["checkpoint"])
            destination = root / "official" / run["run_id"]
            endpoint = destination / "official_endpoint_299.json"
            binding = {**_binding(manifest, run, "official"), "selections_hash": locked["selections_hash"]}
            if endpoint.exists():
                record = _endpoint(endpoint, manifest, run, "official")
                if record["selections_hash"] != locked["selections_hash"] or record["checkpoint_hash"] != internal["checkpoint_hash"]:
                    raise ValueError("Official endpoint no longer matches the locked selection/checkpoint")
            else:
                config = load_config(run["config"])
                training_context(config)
                if plain(stage_ablation_metadata(config)) != internal["training_identity"]:
                    raise ValueError("Checkpoint training identity differs from the exported config")
                start = time.perf_counter()
                validation = _official_validation(config, splits, checkpoint)
                config.defrost()
                config.OUTPUT = str(destination)
                config.freeze()
                write_formal_endpoint(config, 299, checkpoint, validation, filename="official_endpoint_299.json",
                                      binding={**binding, "elapsed_seconds": time.perf_counter() - start})
            count += 1
    return {"official_runs": count}


def _per_seed(manifest, design, selections, official):
    reference = manifest["delta_baseline"]

    def weighted(lists, seed):
        pairs = [(official[item["winner"], seed], item["weight"]) for item in lists]
        raw = {key: math.fsum(record["metrics"][key] * weight for record, weight in pairs) for key in METRICS}
        score = math.fsum(delta_metrics(record["metrics"], reference)["delta_m_percent"] * weight for record, weight in pairs)
        return raw, score

    rows, summaries = [], {}
    for name, suite in selections["suites"].items():
        controls = {**suite, "BBBB": [{"winner": "BBBB", "weight": 1.0}]}
        summaries[name] = {}
        for policy, lists in controls.items():
            per_seed = []
            for seed in design["training_seeds"]:
                main_raw, main = weighted(suite["conflict"], seed)
                control_raw, control = weighted(lists, seed)
                if {item["winner"] for item in lists} == {suite["conflict"][0]["winner"]}:
                    control_raw, control = main_raw, main
                difference = main - control
                per_seed.append(difference)
                rows.append({"suite": name, "control": policy, "seed": seed, "conflict_delta_m": main,
                             "control_delta_m": control, "difference_pp": difference,
                             "conflict_metrics": json.dumps(main_raw), "control_metrics": json.dumps(control_raw)})
            summaries[name][policy] = {"mean_pp": mean(per_seed), "sample_std_pp": stdev(per_seed),
                                        "positive_seeds": sum(value > 0.0 for value in per_seed)}
    return rows, summaries


def summarize_top2(formal_dir):
    root = Path(formal_dir)
    manifest, design, _, selections, internal, winners = _official_inputs(root)
    official = {}
    for run in manifest["runs"]:
        key = _run_key(run)
        if run["modes"] in winners:
            path = root / "official" / run["run_id"] / "official_endpoint_299.json"
            row = _endpoint(path, manifest, run, "official")
            if row["selections_hash"] != selections["selections_hash"] or row["checkpoint_hash"] != internal[key]["checkpoint_hash"]:
                raise ValueError("Official endpoint came from a different selection/checkpoint")
            official[key] = row
    rows, comparisons = _per_seed(manifest, design, selections, official)
    thresholds = design["thresholds"]
    result = {"selections_hash": selections["selections_hash"], "comparisons": comparisons,
              "search": manifest["suites"], "decisions": {},
              "official_elapsed_seconds": sum(row["elapsed_seconds"] for row in official.values()),
              "training_costs": {f"{key[0]}_seed{key[1]}": [read_json(path) for path in sorted(
                  (root / "training" / f"swin_t_cue_conflict_top2_{key[0]}_seed{key[1]}").rglob("training_cost.json"))]
                                 for key in internal}}
    narrative = ["# 线索冲突 AUC 双候选验证", ""]
    for suite, policies in comparisons.items():
        checks = {name: policies[name]["mean_pp"] >= thresholds["official_gain_pp"]
                  and policies[name]["positive_seeds"] >= thresholds["positive_seeds"]
                  for name in ("random_proposal", "random", "direct_random")}
        checks.update({name: policies[name]["mean_pp"] >= 0 for name in ("frozen_delta_m", "BBBB")})
        efficiency = manifest["suites"][suite]["main_efficiency"]
        proposal_passed = efficiency["passed"] and checks["random_proposal"]
        result["decisions"][suite] = {"efficiency": efficiency, "official_checks": checks,
                                      "proposal_gain": proposal_passed, "full_method_passed": proposal_passed and all(checks.values())}
        narrative += [f"## {suite} 轮", "", f"搜索效率（{efficiency['metric']}）为 {efficiency['conflict']:.9g}，"
                      f"同预算随机提议为 {efficiency['random_proposal']:.9g}。",
                      f"提议收益门槛{'通过' if proposal_passed else '未通过'}，"
                      f"完整方案门槛{'通过' if result['decisions'][suite]['full_method_passed'] else '未通过'}。", ""]
        for name, values in policies.items():
            outcome = {True: "（通过）", False: "（未通过）", None: ""}[checks.get(name)]
            narrative.append(f"- 相对 {name} 平均差 {values['mean_pp']:+.6f} 个百分点，"
                             f"{values['positive_seeds']}/3 个 seed 为正{outcome}。")
        narrative.append("")
    write_locked(root / "summary.json", result)
    with (root / "per_seed.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "decision.md").write_text("\n".join(narrative), encoding="utf-8")
    return result
