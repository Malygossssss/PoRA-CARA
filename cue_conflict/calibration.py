"""Lock a gap-specific RGB tolerance using only the existing training view."""

import math
from pathlib import Path

from filelock import FileLock

from kernel_stage_search.protocol import content_hash, read_json, write_json

from .pairs import build_matched_plan
from .protocol import write_locked
from .scoring import contrast_diagnostic


RGB_PAIRING = {"name": "rgb-gap-v1", "scale": "reference_meta_train_iqr", "alphas": [0.05, 0.10, 0.20],
               "selection": "first_training_quota_and_global_rgb_gate_pass",
               "match": "absolute_contrast_gap_in_both_arms_within_existing_stratum"}
RGB_GATE = "Global matched RGB AUC image-bootstrap interval must include 0.5 in both arms and views."


def training_iqr(bins, matching):
    quantiles = matching["contrast_quantiles"]
    if 0.25 not in quantiles or 0.75 not in quantiles:
        raise ValueError("The reference bins must contain the meta-train first and third quartiles")
    q1, q3 = quantiles.index(0.25), quantiles.index(0.75)
    values = {gap: definition["edges"][q3] - definition["edges"][q1] for gap, definition in bins.items()}
    if not all(math.isfinite(value) and value > 0 for value in values.values()):
        raise ValueError("Expected a positive finite meta-train RGB IQR per gap")
    return values


def passes_rgb_gate(report):
    diagnostic = report["rgb_contrast_auc"]
    return report["quota_complete"] and not diagnostic["separated_arms"] and diagnostic.get("complete_cells", True)


def _training_trial(path, dataset, ids, partners, matching, scoring, bins, identity):
    if path.is_file():
        saved = read_json(path)
        if (saved.pop("trial_hash") != content_hash(saved) or saved["identity"] != identity):
            raise ValueError(f"Calibration trial changed: {path}. Use a new protocol directory.")
        return saved
    plan, report = build_matched_plan(dataset, ids, partners, matching, bins,
                                      tolerance_by_gap=identity["tolerance_by_gap"])
    report["rgb_contrast_auc"] = contrast_diagnostic(plan, scoring, matching["seed"],
                                                    quota_complete=report["quota_complete"])
    trial = {"identity": identity, "pair_plan_hash": content_hash(plan), "report": report}
    write_json(path, {**trial, "trial_hash": content_hash(trial)})
    return trial


def calibrate(root, dataset, ids, partners, matching, scoring, bins, registration, binding):
    """Test registered alphas in order. This interface accepts only training IDs."""
    if registration != RGB_PAIRING:
        raise ValueError("Unknown RGB pairing calibration registration")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    trial_root = root / "calibration"
    iqr = training_iqr(bins, matching)
    identity = {**binding, "registration": registration, "training_ids_hash": content_hash(ids),
                "matching_hash": content_hash(matching), "scoring_hash": content_hash(scoring),
                "contrast_bins_hash": content_hash(bins), "iqr_by_gap": iqr}
    trials = []
    selection = None
    with FileLock(root / ".calibration.lock", timeout=0):
        for alpha in registration["alphas"]:
            thresholds = {gap: alpha * value for gap, value in iqr.items()}
            trial_identity = {**identity, "alpha": alpha, "tolerance_by_gap": thresholds}
            path = trial_root / f"alpha_{alpha:.2f}.json"
            if not path.is_file():
                print(f"Calibrating RGB gap alpha={alpha:.2f} on {len(ids)} meta-train images", flush=True)
            trial = _training_trial(path, dataset, ids, partners, matching, scoring, bins, trial_identity)
            report = trial["report"]
            passed = passes_rgb_gate(report)
            diagnostic = report["rgb_contrast_auc"]
            trials.append({"alpha": alpha, "tolerance_by_gap": thresholds, "passed": passed,
                           "quota_complete": report["quota_complete"], "separated_arms": diagnostic["separated_arms"],
                           "rgb": {arm: {key: arm_report[key] for key in ("auc", "interval")}
                                   for arm, arm_report in diagnostic.get("arms", {}).items()},
                           "train_report_hash": content_hash(report), "train_pair_plan_hash": trial["pair_plan_hash"],
                           "artifact": path.relative_to(root).as_posix(), "trial_hash": content_hash(trial)})
            print(f"RGB calibration alpha={alpha:.2f}: {'passed' if passed else 'failed'}", flush=True)
            if passed:
                selection = alpha
                break
        result = {"schema": 1, "identity": identity, "trials": trials, "selected_alpha": selection,
                  "tolerance_by_gap": trials[-1]["tolerance_by_gap"] if selection is not None else None,
                  "train_report_hash": trials[-1]["train_report_hash"],
                  "train_pair_plan_hash": trials[-1]["train_pair_plan_hash"]}
        write_locked(root / "calibration.json", result)
    return result, report
