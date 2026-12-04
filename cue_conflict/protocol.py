"""Resolve and fingerprint all inputs before building the scoring view."""

from importlib.metadata import PackageNotFoundError, version
import os
import platform
from itertools import product
from pathlib import Path

import numpy as np
import torch
import yaml

from compute_delta_m import PAPER_ST_DEFAULTS, TASK_SPECS
from kernel_stage_search.cli import load_config, numeric_runtime
from kernel_stage_search.data import load_source_split
from kernel_stage_search.protocol import (PROJECT_ROOT, TASKS, code_provenance, content_hash,
                                          file_hash, read_json, read_manifest, resolved_identity, resolve_path, write_json)
from stage_ablation import resolve_stage_modes


KIND = "cue-conflict"
ALL_MODES = tuple("".join(modes) for modes in product("BPG", repeat=4))
PILOT_MODES = tuple(mode for mode in ALL_MODES if sum(letter != "B" for letter in mode) <= 1)
DELTA_TASKS = ("semseg", "human", "saliency", "normals")
DELTA_BASELINE = {TASK_SPECS[task]["metric"]: PAPER_ST_DEFAULTS[TASK_SPECS[task]["metric"]] for task in DELTA_TASKS}
SOURCES = {"semseg": "semseg/VOC12 or semseg/pascal-context", "human_parts": "human_parts",
           "normals": "normals_distill masked by pascal-context/trainval", "sal": "sal_distill"}
MATCHING_KEYS = {
    "seed", "stable_degrees", "changed_degrees", "gaps", "directions", "contrast_quantiles",
    "contrast_samples_per_image_gap", "comparisons_per_cell",
    "min_images_per_cell", "max_comparisons_per_image_cell", "min_interior_texture_fraction",
}
SCORING_KEYS = {"device", "batch_size", "bootstrap_replicates", "bootstrap_confidence"}


def _require_files(paths):
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required input file(s): {', '.join(missing[:12])} ({len(missing)} total)")


def _settings(path):
    settings = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or set(settings) != {"baseline", "source_split", "matching", "scoring"}:
        raise ValueError("Expected baseline, source_split, matching and scoring in the cue-conflict YAML")
    matching, scoring = settings["matching"], settings["scoring"]
    if not isinstance(matching, dict) or not isinstance(scoring, dict) or set(matching) != MATCHING_KEYS or set(scoring) != SCORING_KEYS:
        raise ValueError("Missing or unknown matching/scoring settings")
    positive_keys = ("contrast_samples_per_image_gap", "comparisons_per_cell", "min_images_per_cell",
                     "max_comparisons_per_image_cell")
    if any(type(matching[key]) is not int or matching[key] < 1 for key in positive_keys):
        raise ValueError("Matching quotas and calibration sample counts must be positive integers")
    if type(matching["seed"]) is not int or matching["seed"] < 0:
        raise ValueError("Seed must be a nonnegative integer")
    if not 0 <= matching["stable_degrees"] < matching["changed_degrees"] <= 180:
        raise ValueError("Invalid normals angles")
    gaps, directions, quantiles = matching["gaps"], matching["directions"], matching["contrast_quantiles"]
    if not gaps or any(type(gap) is not int or not 0 < gap < 448 for gap in gaps) or gaps != sorted(set(gaps)):
        raise ValueError("Expected unique, increasing positive gaps below 448")
    if not directions or set(directions) - {"horizontal", "vertical"} or len(set(directions)) != len(directions):
        raise ValueError("Expected unique horizontal/vertical directions")
    if (quantiles != sorted(set(quantiles)) or any(not 0 < q < 1 for q in quantiles)
            or 0.75 not in quantiles or sum(q > 0.75 for q in quantiles) < 1):
        raise ValueError("Contrast quantiles must include and subdivide the upper quartile")
    if (matching["min_images_per_cell"] > matching["comparisons_per_cell"]
            or not 0.5 <= matching["min_interior_texture_fraction"] <= 1):
        raise ValueError("Inconsistent image quota or interior texture fraction")
    if (type(scoring["batch_size"]) is not int or scoring["batch_size"] < 1
            or type(scoring["bootstrap_replicates"]) is not int or scoring["bootstrap_replicates"] < 1
            or not 0 < scoring["bootstrap_confidence"] < 1):
        raise ValueError("Invalid batch or bootstrap settings")
    if torch.device(scoring["device"]).type not in {"cpu", "cuda"}:
        raise ValueError("Scoring device must be CPU or CUDA")
    return settings


def _baseline_hashes(path):
    hashes = {}
    pending = [Path(path)]
    while pending:
        path = pending.pop().resolve()
        try:
            key = path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            key = str(path)
        if key in hashes:
            continue
        hashes[key] = file_hash(path)
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        pending.extend(path.parent / parent for parent in config.get("BASE", []) if parent)
    return hashes


def _validated_groups(config):
    if (tuple(config.TASKS) != TASKS or resolve_stage_modes(config) != list("BBBB")
            or config.DATA.DBNAME != "PASCALContext" or list(config.DATA.IMG_SIZE) != [448, 448]
            or config.TRAIN.SKIP_DECODER_CKPT or config.MODEL.KERNEL_SEARCH.ENABLED
            or config.MODEL.RESUME or config.MODEL.RESUME_BACKBONE or config.TRAIN.AUTO_RESUME
            or config.TRAIN.EPOCHS != 300 or config.MODEL.STAGE_ABLATION.WORLD_SIZE != 1):
        raise ValueError("Expected the four-task 448px BBBB formal baseline with full C0 initialization")
    lora = config.MODEL.MTLORA
    names, ranks = lora.AGMTLORA_GROUP_NAMES, lora.AGMTLORA_GROUP_RANKS
    group = dict(lora.AGMTLORA_TASK_TO_GROUP)
    expected = {"semseg": "human_parts", "human_parts": "semseg", "normals": "sal", "sal": "normals"}
    if (len(names) != 2 or set(group) != set(TASKS) or set(group.values()) != set(names)
            or lora.AGMTLORA_PARTITION_GRANULARITY != "global"
            or any(dict(mapping) != group for mapping in lora.AGMTLORA_TASK_TO_GROUP_BY_STAGE.values())):
        raise ValueError("Expected two fixed global groups across four stages")
    partners = {task: next((other for other in TASKS if other != task and group[task] == group[other]), None)
                for task in TASKS}
    rank_by_group = dict(zip(names, map(list, ranks)))
    if partners != expected or rank_by_group != {group["semseg"]: [16]*4, group["normals"]: [48]*4}:
        raise ValueError("Unexpected task partners or resolved group ranks")
    return partners, rank_by_group


def _check_dataset_files(data, ids):
    required = []
    for name in ids:
        required.extend(data / directory / (name + suffix) for directory, suffix in (
            ("JPEGImages", ".jpg"), ("pascal-context/trainval", ".mat"), ("human_parts", ".mat"),
            ("normals_distill", ".png"), ("sal_distill", ".png")))
        voc, context = (data / "semseg" / directory / (name + ".png") for directory in ("VOC12", "pascal-context"))
        required.append(voc if voc.is_file() else context)
    _require_files(required)
    if not (data / "ImageSets" / "Parts").is_dir():
        raise FileNotFoundError(f"Missing PASCAL parts-index directory: {data / 'ImageSets' / 'Parts'}")


def implementation_provenance():
    provenance = code_provenance()
    extra_files = [*(PROJECT_ROOT / "cue_conflict").glob("*.py"), *(PROJECT_ROOT / "evaluation").glob("*.py"),
                   PROJECT_ROOT / "scripts/search_cue_conflict.py", PROJECT_ROOT / "compute_delta_m.py"]
    provenance["implementation_hash"] = content_hash({"common": provenance["implementation_hash"],
        "cue_conflict": {path.relative_to(PROJECT_ROOT).as_posix(): file_hash(path) for path in extra_files}})
    return provenance


def _numeric_runtime(device):
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Locked scoring device requires CUDA. Set scoring.device to cpu in a new protocol to use CPU.")
    dependencies = {}
    for package in ("torchvision", "timm", "scipy", "opencv-python", "opencv-python-headless", "Pillow"):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            continue
    return {**numeric_runtime(device), "numpy": np.__version__, "python": platform.python_version(),
            "platform": platform.platform(), "cpu": platform.processor(), "model_dtype": "float32",
            "dependencies": dependencies, "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cudnn_deterministic": True, "float32_matmul_precision": "highest"}


def resolve_inputs(path, *, check_dataset_files=False, scoring_runtime=True, dataset_root=None):
    path = Path(path).resolve()
    settings = _settings(path)
    baseline, source_split = (Path(resolve_path(settings[key])) for key in ("baseline", "source_split"))
    _require_files([baseline, source_split])
    config = load_config(baseline)
    partners, ranks = _validated_groups(config)
    c0 = Path(resolve_path(config.MODEL.INIT_CHECKPOINT))
    grouping = Path(config.MODEL.AGMTLORA.GROUPING_JSON)
    data = Path(dataset_root).resolve() if dataset_root else Path(resolve_path(config.DATA.DATA_PATH))
    official = [data / "ImageSets" / "Context" / f"{name}.txt" for name in ("train", "val")]
    _require_files([c0, grouping, *official])
    c0_hash = file_hash(c0)
    if c0_hash != config.MODEL.INIT_CHECKPOINT_SHA256:
        raise ValueError("C0 checkpoint SHA256 differs from the resolved baseline")
    config.defrost()
    config.DATA.DATA_PATH = str(data)
    config.DATA.PASCAL = str(data)
    config.MODEL.INIT_CHECKPOINT = str(c0)
    config.freeze()
    split = load_source_split(config, source_split)
    if check_dataset_files:
        _check_dataset_files(data, split["official_train_ids"])
    runtime = _numeric_runtime(torch.device(settings["scoring"]["device"])) if scoring_runtime else {}
    semantic = {
        "identity": resolved_identity(config), "c0_hash": c0_hash, "split_id": content_hash(split),
        "input_hashes": {"settings": file_hash(path), "baseline": _baseline_hashes(baseline),
                         "grouping": file_hash(grouping), "source_split": file_hash(source_split),
                         "official_train": file_hash(official[0]), "official_val": file_hash(official[1])},
        "split_counts": {name: len(ids) for name, ids in split.items()}, "partners": partners, "ranks": ranks,
        "annotation_sources": SOURCES, "views": {"fit": "official-train/meta-train/eval-transform",
            "score": "official-train/meta-val/eval-transform", "formal": "official-val"},
        "candidate_order": list(ALL_MODES), "settings": {key: settings[key] for key in ("matching", "scoring")},
        "numeric_runtime": runtime, "delta_baseline": DELTA_BASELINE,
        "delta_baseline_source": "compute_delta_m.PAPER_ST_DEFAULTS",
    }
    paths = {"settings": str(path), "baseline": str(baseline), "c0": str(c0), "source_split": str(source_split)}
    if dataset_root is not None:
        paths["dataset_root"] = str(data)
    return config, split, semantic, paths


def load_pair_reference(root, current):
    """Verify the archived seed-0 inputs before reusing its bins and meta-train coverage."""
    manifest = read_manifest(root / "protocol.json", KIND)
    reference = manifest["semantic"]
    coverage = read_json(root / "coverage.json")
    if content_hash(coverage) != reference["coverage_hash"] or coverage["status"] != "ready":
        raise ValueError("Reference coverage must be ready and match its locked hash")

    matching = reference["settings"]["matching"]
    if "resampling" in reference or matching["seed"] != 0:
        raise ValueError("Reference must be an original preflight with matching seed 0")
    # Allow relocation of configuration files and a different runtime/device. The resolved
    # settings, model identity, split, and source bytes remain binding.
    excluded = {"input_hashes", "numeric_runtime", "settings"}
    drift = [key for key, value in current.items() if key not in excluded and reference.get(key) != value]
    drift.extend(f"input_hashes.{key}" for key, value in current["input_hashes"].items()
                 if key not in {"baseline", "settings"} and reference["input_hashes"].get(key) != value)
    if current["settings"]["matching"] != matching:
        drift.append("settings.matching")
    if any(reference["settings"]["scoring"].get(key) != value for key, value in current["settings"]["scoring"].items()
           if key != "device"):
        drift.append("settings.scoring")
    if drift:
        raise ValueError(f"Reference inputs differ: {', '.join(drift)}")

    bins = reference["contrast_bins"]
    train_report = coverage["reports"]["meta_train"]
    if (coverage["settings"] != matching or coverage["split_counts"] != reference["split_counts"]
            or coverage["fit_view"] != reference["views"]["fit"]
            or train_report["images_scanned"] != reference["split_counts"]["meta_train_ids"]
            or not train_report["quota_complete"] or train_report["rgb_contrast_auc"]["separated_arms"]
            or train_report["contrast_bins"] != bins or set(bins) != set(map(str, matching["gaps"]))):
        raise ValueError("Reference meta-train coverage or contrast bins differ from the locked inputs")
    return manifest, train_report


def write_locked(path, value):
    if Path(path).exists():
        if read_json(path) != value:
            raise ValueError(f"Existing artifact differs: {path}. Use a new output directory.")
    else:
        write_json(path, value)
