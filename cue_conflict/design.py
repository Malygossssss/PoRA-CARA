"""Immutable v2 search registration and four disjoint PASCAL ID lists."""

import hashlib
from pathlib import Path

import numpy as np
from filelock import FileLock

from kernel_stage_search.cli import load_config
from kernel_stage_search.data import load_source_split
from kernel_stage_search.protocol import content_hash, file_hash, read_json, resolve_path

from .calibration import RGB_PAIRING
from .protocol import ALL_MODES, PILOT_MODES, _settings, write_locked


DEFAULT_CFG = "configs/cue_conflict/swin_t_pascal_fine_contrast.yaml"
C0_SHA256 = "b05959165782d239377e0ab144ff52f6426c3f0327c4851235ba75ff67e20281"
B_MODES = tuple(mode for mode in ALL_MODES if mode.count("G") == 2 and "P" not in mode)
ID_COUNTS = {"train": 3998, "score": 500, "internal": 500, "official": 5105}
SALT = "cue-top2-v1|"
TARGETS = {"conflict": "auc", "random": "auc", "frozen_delta_m": "delta_m_percent"}


def split_payload(source):
    def key(image_id):
        return hashlib.sha256((SALT + image_id).encode("utf-8")).hexdigest(), image_id

    dev = sorted(source["meta_val_ids"], key=key)
    ids = {"train": source["meta_train_ids"], "score": dev[:500], "internal": dev[500:],
           "official": source["official_val_ids"]}
    if {name: len(values) for name, values in ids.items()} != ID_COUNTS:
        raise ValueError("Expected the 3998/500/500/5105 PASCAL split")
    if len(set().union(*map(set, ids.values()))) != sum(ID_COUNTS.values()):
        raise ValueError("The four registered ID lists must be unique and disjoint")
    if set(ids["train"] + ids["score"] + ids["internal"]) != set(source["official_train_ids"]):
        raise ValueError("The three train-side lists must cover official train")
    return {"schema": 1, "source_split_id": content_hash(source), "salt": SALT, "ids": ids,
            "counts": ID_COUNTS, "id_hashes": {name: content_hash(values) for name, values in ids.items()},
            "disjoint": True, "covers_official_train": True}


def _suite_specs(names):
    suites = {"B": {"pool": list(B_MODES), "initial": list(B_MODES[:2]), "budget": 4}}
    if "C" in names:
        initial = ["BBBB", "PPPP", "GGGG"]
        remaining = [mode for mode in ALL_MODES if mode not in initial]
        permutation = np.random.Generator(np.random.PCG64(0)).permutation(remaining).tolist()
        direct = np.random.Generator(np.random.PCG64(1)).permutation(ALL_MODES).tolist()
        suites["C"] = {"pool": list(ALL_MODES), "initial": initial, "budget": 12,
                       "random_next": permutation[:9], "direct_random": direct[:2],
                       "permutation_hashes": [content_hash(permutation), content_hash(direct)],
                       "numpy_version": np.__version__, "random_seeds": [0, 1]}
    return suites


def lock_design(suites, output, cfg=DEFAULT_CFG, dataset_root=None, development_modes=(), pairing=None):
    if suites not in ("B", "B,C"):
        raise ValueError("Register B or B,C before collecting any prospective scores")
    if pairing is not None and pairing != RGB_PAIRING["name"]:
        raise ValueError(f"Unknown pairing protocol: {pairing}")
    known = set(PILOT_MODES) | set(development_modes)
    if known - set(ALL_MODES):
        raise ValueError("Unknown development mode")
    if overlap := sorted(known.intersection(B_MODES)):
        raise ValueError(f"B candidates used during development: {overlap}. Register a revised pool before scoring.")
    settings = _settings(cfg)
    config = load_config(resolve_path(settings["baseline"]))
    if config.MODEL.INIT_CHECKPOINT_SHA256 != C0_SHA256:
        raise ValueError("The registered baseline must declare the original C0 hash")
    config.defrost()
    config.DATA.DATA_PATH = str(Path(dataset_root).resolve()) if dataset_root else resolve_path(config.DATA.DATA_PATH)
    config.freeze()
    source = load_source_split(config, resolve_path(settings["source_split"]))
    splits = split_payload(source)
    score_ids = {"schema": 1, "split_hash": content_hash(splits), "ids": splits["ids"]["score"]}
    record = {"schema": 1, "suites": _suite_specs(suites.split(",")), "split_hash": content_hash(splits),
              "score_ids_hash": content_hash(score_ids), "c0_hash": C0_SHA256, "pair_seed": 0,
              "training_seeds": [0, 1, 2], "epoch": 299, "shortlist_size": 2,
              "thresholds": {"official_gain_pp": 0.05, "positive_seeds": 2},
              "gp": {"kernel": "exp(-Hamming)", "noise_variance": 1e-6, "ucb_beta": 2.0},
              "targets": TARGETS, "development_modes": [mode for mode in ALL_MODES if mode in known],
              "input_hashes": {"settings": file_hash(cfg), "source_split": file_hash(resolve_path(settings["source_split"]))}}
    if pairing is not None:
        record["pairing"] = RGB_PAIRING
    design = {**record, "design_hash": content_hash(record)}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".design.lock", timeout=0):
        if (output / "design.json").is_file():
            write_locked(output / "design.json", design)
        write_locked(output / "splits.json", splits)
        write_locked(output / "score_ids.json", score_ids)
        write_locked(output / "design.json", design)
    return design


def load_design(path):
    path = Path(path)
    design = read_json(path)
    payload = {name: value for name, value in design.items() if name != "design_hash"}
    splits = read_json(path.with_name("splits.json"))
    score_ids = read_json(path.with_name("score_ids.json"))
    if (design.get("design_hash") != content_hash(payload) or design.get("split_hash") != content_hash(splits)
            or design.get("score_ids_hash") != content_hash(score_ids) or score_ids["split_hash"] != design["split_hash"]
            or score_ids["ids"] != splits["ids"]["score"]):
        raise ValueError("Design or split artifact hash mismatch")
    return design, splits, score_ids
