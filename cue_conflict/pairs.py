"""Fit image-only contrast strata and lock two arms of matched comparisons."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

import numpy as np

from kernel_stage_search.data import index_by_id, sample_fingerprint, valid_labels
from kernel_stage_search.protocol import TASKS


STABLE, CHANGED, AMBIGUOUS, INVALID = range(4)
RELATIONS = ("stable", "changed", "ambiguous", "invalid")
POSITIVES = ("unique", "shared")
DISTRACTORS = ("partner", "texture")
CELLS = tuple((task, positive, distractor) for task in TASKS for positive in POSITIVES for distractor in DISTRACTORS)
MEAN = np.array([0.485, 0.456, 0.406])[:, None, None]
STD = np.array([0.229, 0.224, 0.225])[:, None, None]


def _relation(task, first, second, valid, stable, changed):
    if task == "normals":
        angle = np.degrees(np.arccos(np.clip(np.sum(first * second, axis=-1), -1, 1)))
        # Absorb float64 roundoff at the two inclusive angular boundaries.
        result = np.where(angle <= stable + 1e-10, STABLE,
                          np.where(angle >= changed - 1e-10, CHANGED, AMBIGUOUS))
    else:
        result = np.where(first == second, STABLE, CHANGED)
    return np.where(valid, result, INVALID).astype(np.int8)


def classify_pair(target, partner, labels, first, second, stable_degrees=10, changed_degrees=30):
    """Return ordered relations for two (y, x) points in raw transformed task labels."""
    first, second = tuple(first), tuple(second)
    if first == second:
        raise ValueError("A pixel pair requires different endpoints")
    result = []
    for task in (target, partner):
        values, valid = valid_labels(task, labels[task])
        if any(y < 0 or y >= valid.shape[0] or x < 0 or x >= valid.shape[1] for y, x in (first, second)):
            raise ValueError("Pair endpoint is outside the label map")
        relation = _relation(task, values[first], values[second], valid[first] & valid[second],
                             stable_degrees, changed_degrees)
        result.append(RELATIONS[int(relation)])
    return tuple(result)


def _local_rgb(image):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[0] != 3 or not np.isfinite(image).all():
        raise ValueError("Expected a finite transformed [3,H,W] RGB image")
    rgb = np.clip(image * STD + MEAN, 0, 1)
    height, width = rgb.shape[-2:]
    padded = np.pad(rgb, ((0, 0), (1, 1), (1, 1)), mode="edge")
    return sum(padded[:, y:y + height, x:x + width] for y in range(3) for x in range(3)) / 9


def _lattice(shape, direction, gap):
    height, width = shape
    dy, dx = (0, 1) if direction == "horizontal" else (1, 0)
    if gap * dy >= height or gap * dx >= width:
        empty = np.empty(0, dtype=np.int64)
        return (empty, empty), (empty, empty), (dy, dx)
    y, x = np.indices((height - gap * dy, width - gap * dx))
    y, x = y.ravel(), x.ravel()
    return (y, x), (y + gap * dy, x + gap * dx), (dy, dx)


def _contrast(rgb, first, second):
    return np.linalg.norm(rgb[:, first[0], first[1]] - rgb[:, second[0], second[1]], axis=0)


def _samples(dataset, ids):
    indices = index_by_id(dataset)
    if len(ids) != len(set(ids)) or set(ids) - indices.keys():
        raise ValueError("Expected unique image IDs present in the dataset")
    for name in ids:
        sample = dataset[indices[name]]
        if str(sample["meta"]["image"]) != name:
            raise ValueError(f"Dataset ID drift for {name}")
        yield name, sample


def fit_contrast_bins(dataset, ids, settings):
    """Use only eval-transform RGB from meta-train, with equal samples per image/gap."""
    rng = np.random.default_rng(settings["seed"])
    by_gap = {gap: [] for gap in settings["gaps"]}
    lattices = {}
    for _, sample in _samples(dataset, ids):
        rgb = _local_rgb(sample["image"])
        shape = rgb.shape[-2:]
        for gap, values in by_gap.items():
            key = (shape, gap)
            if key not in lattices:
                parts = [_lattice(shape, direction, gap)[:2] for direction in settings["directions"]]
                lattices[key] = [tuple(np.concatenate([part[end][axis] for part in parts]) for axis in range(2))
                                 for end in range(2)]
            first, second = lattices[key]
            indices = rng.choice(len(first[0]), min(len(first[0]), settings["contrast_samples_per_image_gap"]), replace=False)
            values.append(_contrast(rgb, tuple(axis[indices] for axis in first), tuple(axis[indices] for axis in second)))
    quantiles = settings["contrast_quantiles"]
    bins = {}
    for gap, values in by_gap.items():
        if not values or not any(map(len, values)):
            raise ValueError(f"No meta-train RGB pairs for gap {gap}")
        contrasts = np.concatenate(values)
        edges = np.quantile(contrasts, quantiles, method="linear").tolist()
        bounds = [0.0, *edges, math.sqrt(3)]
        bins[str(gap)] = {"edges": edges, "ranges": [list(pair) for pair in zip(bounds, bounds[1:])],
                          "texture_minimum": edges[quantiles.index(0.75)], "samples": len(contrasts)}
    return bins


@dataclass
class LatticePairs:
    first: tuple
    second: tuple
    contrast: np.ndarray
    relations: dict
    direction: str
    gap: int

    def describe(self, index, task, partner, interior=False):
        return {"points": [[int(axis[index]) for axis in end] for end in (self.first, self.second)],
                "target_relation": RELATIONS[self.relations[task][index]],
                "partner_relation": RELATIONS[self.relations[partner][index]],
                "contrast": float(self.contrast[index]), "interior_texture": interior}


def _interior(labels, tasks, lattice, step, rows, settings):
    interior = rows
    for offset in range(1, lattice.gap):
        start = tuple(axis[interior] for axis in lattice.first)
        point = tuple(axis + offset * delta for axis, delta in zip(start, step))
        stable = np.ones(len(interior), dtype=bool)
        for task in tasks:
            values, valid = labels[task]
            stable &= _relation(task, values[start], values[point], valid[point],
                                settings["stable_degrees"], settings["changed_degrees"]) == STABLE
        interior = interior[stable]
        if not len(interior):
            break
    return interior


def _contrast_bounds(sorted_values, centers, tolerance):
    # Round the search outward, then remove any boundary values that fail the exact predicate.
    left = np.searchsorted(sorted_values, np.nextafter(centers - tolerance, -np.inf), side="left")
    right = np.searchsorted(sorted_values, np.nextafter(centers + tolerance, np.inf), side="right")
    for boundary, side in ((left, "right"), (right, "left")):
        while True:
            edge = boundary if side == "right" else boundary - 1
            values = sorted_values[np.clip(edge, 0, len(sorted_values) - 1)]
            invalid = (left < right) & (np.abs(values - centers) > tolerance)
            if not invalid.any():
                break
            boundary[invalid] = np.searchsorted(sorted_values, values[invalid], side=side)
    return left, right


def _available(pool, original, used):
    return pool[~np.isin(pool, [original, *used])]


def _bounded_control(lattice, positive, negative, positive_pool, negative_pool, rng,
                     replace_positive, replace_negative, used, tolerance):
    contrast = lattice.contrast
    if not replace_positive and not replace_negative:
        return (positive, negative) if abs(contrast[positive] - contrast[negative]) <= tolerance else None
    pools = (positive_pool, negative_pool)
    original = (positive, negative)
    replaces = (replace_positive, replace_negative)
    if any(replace and not len(pool) for pool, replace in zip(pools, replaces)):
        return None
    # Conditioning a uniform draw on eligibility keeps the ordinary control uniform.
    for _ in range(16):
        a, b = (int(rng.choice(pool)) if replace else index
                for pool, index, replace in zip(pools, original, replaces))
        if ((replace_positive and (a == positive or a in used[0]))
                or (replace_negative and (b == negative or b in used[1]))):
            continue
        if abs(contrast[a] - contrast[b]) <= tolerance:
            return a, b

    # Count feasible ordered replacements without materializing the Cartesian product.
    left, right = (_available(pool, index, used[role]) if replace else np.array([index])
                   for role, (pool, index, replace) in enumerate(zip(pools, original, replaces)))
    if not len(left) or not len(right):
        return None
    right = right[np.argsort(contrast[right], kind="stable")]
    start, stop = _contrast_bounds(contrast[right], contrast[left], tolerance)
    cumulative = np.cumsum(stop - start)
    if not cumulative[-1]:
        return None
    slot = int(rng.integers(cumulative[-1]))
    index = int(np.searchsorted(cumulative, slot, side="right"))
    offset = slot if index == 0 else slot - cumulative[index - 1]
    return int(left[index]), int(right[start[index] + offset])


def build_random_control(lattice, task, partner, positive, negative, positive_pool, negative_pool, rng,
                         *, replace_positive, replace_negative, used, interior=False, tolerance=None):
    """Draw replacements on target relation and joint endpoint validity within the locked stratum."""
    if tolerance is not None:
        selected = _bounded_control(lattice, positive, negative, positive_pool, negative_pool, rng,
                                    replace_positive, replace_negative, used, tolerance)
        if selected is None:
            return None
        result = {}
        for role, index, replaced, previous in zip(("positive", "distractor"), selected,
                                                   (replace_positive, replace_negative), used):
            if replaced:
                previous.add(index)
            result[role] = lattice.describe(index, task, partner, role == "distractor" and interior)
            result[role]["replaced"] = replaced
        return result
    result = {}
    for role, index, pool, replace, previous in (
        ("positive", positive, positive_pool, replace_positive, used[0]),
        ("distractor", negative, negative_pool, replace_negative, used[1]),
    ):
        if replace:
            # Rejection preserves uniform sampling without inspecting the partner relation.
            if len(pool) <= len(previous) + (index not in previous):
                raise ValueError("No distinct valid random-control replacement")
            candidate = index
            while candidate == index or candidate in previous:
                candidate = int(rng.choice(pool))
            previous.add(candidate)
            index = candidate
        result[role] = lattice.describe(index, task, partner, role == "distractor" and interior)
        result[role]["replaced"] = replace
    return result


def _stratum_matches(lattice, indices, task, partner, inside, pools, bounded=False):
    target, other = (lattice.relations[key][indices] for key in (task, partner))
    valid = (target != INVALID) & (other != INVALID)
    positive_pool = indices[valid & (target == CHANGED)]
    negative_pool = indices[valid & (target == STABLE)]
    unique = indices[(target == CHANGED) & (other == STABLE)]
    shared = indices[(target == CHANGED) & (other == CHANGED)]
    partner_only = indices[(target == STABLE) & (other == CHANGED)]
    texture = indices[(target == STABLE) & (other == STABLE)]
    if inside is None:
        texture = texture[:0]
        interior, exterior = texture, texture
    else:
        interior, exterior = texture[inside[texture]], texture[~inside[texture]]
    pools.update({"unique": len(unique), "shared": len(shared), "partner": len(partner_only), "texture": len(texture),
                  "interior_texture": len(interior), "ordinary_changed": len(positive_pool),
                  "ordinary_stable": len(negative_pool)})
    for positive_kind, positive in (("unique", unique), ("shared", shared)):
        capacity = min(len(positive), len(positive_pool) - 1) if positive_kind == "unique" else len(positive)
        if capacity < 1:
            continue
        partner_count = min(capacity, len(partner_only), len(negative_pool) - 1)
        if partner_count > 0:
            yield (task, positive_kind, "partner"), (positive, positive_pool, negative_pool, {False: (partner_count, partner_only)})
        interior_count = min(capacity, len(interior))
        exterior_count = min(capacity if bounded else capacity - interior_count, len(exterior))
        if interior_count or exterior_count:
            yield (task, positive_kind, "texture"), (positive, positive_pool, negative_pool,
                                                      {True: (interior_count, interior), False: (exterior_count, exterior)})


def _comparison(name, cell, partner, lattice, bucket, conflict, control):
    return {"image_id": name, "task": cell[0], "partner": partner, "cell": list(cell),
            "direction": lattice.direction, "gap": lattice.gap, "contrast_bin": bucket,
            "conflict": conflict, "random": control,
            "contrast_difference": {arm: pairs["positive"]["contrast"] - pairs["distractor"]["contrast"]
                                    for arm, pairs in (("conflict", conflict), ("random", control))}}


def _bounded_stratum(entry, name, cell, partner, interior, tolerance, used, rng):
    lattice, bucket, positives, positive_pool, negative_pool, matches = entry
    task, positive_kind, distractor_kind = cell
    negatives = matches[interior][1]
    negatives = negatives[np.argsort(lattice.contrast[negatives], kind="stable")]
    ordered_positives = rng.permutation(positives)
    start, stop = _contrast_bounds(lattice.contrast[negatives], lattice.contrast[ordered_positives], tolerance)
    used_positive, used_negative, used_control = used
    for a, left, right in zip(ordered_positives, start, stop):
        if a in used_positive or left == right:
            continue
        candidates = negatives[left:right]
        private = bool(used_negative)
        if private:
            candidates = candidates[~np.isin(candidates, list(used_negative))]
        # Shuffle lazily. Most positives accept the first uniformly drawn distractor.
        for last in range(len(candidates) - 1, -1, -1):
            choice = int(rng.integers(last + 1))
            b = candidates[choice]
            control = build_random_control(lattice, task, partner, a, b, positive_pool, negative_pool, rng,
                                           replace_positive=positive_kind == "unique",
                                           replace_negative=distractor_kind == "partner",
                                           used=used_control, interior=interior, tolerance=tolerance)
            if control is not None:
                used_positive.add(a)
                used_negative.add(b)
                conflict = {"positive": lattice.describe(a, task, partner),
                            "distractor": lattice.describe(b, task, partner, interior)}
                yield _comparison(name, cell, partner, lattice, bucket, conflict, control)
                break
            if not private:
                # Use a private array on the rare retry path; never reorder the sorted pool.
                candidates = candidates.copy()
                private = True
            candidates[choice] = candidates[last]


def _draw_bounded_image_matches(name, cell, partner, strata, cap, rng, tolerance_by_gap):
    if not strata:
        return []
    rows = []
    # An interior and exterior draw in one stratum share the same used endpoints.
    ledgers = defaultdict(lambda: (set(), set(), (set(), set())))
    for interior in (True, False):
        weights = [entry[-1].get(interior, (0,))[0] for entry in strata]
        draws = {}
        count = 0
        while count < cap:
            cumulative = np.cumsum(weights)
            if not cumulative[-1]:
                break
            index = int(np.searchsorted(cumulative, rng.integers(cumulative[-1]), side="right"))
            entry = strata[index]
            if index not in draws:
                draws[index] = _bounded_stratum(entry, name, cell, partner, interior,
                                                 tolerance_by_gap[str(entry[0].gap)], ledgers[index], rng)
            row = next(draws[index], None)
            if row is None:
                weights[index] = 0
                continue
            rows.append(row)
            weights[index] -= 1
            count += 1
    return rows


def _draw_image_matches(name, cell, partner, strata, cap, rng, tolerance_by_gap=None):
    if tolerance_by_gap is not None:
        return _draw_bounded_image_matches(name, cell, partner, strata, cap, rng, tolerance_by_gap)
    # Sample conceptual rows across strata, then construct only the retained comparisons.
    selected = defaultdict(dict)
    for interior in (True, False):
        lengths = [entry[-1].get(interior, (0,))[0] for entry in strata]
        cumulative = np.cumsum([0, *lengths])
        total = int(cumulative[-1])
        for row in rng.choice(total, min(total, cap), replace=False):
            stratum = int(np.searchsorted(cumulative[1:], row, side="right"))
            samples = selected[stratum]
            samples[interior] = samples.get(interior, 0) + 1
    records = []
    task, positive_kind, distractor_kind = cell
    for stratum, samples in selected.items():
        lattice, bucket, positives, positive_pool, negative_pool, matches = strata[stratum]
        positive_rows = iter(rng.choice(positives, sum(samples.values()), replace=False))
        used = (set(), set())
        for interior, count in samples.items():
            _, negatives = matches[interior]
            for a, b in zip(positive_rows, rng.choice(negatives, count, replace=False)):
                conflict = {"positive": lattice.describe(a, task, partner),
                            "distractor": lattice.describe(b, task, partner, interior)}
                control = build_random_control(lattice, task, partner, a, b, positive_pool, negative_pool, rng,
                    replace_positive=positive_kind == "unique", replace_negative=distractor_kind == "partner",
                    used=used, interior=interior)
                records.append(_comparison(name, cell, partner, lattice, bucket, conflict, control))
    return records


def _image_pools(name, sample, partners, settings, bins, rng, pools, match_counts, tolerance_by_gap):
    rgb = _local_rgb(sample["image"])
    labels = {task: valid_labels(task, sample[task]) for task in TASKS}
    if any(mask.shape != rgb.shape[-2:] for _, mask in labels.values()):
        raise ValueError(f"Image and label geometry drift for {name}")
    strata = defaultdict(list)
    for gap in settings["gaps"]:
        definition = bins[str(gap)]
        for direction in settings["directions"]:
            first, second, step = _lattice(rgb.shape[-2:], direction, gap)
            contrasts = _contrast(rgb, first, second)
            relations = {task: _relation(task, values[first], values[second], mask[first] & mask[second],
                                         settings["stable_degrees"], settings["changed_degrees"])
                         for task, (values, mask) in labels.items()}
            lattice = LatticePairs(first, second, contrasts, relations, direction, gap)
            buckets = np.searchsorted(definition["edges"], contrasts, side="right")
            interiors = {}
            for task, partner in partners.items():
                key = frozenset((task, partner))
                if key not in interiors:
                    texture = np.flatnonzero((relations[task] == STABLE) & (relations[partner] == STABLE)
                                             & (contrasts >= definition["texture_minimum"]))
                    interior = np.zeros(len(contrasts), dtype=bool)
                    interior[_interior(labels, (task, partner), lattice, step, texture, settings)] = True
                    interiors[key] = interior
            for bucket in range(len(definition["ranges"])):
                indices = np.flatnonzero(buckets == bucket)
                if not len(indices):
                    continue
                is_texture_bin = contrasts[indices[0]] >= definition["texture_minimum"]
                for task, partner in partners.items():
                    inside = interiors[frozenset((task, partner))] if is_texture_bin else None
                    for cell, entry in _stratum_matches(lattice, indices, task, partner, inside, pools[task],
                                                        bounded=tolerance_by_gap is not None):
                        strata[cell].append((lattice, bucket, *entry))
                        match_counts[cell].update({"total": sum(count for count, _ in entry[-1].values()),
                                                  "interior": entry[-1].get(True, (0,))[0]})
    cap = settings["max_comparisons_per_image_cell"]
    return {cell: _draw_image_matches(name, cell, partners[cell[0]], entries, cap, rng, tolerance_by_gap)
            for cell, entries in strata.items()}


def _select(rows_by_image, limit, image_minimum, cap, interior_minimum, rng):
    # Reserve the minimum independent images, prioritizing those that can satisfy both constraints.
    names = list(rows_by_image)
    names = [names[index] for index in rng.permutation(len(names))]
    interior, exterior = {}, {}
    for name in names:
        shuffled = [rows_by_image[name][index] for index in rng.permutation(len(rows_by_image[name]))]
        interior[name] = [row for row in shuffled if row["conflict"]["distractor"]["interior_texture"]]
        exterior[name] = [row for row in shuffled if not row["conflict"]["distractor"]["interior_texture"]]
    selected, counts = [], Counter()
    preferred = sorted(names, key=lambda name: not interior[name])
    for name in preferred[:min(image_minimum, limit)]:
        selected.append((interior[name] or exterior[name]).pop())
        counts[name] += 1
    remaining = interior_minimum - sum(row["conflict"]["distractor"]["interior_texture"] for row in selected)
    for name in names:
        for _ in range(min(len(interior[name]), cap - counts[name], max(0, remaining), limit - len(selected))):
            selected.append(interior[name].pop())
            counts[name] += 1
            remaining -= 1
    for _ in range(cap):
        for name in sorted(names, key=lambda name: counts[name]):
            options = exterior[name] or interior[name]
            if len(selected) < limit and counts[name] < cap and options:
                selected.append(options.pop())
                counts[name] += 1
    return selected, counts


def _distribution(values):
    if not values:
        return {"count": 0}
    series = np.asarray(values)
    return {"count": len(series), "min": float(series.min()), "max": float(series.max()),
            "mean": float(series.mean()), "median": float(np.median(series))}


def _arm_coverage(rows, arm):
    by_bin = defaultdict(list)
    for row in rows:
        by_bin[f"{row['gap']}/{row['contrast_bin']}"].append(row)
    distributions = {key: {role: _distribution([row[arm][role]["contrast"] for row in values])
                            for role in ("positive", "distractor")} for key, values in sorted(by_bin.items())}
    return {"bins": distributions, "contrast_difference": _distribution([r["contrast_difference"][arm] for r in rows]),
            "absolute_contrast_difference": _distribution([abs(r["contrast_difference"][arm]) for r in rows])}


def _replacement_coverage(records):
    report = {}
    for role, disagreement in (("positive", "stable"), ("distractor", "changed")):
        counts = Counter(row["random"][role]["partner_relation"] for row in records if row["random"][role]["replaced"])
        total = sum(counts.values())
        report[role] = {"counts": dict(counts), "replacements": total,
                        "disagreement_fraction": counts[disagreement] / total if total else None}
    return report


def build_matched_plan(dataset, ids, partners, settings, bins, *, tolerance_by_gap=None):
    """Build one immutable list of records, including random controls, and diagnose all 16 quota cells."""
    if tolerance_by_gap is not None and (set(tolerance_by_gap) != set(bins)
            or any(not math.isfinite(value) or value < 0 for value in tolerance_by_gap.values())):
        raise ValueError("Expected a nonnegative finite RGB tolerance for every gap")
    rng = np.random.default_rng(settings["seed"])
    per_cell, pools, matches = defaultdict(dict), defaultdict(Counter), defaultdict(Counter)
    fingerprints, shapes = {}, {}
    for name, sample in _samples(dataset, ids):
        rows = _image_pools(name, sample, partners, settings, bins, rng, pools, matches, tolerance_by_gap)
        if rows:
            fingerprints[name] = sample_fingerprint(sample)
            shapes[name] = list(sample["image"].shape[-2:])
        for cell, records in rows.items():
            per_cell[cell][name] = records
    quota, min_images, cap = (settings[key] for key in (
        "comparisons_per_cell", "min_images_per_cell", "max_comparisons_per_image_cell"))
    records, cells = [], {}
    for cell in CELLS:
        texture = cell[2] == "texture"
        min_interior = math.ceil(quota * settings["min_interior_texture_fraction"]) if texture else 0
        image_rows = per_cell[cell]
        selected, counts = _select(image_rows, quota, min_images, cap, min_interior, rng)
        inside = sum(r["conflict"]["distractor"]["interior_texture"] for r in selected)
        deficits = {"comparisons": quota - len(selected), "images": max(0, min_images - len(counts)),
                    "interior_texture": max(0, min_interior - inside)}
        cell_key = "/".join(cell)
        for number, row in enumerate(selected):
            row["record_id"] = f"{cell_key}/{number:04d}"
        cells[cell_key] = {"matched": matches[cell]["total"], "matched_interior": matches[cell]["interior"],
            "matched_images": len(per_cell[cell]), "selected": len(selected), "independent_images": len(counts),
            "image_counts": dict(counts), "deficits": deficits, "interior_texture_count": inside,
            "interior_texture_fraction": inside / len(selected) if texture and selected else None,
            "gaps": dict(Counter(str(row["gap"]) for row in selected)),
            "directions": dict(Counter(row["direction"] for row in selected)),
            "random_replacements": _replacement_coverage(selected),
            **{arm: _arm_coverage(selected, arm) for arm in ("conflict", "random")}}
        if tolerance_by_gap is not None:
            cells[cell_key]["sampled_joint_matches"] = sum(map(len, image_rows.values()))
        records.extend(selected)
    used_images = {row["image_id"] for row in records}
    image_ids = [name for name in ids if name in used_images]
    plan = {"image_ids": image_ids, "fingerprints": {name: fingerprints[name] for name in image_ids},
            "label_shapes": {name: shapes[name] for name in image_ids}, "records": records}
    coverage = {"quota_complete": not any(any(cell["deficits"].values()) for cell in cells.values()),
                "images_scanned": len(ids), "independent_images": len(image_ids), "contrast_bins": bins,
                "candidate_pools": {task: dict(pools[task]) for task in TASKS}, "cells": cells,
                "random_replacements": _replacement_coverage(records)}
    if tolerance_by_gap is not None:
        coverage["tolerance_by_gap"] = tolerance_by_gap
    return plan, coverage
