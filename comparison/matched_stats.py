"""Summarize validated A/B/C full-library physical scores at matched R1 budgets."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import statistics


PHYSICAL_TARGETS = tuple(range(0, 61_440_001, 10_240_000))
TIME_TARGETS = tuple(range(1200, 7201, 1200))
METHODS = ("A", "B", "C")
S3_SEED_ZERO_RUNS = {"r1-s3-a-seed0": "A", "r1-s3-b-seed0": "B", "r1-s3-c-seed0": "C"}
AXIS_METHODS = {
    "physical": METHODS,
    "wall": METHODS,
    "imagined": ("B", "C"),
}
ACTUAL_COORDINATE = {
    "physical": "train_physical_steps",
    "wall": "training_wall_s",
    "imagined": "train_imagined_steps",
}
COORDINATE_FIELDS = {
    "train_physical_steps": int,
    "train_imagined_steps": int,
    "training_wall_s": float,
    "policy_learner_wall_s": float,
}
METRICS = ("normalized_return", "complete_clips", "eval_coverage")
OBSERVATION_FIELDS = (
    "axis", "target", "seed", "method", "status", "run", "checkpoint",
    *COORDINATE_FIELDS, "normalized_return", "complete_clips", "failed_clips",
    "actual_eval_steps", "reference_eval_steps", "eval_coverage",
)
STOP_TRIGGERS = {"wall_limit", "iteration_limit"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def index_rows(rows):
    indexed = {}
    for row in rows:
        key = row["run"], row["checkpoint"]
        if key in indexed:
            raise ValueError(f"Duplicate checkpoint: {key[0]}/{key[1]}")
        indexed[key] = row
    return indexed


def grid_seed(row):
    seed = row.get("train_seed")
    pinned_method = S3_SEED_ZERO_RUNS.get(row["run"])
    if pinned_method is not None:
        if row["method"] != pinned_method or seed not in (None, "", "0"):
            raise ValueError(f"Invalid identity of pinned S3 seed-zero run: {row['run']}")
        return 0
    if seed in (None, ""):
        raise ValueError(f"Missing explicit train_seed for non-S3 run: {row['run']}")
    return int(seed)


def match_score(point, raw, seed):
    if point["score_validated"].lower() not in {"true", "false"}:
        raise ValueError(f"Unexpected validation token at {point['run']}/{point['checkpoint']}")
    validated = point["score_validated"].lower() == "true"
    if not validated:
        return {}
    if raw is None or raw["status"] != "PASS":
        raise ValueError(f"Validated score row missing: {point['run']}/{point['checkpoint']}")
    if raw.get("train_seed") != str(seed):
        raise ValueError(f"Score seed and grid disagree at {point['run']}/{point['checkpoint']}")
    fields = {"method": str, **COORDINATE_FIELDS}
    for field, cast in fields.items():
        if cast(raw[field]) != cast(point[field]):
            raise ValueError(f"Score and grid disagree at {point['run']}/{point['checkpoint']}: {field}")
    for field in ("actor_sha256", "runner_config_sha256"):
        if point.get(field) and point[field] != raw[field]:
            raise ValueError(f"Score and grid disagree at {point['run']}/{point['checkpoint']}: {field}")

    clips, finished, failed, actual, reference = (int(raw[key]) for key in (
        "eval_clips", "complete", "failed", "actual_control_steps", "reference_control_steps",
    ))
    score = float(raw["normalized_return"])
    if (
        clips != 40 or reference != 441_140 or min(finished, failed) < 0 or finished + failed != clips
        or not 0 < actual <= reference or not math.isfinite(score) or score > 1 + 1e-6
    ):
        raise ValueError(f"Invalid full-library score: {point['run']}/{point['checkpoint']}")
    return {
        "normalized_return": score,
        "complete_clips": finished,
        "failed_clips": failed,
        "actual_eval_steps": actual,
        "reference_eval_steps": reference,
        "eval_coverage": actual / reference,
    }


def load_grids(paths, scores, expected_seeds):
    raw_scores = index_rows(row for path in scores for row in read_csv(path))
    checkpoints = index_rows(row for path in paths for row in read_csv(path / "all-checkpoints.csv"))
    unexpected_scores = set(raw_scores) - checkpoints.keys()
    if unexpected_scores:
        raise ValueError(f"Score source has checkpoints absent from training grid: {sorted(unexpected_scores)}")
    by_run = defaultdict(list)
    for key, row in checkpoints.items():
        method, seed = row["method"], grid_seed(row)
        if method not in METHODS or seed not in expected_seeds or row["clock"] != "python_entry":
            raise ValueError(f"Unexpected method, seed, or time origin: {key}")
        actual = {name: cast(row[name]) for name, cast in COORDINATE_FIELDS.items()}
        if any(not math.isfinite(value) or value < 0 for value in actual.values()):
            raise ValueError(f"Invalid observed training coordinate: {key}")
        saved = {
            "physical": (int(row["step_target_physical_steps"]),) if row["step_target_physical_steps"] else (),
            "wall": tuple(float(value) for value in row["wall_targets_s"].split("|") if value),
            "imagined": (actual["train_imagined_steps"],) if method != "A" and actual["train_imagined_steps"] else (),
        }
        by_run[seed, method].append({
            "run": key[0], "checkpoint": key[1], **actual, "targets": saved,
            "finished": bool(set(row["save_triggers"].split("|")) & STOP_TRIGGERS),
            "score": match_score(row, raw_scores.get(key), seed),
        })
    for identity, points in by_run.items():
        if len({point["run"] for point in points}) != 1:
            raise ValueError(f"Select one predeclared attempt per seed and method: {identity}")
        points.sort(key=lambda point: (point["training_wall_s"], point["train_physical_steps"], point["checkpoint"]))
        if any(point["finished"] for point in points[:-1]):
            raise ValueError(f"Checkpoint recorded after legal endpoint: {identity}")
    return by_run


def imagined_targets(runs, seeds):
    """Include only exact positive imagined coordinates saved by B and C in at least one seed."""
    common = set()
    for seed in seeds:
        b, c = (
            {target for row in runs.get((seed, method), ()) for target in row["targets"]["imagined"]}
            for method in AXIS_METHODS["imagined"]
        )
        common.update(b & c)
    return sorted(common)


def observation(runs, axis, target, seed, method):
    rows = runs.get((seed, method), ())
    identity = {"axis": axis, "target": target, "seed": seed, "method": method}
    if not rows:
        return {**identity, "status": "NO_RUN_IN_INPUT"}
    candidates = [point for point in rows if target in point["targets"][axis]]
    if not candidates:
        endpoint = rows[-1]
        if not endpoint["finished"]:
            status = "NO_MATCHING_CHECKPOINT_IN_PREFIX"
        elif endpoint[ACTUAL_COORDINATE[axis]] < target:
            status = "RIGHT_CENSORED_BY_TRAINING_STOP"
        else:
            status = "NO_MATCHING_SAVED_CHECKPOINT"
        return {**identity, "status": status, "run": endpoint["run"]}
    if len(candidates) > 1 and axis != "imagined":
        raise ValueError(f"Multiple checkpoints for a registered target: {identity}")
    # In case of tied imagined steps, use the earliest boundary regardless of scoring status.
    point = candidates[0]
    coordinates = {key: point[key] for key in ("run", "checkpoint", *COORDINATE_FIELDS)}
    status = "OBSERVED" if point["score"] else "SAVED_BUT_UNSCORED"
    return {**identity, **coordinates, "status": status, **point["score"]}


def stats(values):
    return {
        "mean": statistics.mean(values) if values else None,
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
    }


def collect_summary(runs, seeds):
    observations, method_stats, paired, paired_stats = [], [], [], []
    targets = {"physical": PHYSICAL_TARGETS, "wall": TIME_TARGETS, "imagined": imagined_targets(runs, seeds)}
    for axis, coordinates in targets.items():
        methods = AXIS_METHODS[axis]
        for target in coordinates:
            group = {"axis": axis, "target": target}
            cells = {(seed, method): observation(runs, axis, target, seed, method)
                     for seed in seeds for method in methods}
            observations.extend(cells.values())
            full_seeds = [seed for seed in seeds if all(cells[seed, m]["status"] == "OBSERVED" for m in methods)]
            for method in methods:
                available = [seed for seed in seeds if cells[seed, method]["status"] == "OBSERVED"]
                for cohort, matched in (("all_methods_observed_on_grid", full_seeds), ("method_observed", available)):
                    for metric in METRICS:
                        method_stats.append({
                            **group, "method": method, "cohort": cohort, "metric": metric,
                            "n": len(matched), "seeds": "|".join(map(str, matched)),
                            **stats([cells[seed, method][metric] for seed in matched]),
                        })

            for left, right in combinations(methods, 2):
                available = [seed for seed in seeds if all(cells[seed, m]["status"] == "OBSERVED" for m in (left, right))]
                pair = {**group, "method_reference": left, "method_minus": right}
                for seed in available:
                    paired.append({
                        **pair, "seed": seed, "in_all_methods_cohort": seed in full_seeds,
                        "reference_checkpoint": cells[seed, left]["checkpoint"],
                        "minus_checkpoint": cells[seed, right]["checkpoint"],
                        **{f"delta_{metric}": cells[seed, right][metric] - cells[seed, left][metric] for metric in METRICS},
                    })
                for cohort, matched in (("all_methods_observed_on_grid", full_seeds), ("pair_observed", available)):
                    for metric in METRICS:
                        paired_stats.append({
                            **pair, "cohort": cohort, "metric": metric, "n": len(matched),
                            "seeds": "|".join(map(str, matched)),
                            **stats([cells[seed, right][metric] - cells[seed, left][metric] for seed in matched]),
                        })
    return observations, method_stats, paired, paired_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", nargs="+", type=Path, required=True, help="Directories with validated all-checkpoints.csv")
    parser.add_argument("--scores", nargs="+", type=Path, required=True, help="Matching validated physical score files")
    parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument("--out-dir", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Expected seed list has duplicates")
    seeds = sorted(args.seeds)
    runs = load_grids(args.grid, args.scores, seeds)
    observed, methods, paired, pairs = collect_summary(runs, seeds)
    args.out_dir.mkdir()
    write_csv(args.out_dir / "matched-grid-observations.csv", observed, OBSERVATION_FIELDS)
    group = ("axis", "target")
    summary = ("cohort", "metric", "n", "seeds", "mean", "sample_sd")
    pair = (*group, "method_reference", "method_minus")
    write_csv(args.out_dir / "matched-method-summary.csv", methods, (*group, "method", *summary))
    write_csv(args.out_dir / "within-seed-differences.csv", paired, (
        *pair, "seed", "in_all_methods_cohort", "reference_checkpoint", "minus_checkpoint",
        *(f"delta_{metric}" for metric in METRICS),
    ))
    write_csv(args.out_dir / "matched-paired-summary.csv", pairs, (*pair, *summary))
    with (args.out_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump({
            "expected_seeds": seeds,
            "training_seed_identity": "explicit grid seed, or pinned exact S3 run and matching seed-zero score",
            "observed_run_seeds_per_method": {
                method: [seed for seed in seeds if (seed, method) in runs] for method in METHODS
            },
            "physical_matching": "registered interaction target; actual steps on each legal saved boundary",
            "wall_matching": "registered seconds since Python entry; actual saved boundary time retained",
            "online_imagined_matching": "exact positive B/C imagined step count; earliest saved boundary on ties",
            "primary_cohort": "all required methods scored at the target for the same seed",
            "descriptive_cohorts": "observed method alone or observed pair in the same seed",
            "paired_difference_direction": "metric(method_minus) - metric(method_reference)",
            "unmatched_endpoints": "excluded unless marked as a registered physical, wall, or matched B/C imagined target",
            "sample_sd_requires_n": 2,
            "interpolated_points": 0,
            "missing_score_values_imputed": 0,
        }, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
