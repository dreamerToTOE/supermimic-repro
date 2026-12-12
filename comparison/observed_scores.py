"""Report measured R1 S3/S4 CPU score triplets and threshold brackets."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re

METHODS = ("A", "B", "C")
THRESHOLDS = ((0.75, "local"), (0.78, "local"), (0.80, "local"), (0.82, "paper_reference"))


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_rows(path, rows, empty_fields=()):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or empty_fields
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def index_rows(rows):
    indexed = {}
    for row in rows:
        key = row["run"], row["checkpoint"]
        if key in indexed:
            raise ValueError(f"Duplicate row for {key[0]}/{key[1]}")
        indexed[key] = row
    return indexed


def seed_for(grid):
    if grid.get("train_seed") not in (None, ""):
        return int(grid["train_seed"])
    match = re.search(r"(?:^|[-_])seed(\d+)(?:[-_]|$)", grid["run"])
    if match is None:
        raise ValueError(f"No seed label available for {grid['run']}")
    return int(match.group(1))


def point_from(grid, score):
    method = grid["method"]
    if method not in METHODS:
        raise ValueError(f"Expected A/B/C training grid, found {method}")
    point = {
        "run": grid["run"], "checkpoint": grid["checkpoint"], "method": method, "seed": seed_for(grid),
        "train_physical_steps": int(grid["train_physical_steps"]), "training_wall_s": float(grid["training_wall_s"]),
    }
    if score is None or score["status"] != "PASS" or grid.get("score_validated", "True").lower() != "true":
        return {**point, "score": None}
    if (int(score["train_seed"]), score["method"], int(score["train_physical_steps"]), float(score["training_wall_s"])) != (
        point["seed"], method, point["train_physical_steps"], point["training_wall_s"]
    ):
        raise ValueError(f"Score coordinates differ from validated grid at {point['run']}/{point['checkpoint']}")
    return {**point, "score": score}


def threshold_value(point):
    return float(point["score"]["normalized_return"])


def location(point, prefix):
    fields = ("checkpoint", "train_physical_steps", "training_wall_s", "normalized_return")
    if point is None:
        return {f"{prefix}_{field}": None for field in fields}
    return {
        **{f"{prefix}_{field}": point[field] for field in fields[:-1]},
        f"{prefix}_normalized_return": threshold_value(point),
    }


def threshold_rows(groups):
    for run in groups.values():
        checkpoints = sorted(run, key=lambda row: row["train_physical_steps"])
        first = checkpoints[0]
        first_gap = next((i for i, point in enumerate(checkpoints) if point["score"] is None), len(checkpoints))
        prefix = checkpoints[:first_gap]
        for threshold, target_type in THRESHOLDS:
            hit_index = next((i for i, point in enumerate(prefix) if threshold_value(point) >= threshold), None)
            later_hit = None
            if hit_index is None:
                later_hit = next((point for point in checkpoints[first_gap:]
                                  if point["score"] is not None and threshold_value(point) >= threshold), None)
            below, above = None, None
            if hit_index is not None:
                above = prefix[hit_index]
                if hit_index:
                    below = prefix[hit_index - 1]
                    status = "observed_bracket"
                else:
                    status = "attained_at_first_checkpoint"
            elif later_hit is not None:
                status = "observed_hit_after_unscored_gap"
            elif prefix:
                status = "right_censored"
            else:
                status = "unobserved_at_initial_checkpoint"
            censored = prefix[-1] if status in {"right_censored", "observed_hit_after_unscored_gap"} and prefix else None
            yield {
                "seed": first["seed"], "method": first["method"], "run": first["run"],
                "target": threshold, "target_type": target_type, "status": status,
                **location(below, "bracket_below"), **location(above, "bracket_at_or_above"),
                **location(censored, "observed_below_through"), **location(later_hit, "observed_hit_after_gap"),
                "first_unscored_checkpoint": checkpoints[first_gap]["checkpoint"] if first_gap < len(checkpoints) else "",
                "contiguous_checkpoint_count": len(prefix),
                "observed_score_count": sum(point["score"] is not None for point in checkpoints),
            }


def shared_triplets(priority, points):
    triplets = defaultdict(dict)
    for key, row in priority.items():
        point = points[key]
        reasons = row["priority_reasons"].split("|")
        targets = []
        if "common_physical_target" in reasons:
            targets.append(("physical", float(row["nominal_step_target"])))
        if "common_wall_target" in reasons:
            targets.extend(("wall", float(target)) for target in row["nominal_wall_targets"].split("|") if target)
        for axis, nominal in targets:
            methods = triplets[point["seed"], axis, nominal]
            if point["method"] in methods:
                raise ValueError(f"Duplicate {point['method']} for seed {point['seed']} {axis} target {nominal}")
            methods[point["method"]] = point
    for (seed, axis, nominal), methods in sorted(triplets.items()):
        if set(methods) != set(METHODS):
            continue
        row = {"seed": seed, "axis": axis, "nominal_target": int(nominal) if axis == "physical" else nominal}
        missing = []
        for method in METHODS:
            point = methods[method]
            score = point["score"]
            for key in ("run", "checkpoint", "train_physical_steps", "training_wall_s"):
                row[f"{method}_{key}"] = point[key]
            for key in ("normalized_return", "complete", "failed", "eval_clips", "actual_control_steps", "reference_control_steps"):
                row[f"{method}_{key}"] = score[key] if score is not None else None
            if score is None:
                missing.append(method)
        yield row, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, nargs="+", required=True, help="Validator directories, one for each seed")
    parser.add_argument("--scores", type=Path, nargs="+", required=True, help="Unified eval-checkpoints.csv file(s)")
    parser.add_argument("--out-dir", type=Path, required=True, help="New report directory")
    args = parser.parse_args()

    grid = index_rows(row for root in args.grid for row in read_rows(root / "all-checkpoints.csv"))
    priority = index_rows(row for root in args.grid for row in read_rows(root / "priority-checkpoints.csv"))
    scores = index_rows(row for file in args.scores for row in read_rows(file))
    points = {key: point_from(row, scores.get(key)) for key, row in grid.items()}
    groups = defaultdict(list)
    for point in points.values():
        groups[(point["seed"], point["method"], point["run"])].append(point)
    observed, unscored = [], []
    for row, missing in shared_triplets(priority, points):
        if missing:
            unscored.append({**row, "missing_methods": "|".join(missing)})
        else:
            observed.append(row)
    workloads = []
    for (seed, method, run), rows in sorted(groups.items()):
        matched = [row["score"] for row in rows if row["score"] is not None]
        workloads.append({
            "seed": seed, "method": method, "run": run, "observed_checkpoints": len(matched),
            "evaluated_clip_count": sum(int(row["eval_clips"]) for row in matched),
            "actual_eval_control_steps": sum(int(row["actual_control_steps"]) for row in matched),
            "cpu_rollout_seconds_sum": math.fsum(float(row["rollout_seconds"]) for row in matched),
            "cpu_process_wall_seconds_sum": math.fsum(float(row["eval_process_wall_s"]) for row in matched),
        })
    args.out_dir.mkdir()
    empty_triplet_fields = ("seed", "axis", "nominal_target")
    write_rows(args.out_dir / "observed-common-triplets.csv", observed, empty_triplet_fields)
    write_rows(args.out_dir / "unscored-common-triplets.csv", unscored, (*empty_triplet_fields, "missing_methods"))
    write_rows(args.out_dir / "thresholds.csv", list(threshold_rows(groups)))
    write_rows(args.out_dir / "cpu-workload.csv", workloads)
    with (args.out_dir / "summary.json").open("x", encoding="utf-8") as file:
        json.dump({
            "observed_common_triplets": len(observed), "unscored_common_triplets": len(unscored),
            "observed_score_checkpoints": sum(row["observed_checkpoints"] for row in workloads),
            "interpolated_points": 0, "checkpoint_budget_differences_calculated": 0,
            "threshold_basis": "Contiguous scored prefix of all actual saved checkpoints, beginning at the first save",
            "cpu_duration_basis": "Sum of process/rollout durations, overlaps included; no batch wall inferred",
        }, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
