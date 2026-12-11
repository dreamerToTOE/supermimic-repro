"""Recompute the frozen CPU scores and capacity pairs from archived CSVs."""

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / "data-manifest.csv"
CAUSES = {"anchor_pos", "anchor_ori"}
TIMING = {"checkpoint", "rollout_seconds"}


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows and all(None not in row and None not in row.values() for row in rows), path
    return rows


def index(rows):
    rows = list(rows)
    result = {row["clip"]: row for row in rows}
    assert len(result) == len(rows), "duplicate clips"
    return result


def exact(a, b):
    return a.keys() == b.keys() and all(a[k] == b[k] for k in a if k not in TIMING)


def scored(path, expected, manifest):
    result = index(table(path))
    assert len(result) == expected, path
    for clip, row in result.items():
        ref = int(row["expected_control_steps"])
        actual = int(row["actual_control_steps"])
        assert ref == int(manifest[clip]["output_frames"])
        assert row["motion_sha256"] == manifest[clip]["npz_sha256"]
        assert row["seed"] == "0" and 1 <= actual <= ref
        assert int(row["last_scored_reference_frame"]) == actual - 1
        if row["outcome"] == "complete":
            assert actual == ref and not row["failure_step"] and not row["failure_reason"]
        else:
            assert row["outcome"] == "failed" and int(row["failure_step"]) == actual
            assert set(row["failure_reason"].split("|")) <= CAUSES
        denominator = float(row["max_cumulative_reward"])
        reward = float(row["cumulative_reward"])
        score = float(row["normalized_return"])
        assert math.isfinite(reward) and math.isfinite(score)
        assert denominator == ref * 0.1
        assert math.isclose(score, reward / denominator, abs_tol=1e-12)
        assert score <= actual / ref + 1e-6
    return result


def summarize(rows):
    assert rows
    values = list(rows.values())
    return (
        sum(row["outcome"] == "complete" for row in values),
        sum(int(row["actual_control_steps"]) for row in values),
        math.fsum(float(row["normalized_return"]) for row in values) / len(values),
    )


def verify_pairs(baseline, candidate, paired):
    assert baseline.keys() == candidate.keys() == paired.keys()
    for clip, a in baseline.items():
        b = candidate[clip]
        pair = paired[clip]
        assert a["actor_sha256"] == b["actor_sha256"]
        for key, row in (("official", a), ("candidate", b)):
            for field in ("actual_control_steps", "outcome", "failure_reason", "failure_step"):
                assert pair[f"{key}_{field}"] == row[field], (clip, key, field)
            for field in ("normalized_return", "cumulative_reward"):
                assert float(pair[f"{key}_{field}"]) == float(row[field]), (clip, key, field)
        steps = int(b["actual_control_steps"]) - int(a["actual_control_steps"])
        score = float(b["normalized_return"]) - float(a["normalized_return"])
        practical = (
            a["outcome"] != b["outcome"]
            or set(a["failure_reason"].split("|")) != set(b["failure_reason"].split("|"))
            or abs(steps) >= 50
            or abs(score) >= 0.01
        )
        assert int(pair["actual_control_steps_delta"]) == steps
        assert math.isclose(float(pair["normalized_return_delta"]), score, abs_tol=1e-12)
        assert (pair["any_practical_difference"] == "True") == practical


def main():
    manifest = index(table(REFERENCE))
    assert len(manifest) == 40 and sum(int(r["output_frames"]) for r in manifest.values()) == 441_140
    tiny = HERE / "data/a-8"
    native = scored(tiny / "step-040000.csv", 40, manifest)
    repeat = scored(tiny / "step-040000-repeat.csv", 40, manifest)
    assert all(exact(row, repeat[name]) for name, row in native.items())
    for prefix, count in (("a-8", 8), ("seed0-5", 5)):
        point_dir = HERE / "data" / prefix
        left = scored(point_dir / "isolated-35.csv", count, manifest)
        right_name = "candidate-502.csv" if prefix == "a-8" else "isolated-502.csv"
        right = scored(point_dir / right_name, count, manifest)
        verify_pairs(left, right, index(table(point_dir / "capacity-pairs.csv")))
        if prefix == "a-8":
            assert all(exact(row, native[name]) for name, row in left.items())
        print(prefix, summarize(left), "->", summarize(right))

    library = HERE / "data/library"
    paired = table(library / "paired-per-clip.csv")
    assert len(paired) == 120
    records = json.loads((library / "full-validation.json").read_text())["points"]
    summaries = {}
    for point, verified in records.items():
        left = scored(library / point / "native-35.csv", 40, manifest)
        right = scored(library / point / "candidate-502.csv", 40, manifest)
        selected = scored(library / point / "probe-35.csv", len(verified["probe_pairs"]), manifest)
        assert all(exact(row, left[name]) for name, row in selected.items())
        verify_pairs(left, right, index(row for row in paired if row["point"] == point))
        for name, rows in (("native_35", left), ("candidate_502", right)):
            complete, steps, score = summarize(rows)
            check = verified[name]
            assert (complete, steps, score) == (
                check["completed"], check["actual_control_steps"], check["macro_normalized_return"]
            )
            summaries[point, name] = complete, score
        with (library / point / "candidate-502-substeps.jsonl").open() as stream:
            peaks = index(json.loads(line) for line in stream)
        assert peaks.keys() == right.keys()
        for clip, peak in peaks.items():
            assert peak["physics_substeps"] == 4 * int(right[clip]["actual_control_steps"])
            for name, cap in (("candidate", 502), ("actual_contact", 35), ("constraint_rows", 250)):
                assert peak[f"{name}_max"] < cap
                assert peak[f"{name}_at_capacity"] == peak[f"{name}_over_capacity"] == 0
        print(point, summarize(left), "->", summarize(right))
    for row in table(library / "same-budget-cross-seed.csv"):
        name = {"35": "native_35", "502": "candidate_502"}[row["candidate_slots"]]
        left, right = (summaries[point, name] for point in ("seed0-40m", "seed1-40m"))
        assert right[0] - left[0] == int(row["seed1_minus_seed0_complete"])
        assert math.isclose(right[1] - left[1], float(row["seed1_minus_seed0_return"]), abs_tol=1e-12)


if __name__ == "__main__":
    main()
