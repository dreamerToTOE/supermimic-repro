"""Accession S4 CPU proofs by exact seed/run/checkpoint without launching any jobs."""

import argparse
from functools import partial
import math
from pathlib import Path
import re
import sys
import tempfile

import validate_s4_seed as validator
import score_saved as score


def build_score(path, run, point, snapshot, assets, runtime, check_proof):
    hashes = run["sha256"][point]
    identity = {"actor_sha256": hashes["actor.pt"], "config_sha256": hashes["effective-config.json"]}
    proof = validator.read_json(path / "evaluation-run.json")
    summary, raw = score.validate_score(path, identity, assets)
    key = {"run": run["name"], "checkpoint": point, **snapshot, "train_seed": run["train_seed"]}
    log = (path / "eval.log").read_text(errors="replace").lower().splitlines()
    warnings = {name: sum(any(word in line for word in terms) for line in log)
                for name, terms in score.WARNING_TEXT.items()}
    payloads = len(hashes)
    checkpoint = {
        **key, "status": "PASS", "actor_sha256": identity["actor_sha256"],
        "runner_config_sha256": identity["config_sha256"], "checkpoint_payloads_rehashed": payloads,
        "manifest_only_payloads": len(hashes)-payloads,
        "eval_clips": summary["clips_evaluated"], "complete": summary["completed"], "failed": summary["failed"],
        "normalized_return": summary["mean_clip_normalized_return"],
        "actual_control_steps": summary["total_control_steps"], "reference_control_steps": summary["reference_control_steps"],
        "rollout_seconds": summary["rollout_seconds"], "eval_wall_s": summary["wall_seconds"],
        "eval_process_wall_s": proof["external_wall_s"], **warnings,
    }
    clips = [
        {**row, **key, "coverage": int(row["actual_control_steps"]) / int(row["expected_control_steps"]),
         "executed_interval_normalized_reward": float(row["cumulative_reward"]) / (0.1 * int(row["actual_control_steps"]))}
        for row in raw
    ]
    check_proof(path, stringify(checkpoint), [stringify(row) for row in clips],
                hashes, snapshot, runtime, assets)
    checkpoint.update(
        score_attempt_utc=proof["attempt_utc"],
        completion_rate=summary["completed"]/len(clips),
        mean_clip_coverage=math.fsum(row["coverage"] for row in clips)/len(clips),
        aggregate_control_step_coverage=summary["total_control_steps"]/summary["reference_control_steps"],
        mean_clip_executed_interval_reward=math.fsum(row["executed_interval_normalized_reward"] for row in clips)/len(clips),
    )
    return checkpoint, clips


def stringify(row):
    return {key: str(value) if value is not None else "" for key, value in row.items()}


def key_rows(path):
    fields = ("clip", "actor_sha256", "motion_sha256", "seed", "expected_control_steps",
              "actual_control_steps", "last_scored_reference_frame", "outcome", "failure_step",
              "failure_reason", "cumulative_reward", "max_cumulative_reward", "normalized_return")
    return [tuple(row[field] for field in fields) for row in score.read_csv(path / "eval.csv")]


def aggregate(base, seed, root):
    native_root = base / "remote-runs"
    default_roots = tuple(base / "cpu-scores" / key for key in ("local-primary", "local-overlap"))
    with tempfile.TemporaryDirectory(prefix="s4-aggregate-assets-") as temporary:
        assets = score.motions("all", Path(temporary))
    _, _, runtime = score.environment()
    proof = partial(validator.check_score_proof, seed=seed)
    points, clips, duplicates = [], [], []
    root.mkdir()
    for method in "abc":
        run_name = f"r1-s4-{method}-seed{seed}"
        run = native_root / run_name
        receipt = validator.read_json(run / "mirror-verified.json")
        hashes = score.checkpoint_entries(run)
        snapshots = score.checkpoint_events(run)
        score.require(
            receipt["status"] == "PASS" and receipt["seed"] == seed and receipt["run"] == run_name
            and validator.sha256(run / "checkpoint-sha256.txt") == receipt["checkpoint_manifest_sha256"]
            and hashes.keys() == snapshots.keys(), f"Unverified or wrong original for {run_name}")
        sources = {}
        for score_root in default_roots:
            for path in (score_root / run_name).glob("step-*"):
                if not (path / "evaluation-run.json").is_file() or not re.fullmatch(r"step-\d{6,}", path.name):
                    continue
                step = path.name
                score.require(step in hashes, f"Unexpected score key {run_name}/{step} in {score_root}")
                metadata = {"name": run_name, "sha256": hashes, "train_seed": seed}
                main_score, detailed = build_score(path, metadata, step, snapshots[step], assets, runtime, proof)
                if step in sources:
                    previous = sources[step][0]
                    score.require(key_rows(previous) == key_rows(path), f"Different duplicate science for {run_name}/{step}")
                    duplicates.append({"run": run_name, "checkpoint": step, "primary": str(previous), "duplicate": str(path)})
                    continue
                sources[step] = path, main_score, detailed
        (root / run_name).mkdir()
        for step, (path, point, detailed) in sorted(sources.items()):
            (root / run_name / step).symlink_to(path.resolve(strict=True))
            points.append(point)
            clips.extend(detailed)
    score.publish_csv(root, "eval-checkpoints.csv", points)
    score.publish_csv(root, "eval-per-clip.csv", clips)
    score.write_json(root / "aggregation.json", {
        "train_seed": seed, "scorer_runtime": runtime, "unique_checkpoint_scores": len(points),
        "unique_per_clip_rows": len(clips), "identical_duplicate_proofs": duplicates, "aggregate_only": True,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, choices=(1, 2), type=int)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    base = validator.REPO / f"evidence/r1-s4/seed{args.seed}"
    try:
        aggregate(base, args.seed, args.out_dir)
    except (KeyError, OSError, TypeError, ValueError) as error:
        sys.exit(f"S4 seed{args.seed} read-only aggregate: {error}")


if __name__ == "__main__":
    main()
