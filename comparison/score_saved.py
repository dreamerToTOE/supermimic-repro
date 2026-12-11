"""Score saved R1 policies in independent processes using the frozen CPU evaluator."""

import argparse
import csv
import fcntl
import json
import math
import os
import platform
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from validate_s1 import records, require, sha256, single


ROOT = Path(__file__).resolve().parents[1]
R0_EVALUATOR_SHA256 = "2832cae79ca01e08c0e3508875f3b23601f07a2115a38829a5dd66548f5c20ad"
UPSTREAM = {
    "supermimic": (
        "5fb92297ab4fe3d86629d9f0c635334791bb0d5f",
        "3621f95eedb4328adbe1a2481e0cd5ef2e744bca61d31f6d285aa5e0e28de2f2",
    ),
    "mjlab_research": (
        "379c55e88b1dec73f93943e524a879b2ebbf45c5",
        "d8e5209f9218ea13e04f6b471cc28de055f86cd0e728b33f8c1afb963285e015",
    ),
}
S2 = {"walk1_subject1", "run1_subject5", "sprint1_subject2"}
CHECKPOINT_LINE = re.compile(r"([0-9a-f]{64}) [ *](?:\./)?checkpoints/(step-\d{6,})/([^/]+)")
WARNING_TEXT = {
    "broadphase_overflow": ("broadphase overflow",),
    "narrowphase_overflow": ("narrowphase overflow", "contact overflow"),
    "ccd_overflow": ("ccd overflow",),
    "constraint_overflow": ("constraint overflow", "nefc overflow", "njmax_nnz overflow"),
    "linesearch_limit": ("linesearch iterations limit reached",),
    "solver_limit": ("solver iterations limit reached",),
}
SCORE_FILES = ("eval.csv", "eval-summary.json", "eval.log")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def environment():
    evaluator = ROOT / "scripts/evaluate.py"
    require(sha256(evaluator) == R0_EVALUATOR_SHA256, "Frozen physical evaluator differs from R0")
    for name, (commit, lock) in UPSTREAM.items():
        checkout = ROOT / "upstream" / name
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
        require(head == commit and sha256(checkout / "uv.lock") == lock, f"Wrong {name} commit or lock")
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=checkout, check=True)

    python = ROOT / "upstream/supermimic/.venv/bin/python"
    packages = {"mjlab": "1.6.0", "mujoco-core": "4.0.1", "mujoco-warp": "4.0.1",
                "supermimic": "0.1.0", "torch": "2.15.0", "warp-lang": "1.19.0"}
    version_code = (
        "import importlib.metadata as m, json, platform; "
        f"print(json.dumps([platform.python_version(), {{name: m.version(name) for name in {tuple(packages)!r}}}]))"
    )
    found = json.loads(subprocess.check_output([python, "-I", "-c", version_code], text=True))
    require(found == ["3.13.15", packages], f"Unexpected evaluation runtime {found}")
    runtime = {"python": found[0], "packages": found[1], "kernel": platform.release(),
               "machine": platform.machine(), "upstream": {name: info[0] for name, info in UPSTREAM.items()},
               "evaluator_sha256": sha256(evaluator), "eval_seed": 0, "eval_device": "cpu",
               "native_candidate_capacity": 35, "omp_threads": 1}
    cpu_info = Path("/proc/cpuinfo").read_text()
    cpu_model = re.search(r"^model name\s*:\s*(.+)$", cpu_info, re.M)
    if cpu_model:
        runtime["cpu_model"] = cpu_model.group(1)
    return python, evaluator, runtime


def motions(clip_selection, staging):
    rows = read_csv(ROOT / "data-manifest.csv")
    manifest = {row["clip"]: row for row in rows}
    require(len(rows) == len(manifest) == 40, "Expected 40 distinct entries in the locked manifest")
    clips = {
        "all": set(manifest),
        "s2": S2,
    }.get(clip_selection, set(clip_selection.split(",")))
    require(clips <= manifest.keys(), f"Unknown clips: {sorted(clips - manifest.keys())}")
    selected = {}
    for clip in sorted(clips):
        row = manifest[clip]
        path = (ROOT / row["npz_path"]).resolve(strict=True)
        require(path.name == f"{clip}.npz" and sha256(path) == row["npz_sha256"],
                f"Unexpected NPZ asset for {clip}")
        (staging / path.name).symlink_to(path)
        selected[clip] = {"sha256": row["npz_sha256"], "frames": int(row["output_frames"])}
    return selected


def checkpoint_entries(run):
    entries = {}
    for line in (run / "checkpoint-sha256.txt").read_text().splitlines():
        match = CHECKPOINT_LINE.fullmatch(line)
        require(match is not None, f"Invalid checkpoint manifest line in {run.name}")
        digest, step, name = match.groups()
        expected = entries.setdefault(step, {})
        require(name not in expected, f"Duplicate manifest entry for {step}/{name}")
        expected[name] = digest
    return entries


def checkpoint_events(run):
    events = records(run / "phases.jsonl")
    method = single(events, "comparison_method")["method"]
    snapshots = {}
    if method in {"D-PPO", "D-BPTT"}:
        learner_seconds = 0.0
        frozen = records(run / "frozen-wm.jsonl")
        for event in frozen:
            if event["event"] == "policy_update":
                learner_seconds += event["learner_seconds"]
            if event["event"] == "checkpoint":
                step = f"step-{event['policy_updates']:06d}"
                snapshots[step] = {
                    "method": method, "policy_updates": event["policy_updates"],
                    "train_physical_steps": 0, "train_imagined_steps": event["imagined_control_steps"],
                    "training_wall_s": event["wall_seconds"], "policy_learner_wall_s": learner_seconds,
                    "wm_eval_reward": event["wm_eval_reward"],
                    "wm_eval_objective": event["wm_eval_objective"],
                    "clock": "frozen_policy_entry",
                }
        return snapshots

    config = single(events, "run_config")
    require(method in {"A", "B", "C"}, f"Unknown R1 method {method!r}")
    policy = json.loads((run / "effective-config.json").read_text())["runner_cfg"]["policy"]
    imagined_per_update = 0 if method == "A" else policy["batch_size"] * policy["horizon"] * policy["num_batches"]
    checkpoint_event = (
        "checkpoint_boundary" if any(row["event"] == "checkpoint_boundary" for row in events)
        else "checkpoint_archived"
    )
    policy_events = {"A": "ppo_update_end", "B": "ppo_wm_end", "C": "actor_bptt_end"}
    updates = 0
    learner_seconds = 0.0
    for event in events:
        if event["event"] == policy_events[method]:
            updates += 1
            learner_seconds += event["update_wall_s"] if method == "A" else event["wall_s"]
        if event["event"] != checkpoint_event:
            continue
        label = Path(event["path"]).name
        physical_steps = event.get("physical_steps")
        if physical_steps is None:
            require(method in {"B", "C"}, f"Missing measured steps for {label}")
            physical_steps = (event["iteration"] + 1) * config["envs"]
        require(label not in snapshots, f"Duplicate checkpoint event for {label}")
        snapshots[label] = {
            "method": method, "policy_updates": event.get("policy_updates", updates),
            "train_physical_steps": physical_steps,
            "train_imagined_steps": event.get("imagined_steps", updates * imagined_per_update),
            "training_wall_s": event.get("boundary_elapsed_s", event["elapsed_s"]),
            "policy_learner_wall_s": learner_seconds,
            "clock": "python_entry",
            "save_triggers": "|".join(event.get("triggers", [event["reason"]] if "reason" in event else [])),
            "step_target_physical_steps": event.get("step_target_physical_steps"),
            "wall_targets_s": "|".join(map(str, event.get("wall_targets_s", []))),
        }
    return snapshots


def jobs_for(source, selection):
    run = source
    requested = selection
    if source.parent.name == "checkpoints":
        require(selection == "all", "Do not mix an explicit checkpoint path with --steps")
        run, requested = source.parent.parent, source.name.removeprefix("step-")
    entries = checkpoint_entries(run)
    events = checkpoint_events(run)
    ready = sorted(
        (step for step, files in entries.items() if {"actor.pt", "effective-config.json"} <= files.keys()),
        key=lambda step: int(step.removeprefix("step-")),
    )
    require(ready, f"No saved Actor/config pairs in {run.name}")
    if requested == "all":
        steps = ready
    elif requested == "final":
        steps = ready[-1:]
    else:
        steps = [f"step-{int(step):06d}" for step in requested.split(",")]
        require(set(steps) <= set(ready), f"Requested checkpoints missing from {run.name}")
    for step in steps:
        require(step in events, f"No measured checkpoint event for {run.name}/{step}")
        yield run, step, entries[step], events[step]


def validate_score(output, identity, assets):
    summary = json.loads((output / "eval-summary.json").read_text())
    rows = read_csv(output / "eval.csv")
    require([row["clip"] for row in rows] == list(assets), "Unexpected CSV clip order or coverage")
    require(
        summary["actor_sha256"] == identity["actor_sha256"]
        and summary["runner_config_sha256"] == identity["config_sha256"]
        and summary["task"] == "SuperMimic-GenCoord-G1" and summary["device"] == "cpu"
        and summary["seed"] == 0 and summary["clips_evaluated"] == summary["clips_expected"] == len(assets)
        and math.isclose(summary["physics_dt"], 0.005) and math.isclose(summary["control_dt"], 0.02)
        and summary["foot_tangential_friction"] == 1.0 and math.isclose(summary["max_step_reward"], 0.1),
        "Score summary does not match the frozen physical protocol or checkpoint",
    )
    actual_steps = reference_steps = completed = 0
    returns = []
    for row in rows:
        asset = assets[row["clip"]]
        expected = int(row["expected_control_steps"])
        actual = int(row["actual_control_steps"])
        maximum = float(row["max_cumulative_reward"])
        cumulative = float(row["cumulative_reward"])
        score = float(row["normalized_return"])
        rollout = float(row["rollout_seconds"])
        require(
            row["actor_sha256"] == identity["actor_sha256"] and row["motion_sha256"] == asset["sha256"]
            and row["seed"] == "0" and expected == asset["frames"] and 0 < actual <= expected
            and int(row["last_scored_reference_frame"]) == actual - 1
            and math.isclose(maximum, 0.1 * expected) and math.isfinite(cumulative)
            and math.isclose(score, cumulative / maximum, abs_tol=1e-10) and score <= 1 + 1e-6
            and math.isfinite(rollout) and rollout > 0,
            f"Invalid score record for {row['clip']}",
        )
        if row["outcome"] == "complete":
            require(actual == expected and not row["failure_step"] and not row["failure_reason"],
                    f"Bad completion record for {row['clip']}")
            completed += 1
        else:
            require(row["outcome"] == "failed" and int(row["failure_step"]) == actual
                    and bool(row["failure_reason"]), f"Bad termination record for {row['clip']}")
        actual_steps += actual
        reference_steps += expected
        returns.append(score)
    require(
        summary["completed"] == completed and summary["failed"] == len(rows) - completed
        and summary["total_control_steps"] == actual_steps and summary["reference_control_steps"] == reference_steps
        and math.isclose(summary["mean_clip_normalized_return"], math.fsum(returns) / len(rows), abs_tol=1e-10)
        and math.isfinite(summary["wall_seconds"]) and summary["wall_seconds"] > 0,
        "Invalid aggregate in physical score",
    )
    return summary, rows


def evaluate(job, output_root, python, evaluator, runtime, assets, staged_motions):
    run, step, checksums, measured = job
    output = output_root / run.name / step
    identity = {
        "runtime": runtime, "motion_assets": assets,
        "actor_sha256": checksums["actor.pt"], "config_sha256": checksums["effective-config.json"],
    }
    prefix = {"run": run.name, "checkpoint": step, **measured}
    try:
        artifact = run / "checkpoints" / step
        actor = artifact / "actor.pt"
        config = artifact / "effective-config.json"
        require(actor.is_file() and config.is_file(), "Missing original Actor or config payload")
        verified_files = [name for name in checksums if (artifact / name).is_file()]
        for name in verified_files:
            require(sha256(artifact / name) == checksums[name], f"Saved {name} hash differs from the manifest")
        prefix["train_seed"] = json.loads(config.read_text())["env_cfg"]["seed"]
        try:
            proof = json.loads((output / "evaluation-run.json").read_text())
            require(proof["identity"] == identity, "Existing evaluation has different inputs")
            require(all(sha256(output / name) == proof["score_sha256"][name] for name in SCORE_FILES),
                    "Existing score output hash mismatch")
            require(math.isfinite(proof["external_wall_s"])
                    and proof["external_wall_s"] > 0, "Missing process evidence for existing evaluation")
            summary, rows = validate_score(output, identity, assets)
        except (OSError, TypeError, ValueError, KeyError):
            output.parent.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            pending = output.with_name(f"{step}.pending-{stamp}")
            pending.mkdir()
            command = [
                str(python), "-I", str(evaluator), "--device", "cpu", "--seed", "0",
                "--motion-file", str(staged_motions / "*.npz"), "--expected-clips", str(len(assets)),
                "--checkpoint", str(actor), "--runner-config", str(config), "--out-dir", str(pending),
            ]
            original = (ROOT / "upstream/supermimic").resolve().parents[1]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "WARP_CACHE_PATH": str(original / ".cache/warp")}
            started = time.monotonic()
            try:
                with (pending / "eval.log").open("x") as log:
                    process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                wall = time.monotonic() - started
                require(process.returncode == 0, f"Evaluator exited {process.returncode}")
                summary, rows = validate_score(pending, identity, assets)
                proof = {
                    "identity": identity, "external_wall_s": wall, "command": command, "attempt_utc": stamp,
                    "score_sha256": {name: sha256(pending / name) for name in SCORE_FILES},
                }
                write_json(pending / "evaluation-run.json", proof)
            except (OSError, TypeError, ValueError, KeyError) as error:
                failed = output.with_name(f"{step}.failed-{stamp}")
                pending.rename(failed)
                raise ValueError(f"{error}. See {failed.relative_to(output_root)}/eval.log") from error
            if output.exists():
                output.rename(output.with_name(f"{step}.prior-{stamp}"))
            pending.rename(output)
        log = (output / "eval.log").read_text(errors="replace").lower().splitlines()
        warnings = {
            name: sum(any(phrase in line for phrase in phrases) for line in log)
            for name, phrases in WARNING_TEXT.items()
        }
        metrics = {
            **prefix, "status": "PASS", "actor_sha256": identity["actor_sha256"],
            "runner_config_sha256": identity["config_sha256"],
            "checkpoint_payloads_rehashed": len(verified_files),
            "manifest_only_payloads": len(checksums) - len(verified_files),
            "eval_clips": summary["clips_evaluated"], "complete": summary["completed"], "failed": summary["failed"],
            "normalized_return": summary["mean_clip_normalized_return"],
            "actual_control_steps": summary["total_control_steps"],
            "reference_control_steps": summary["reference_control_steps"],
            "rollout_seconds": summary["rollout_seconds"], "eval_wall_s": summary["wall_seconds"],
            "eval_process_wall_s": proof["external_wall_s"], **warnings,
        }
        clips = [
            {**row, **prefix, "coverage": int(row["actual_control_steps"]) / int(row["expected_control_steps"])}
            for row in rows
        ]
        return metrics, clips
    except (OSError, TypeError, ValueError, KeyError) as error:
        return {**prefix, "status": "BLOCKED", "error": str(error)}, []


def publish_csv(output, name, rows):
    columns = dict.fromkeys(key for row in rows for key in row)
    temporary = output / f".{name}.pending"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        if rows:
            writer = csv.DictWriter(stream, columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints_or_runs", type=Path, nargs="+", metavar="RUN_OR_CHECKPOINT")
    parser.add_argument("--clips", required=True, help="s2, all, or comma-separated manifest clip names")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", default="all", help="all, final, or comma-separated step labels as integers")
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=3,
                        help="Independent single-threaded CPU scoring processes (default: 3)")
    args = parser.parse_args()
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="r1-score-motions-") as temporary, (output / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = Path(temporary)
        assets = motions(args.clips, stage)
        python, evaluator, runtime = environment()
        jobs = [job for source in args.checkpoints_or_runs for job in jobs_for(source.resolve(), args.steps)]
        labels = {(job[0].name, job[1]) for job in jobs}
        require(len(labels) == len(jobs), "Checkpoint selection contains duplicate output destinations")
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            outcomes = list(pool.map(lambda job: evaluate(job, output, python, evaluator, runtime, assets, stage), jobs))
        metrics = [row for row, _ in outcomes]
        publish_csv(output, "eval-checkpoints.csv", metrics)
        publish_csv(output, "eval-per-clip.csv", [row for _, clips in outcomes for row in clips])
        failed = [row for row in metrics if row["status"] != "PASS"]
        aggregate = {"status": "PARTIAL" if failed else "PASS", "checkpoints": len(metrics),
                     "passed": len(metrics) - len(failed), "clips_per_checkpoint": len(assets),
                     "batch_wall_s": time.monotonic() - started, "failed": failed, "runtime": runtime}
        with tempfile.TemporaryDirectory(dir=output, prefix=".score-summary-") as name:
            pending = Path(name) / "score-summary.json"
            write_json(pending, aggregate)
            pending.replace(output / pending.name)
        print(json.dumps(aggregate, indent=2, allow_nan=False), flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
