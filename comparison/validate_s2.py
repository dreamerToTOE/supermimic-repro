"""Validate the seed-0 three-motion R1 stage and its independently scored checkpoints."""

import argparse
import csv
import json
import math
from pathlib import Path

from score_saved import checkpoint_entries, checkpoint_events
from validate_s1 import finite_metrics, gpu_evidence, records, require, sha256, single


def validate_run(run, method, scores, *, seed=0, source_endpoint_only=False):
    phases = records(run / "phases.jsonl")
    finite_metrics(phases)
    complete = single(phases, "complete")
    require(single(phases, "comparison_method")["method"] == method, "Wrong method")
    memory = gpu_evidence(run, single(phases, "python_entry")["pid"])
    entries = checkpoint_entries(run)
    snapshots = checkpoint_events(run)
    require(entries.keys() == snapshots.keys(), f"Checkpoint event/manifest mismatch: {run.name}")
    require(len(entries) >= 2 and "step-000000" in entries, f"No starting or final checkpoint: {run.name}")
    for step, hashes in entries.items():
        for name, digest in hashes.items():
            require(sha256(run / "checkpoints" / step / name) == digest, f"Corrupted {run.name}/{step}/{name}")
    relevant = [row for row in scores if row["run"] == run.name]
    run_scores = {row["checkpoint"]: row for row in relevant}
    endpoint = max(snapshots, key=lambda step: int(step[5:]))
    required = {endpoint} if method == "C" and source_endpoint_only else set(entries)
    if method.startswith("D-"):
        required = {step for step in entries if int(step[5:]) % 200 == 0} | {endpoint}
    require(len(relevant) == len(run_scores) and required <= run_scores.keys() <= entries.keys(),
            f"Incomplete or duplicate CPU score coverage: {run.name}")
    for checkpoint, row in run_scores.items():
        snapshot = snapshots[checkpoint]
        require(
            row["status"] == "PASS" and row["eval_clips"] == "3" and row["train_seed"] == str(seed)
            and entries[checkpoint]["actor.pt"] == row["actor_sha256"]
            and entries[checkpoint]["effective-config.json"] == row["runner_config_sha256"]
            and snapshot["train_physical_steps"] == int(row["train_physical_steps"])
            and snapshot["train_imagined_steps"] == int(row["train_imagined_steps"]),
            f"Incorrect CPU score provenance for {run.name}/{checkpoint}",
        )
    final = snapshots[endpoint]
    captures = {}
    result = {
        **memory, "checkpoint_count": len(entries), "final": final,
        "python_wall_s": complete["elapsed_s"], "cpu_final": run_scores[endpoint],
        "endpoint_hashes": entries[endpoint],
    }
    if method in {"A", "B", "C"}:
        config = single(phases, "run_config")
        require((config["seed"], config["envs"], config["motion_clips"]) == (seed, 256, 3), "Wrong training data or seed")
        actual = final["train_physical_steps"]
        cap = 10_240_000 if method == "A" else 10_240_256
        require(0 < actual <= cap, f"Incorrect budget: {run.name}")
        if actual < cap:
            require(complete["elapsed_s"] >= 3600, f"Unexplained incomplete budget: {run.name}")
        else:
            expected = 1250 if method == "A" else 1000
            require(final["policy_updates"] == expected, f"Incorrect learner counts: {run.name}")
        if method != "A":
            captures = {key: value for key, value in complete["counts"].items() if key.endswith("_graph_replays")}
            require(len(captures) == 2 and all(value > 1 for value in captures.values()), "Missing two learner graph replays")
    else:
        events = records(run / "frozen-wm.jsonl")
        finite_metrics(events)
        start, end = single(events, "start"), single(events, "end")
        updates = [event for event in events if event["event"] == "policy_update"]
        require(len(updates) == final["policy_updates"] == end["policy_updates"] > 4, "Invalid fixed-WM update count")
        require(len(updates) <= 1000 and len(updates) * 131072 == end["imagined_control_steps"], "Invalid imagined budget")
        require(len(updates) == 1000 or end["stop_reason"] == "wall_cap", "Unexplained incomplete fixed-WM budget")
        require(complete["counts"].get("physical_env_step", 0) == end["training_physical_steps"] == 0, "D collected physical training steps")
        require(start["wm_sha256"] == end["wm_before_sha256"] == end["wm_after_sha256"], "D changed the world model")
        require(updates[-1]["graph_captures"] == 1 and updates[-1]["graph_replays"] >= 2, "Missing D graph replays")
        result["fixed_start"] = start
        result["indices"] = [event["start_indices_sha256"] for event in updates]
        initial = next(event for event in events if event["event"] == "checkpoint" and event["policy_updates"] == 0)
        result["initial_outputs"] = {key: value for key, value in initial.items() if key.startswith("fixed_input_")}
        captures["policy_graph_replays"] = updates[-1]["graph_replays"]
    result["graph_replays"] = captures
    return result


def validate_pair(runs, pool, seed):
    ppo, bptt = (runs[method] for method in ("D-PPO", "D-BPTT"))
    require(ppo["fixed_start"] | {"mode": None, "wall_seconds": None}
            == bptt["fixed_start"] | {"mode": None, "wall_seconds": None},
            "Fixed source weights, seed, initial actor/critic or score starts differ")
    require(ppo["initial_outputs"] == bptt["initial_outputs"], "Initial fixed-input outputs differ")
    shared_count = min(len(ppo["indices"]), len(bptt["indices"]))
    require(ppo["indices"][:shared_count] == bptt["indices"][:shared_count], "D policy starts diverged")
    metadata = json.loads(pool.with_suffix(".pt.json").read_text())
    require(sha256(pool) == metadata["pool_sha256"] == ppo["fixed_start"]["pool_sha256"], "Pool digest mismatch")
    require(metadata["real_control_steps"] == 16384 and metadata["seed"] == seed, "Wrong fixed start acquisition")
    motion_errors = metadata["prediction_diagnostic"]["motion_results"]
    require(len(motion_errors) == 3, "No per-motion held-out WM test")
    for motion, horizons in motion_errors.items():
        require(
            set(horizons) == {"1", "7", "32"} and horizons["1"]["uninterrupted_windows"] > 0,
            f"No held-out one-step comparison for {motion}",
        )
    source = ppo["fixed_start"]["source_sha256"]
    require(source == metadata["source_sha256"]
            == {name: runs["C"]["endpoint_hashes"][name] for name in source},
            "D did not load the preregistered C endpoint")
    return shared_count, source


def validate(args):
    with args.scores.open(newline="") as stream:
        scores = list(csv.DictReader(stream))
    methods = ("A", "B", "C", "D-PPO", "D-BPTT")
    runs = {
        method: validate_run(args.runs / f"r1-s2-{method.lower()}-seed0", method, scores)
        for method in methods
    }
    shared_count, source = validate_pair(runs, args.runs / "r1-s2-d-shared-seed0.pt", 0)
    bench = args.runs / "r1-s2-m-seed0"
    bench_config = json.loads((bench / "config.json").read_text())
    require(bench_config["checkpoint_sha256"] == {name: source[name] for name in bench_config["checkpoint_sha256"]},
            "M did not use the same frozen C endpoint")
    entries = records(bench / "points.jsonl")
    batches = {64, 128, 256, 512, 1024, 2048, 4096, 8192}
    modes = {"physics", "sim", "dynamics", "wm", "actor_sim", "actor_wm"}
    require(
        len(entries) == 48 and {(row["batch"], row["mode"]) for row in entries}
        == {(batch, mode) for batch in batches for mode in modes},
        "Missing M matched batch or scope",
    )
    for row in entries:
        require(row["status"] in {"PASS", "NA_OOM"}, f"M point failed: {row['batch']}/{row['mode']}")
        if row["status"] == "PASS":
            require(math.isfinite(row["median_control_steps_per_s"]) and row["median_control_steps_per_s"] > 0, "Invalid M rate")
    require({row["mode"] for row in entries if row["batch"] == 256 and row["status"] == "PASS"} == modes,
            "M did not cover all comparable paths at the main capacity")
    return {
        "status": "PASS", "runs": runs, "fixed_initial_and_shared_indices_match": shared_count,
        "cpu_checkpoint_count": len(scores), "cpu_clip_records": len(scores) * 3,
        "m_passed_points": sum(row["status"] == "PASS" for row in entries),
        "m_oom_points": sum(row["status"] == "NA_OOM" for row in entries),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = validate(args)
    except (OSError, TypeError, ValueError, KeyError) as error:
        summary = {"status": "BLOCKED", "blocker": str(error)}
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary["status"], summary.get("blocker", ""))
    return int(summary["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
