"""Accession the completed A/B/C S4 runs for one exact seed and their frozen local scores."""

import argparse
from collections import defaultdict
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import re
import shlex
import tempfile

import score_saved as score
from validate_s1 import finite_metrics, gpu_evidence, require, sha256, single

REPO = Path(__file__).resolve().parents[1]
METHODS = ("A", "B", "C")
ENVS, MAX_OUTER, SAVE_OUTER, WALL_CAP, WALL_SAVE = 256, 240000, 40000, 7200, 1200
MANIFEST_SHA = "74eb49166d24907e831b35835cbf5e36c71d3ab0da96b8a98e4dadfae6b0b609"
MODELS = {"A": ("actor.pt", "critic.pt"), "B": ("actor.pt", "critic.pt", "world_model.pt"),
          "C": ("actor.pt", "critic.pt", "world_model.pt")}
OPT_RECORDS = {"A": ("ppo-state.pt",), "B": ("ppo-policy.pt",), "C": ()}
LEARNERS = {"B": ("ppo_wm", "PpoWorldModelLearner", 16, 16),
            "C": ("actor_bptt", "ActorCriticPolicyLearner", 1, 20)}


def read_json(path):
    return json.loads(path.read_text())


def file_inventory(path):
    return {file.name for file in path.iterdir() if file.is_file() and not file.is_symlink()}


def config_without_runtime_fields(config):
    """Discard byte-varying repr addresses and the explicitly changed execution fields."""
    normalized = json.loads(re.sub(r" at 0x[0-9a-fA-F]+>", " at [OBJECT_ADDRESS]>", json.dumps(config)))
    normalized.pop("checkpoint_schedule", None)
    normalized.pop("max_train_seconds", None)
    if "ppo_cfg" in normalized:
        normalized["ppo_cfg"].pop("save_wall_interval_s", None)
    runner = normalized["runner_cfg"]
    for key in ("run_name", "max_iterations", "save_interval", "wandb_run_path"):
        runner.pop(key, None)
    normalized["env_cfg"]["commands"]["motion"].pop("motion_file", None)
    return normalized


def validate_config(run, method, config, events, assets, seed):
    runner, env = config["runner_cfg"], config["env_cfg"]
    launch = single(events, "comparison_method")
    recorded = single(events, "run_config")
    outer = MAX_OUTER + (method != "A")
    parsed_seed = read_json(run / "parsed-config.json")["env"]["seed"]
    require(all(type(value) is int and value == seed for value in (parsed_seed, recorded["seed"], env["seed"])),
            "Parsed CLI, effective environment, or runtime seed differs from the requested S4 seed")
    require(launch["method"] == method and launch["wall_limit_s"] == WALL_CAP, "Wrong method or wall cap")
    require(
        config.get("comparison_method", config.get("algorithm")) == method
        and config["task"] == "SuperMimic-GenCoord-G1" and config["device"] == "cuda:0"
        and (env["scene"]["num_envs"], env["decimation"], env["sim"]["mujoco"]["timestep"])
        == (ENVS, 4, 0.005)
        and (recorded["envs"], recorded["motion_clips"], recorded["motion_frames"])
        == (ENVS, len(assets), sum(row["frames"] for row in assets.values()))
        and runner["max_iterations"] == recorded["max_iterations"] == outer
        and (runner["run_name"], runner["save_interval"], runner["log_interval"]) == (run.name, SAVE_OUTER, 20),
        "GenCoord seed, physical environment, clip count/frames, or runner cadence differs",
    )
    motion = env["commands"]["motion"]["motion_file"]
    require(isinstance(motion, str) and Path(motion).parts[-3:] == ("data", "npz", "*.npz"),
            "Wrong full-library motion glob in the effective configuration")
    native = "native_post_learner_plus_one_step"
    require(config["checkpoint_schedule"] == {
        "wall_interval_s": WALL_SAVE, "wall_limit_s": WALL_CAP, "step_interval": SAVE_OUTER,
        "step_label": "completed_outer_steps",
        "physical_interval_boundary": "completed_ppo_rollout" if method == "A" else native,
    }, "Checkpoint trigger configuration differs")
    if method == "A":
        require(recorded["compile_ppo"] is True and config["max_train_seconds"] == recorded["max_train_seconds"] == WALL_CAP
                and config["ppo_cfg"]["save_wall_interval_s"] == WALL_SAVE, "A PPO scheduling or Inductor differs")
    reference = REPO / f"comparison/results/S1/runs/r1-s1-{method.lower()}-pilot/effective-config.redacted.json"
    pilot = config_without_runtime_fields(read_json(reference))
    pilot_seed = pilot["env_cfg"]["seed"]
    require(type(pilot_seed) is int and pilot_seed == 0, "Unexpected seed in the approved pilot")
    pilot["env_cfg"]["seed"] = seed
    require(config_without_runtime_fields(config) == pilot,
            f"{method} configuration differs from the approved pilot beyond the expected seed "
            "and the existing formal execution fields")
    command = shlex.split((run / "command.txt").read_text())
    flags = {arg: command[index + 1] for index, arg in enumerate(command[:-1]) if arg.startswith("--")}
    require(all(flags.get(key) == value for key, value in {
        "--device": "cuda:0", "--env.seed": str(seed), "--num-envs": str(ENVS), "--motion-file": motion,
        "--runner.run-name": run.name, "--runner.max-iterations": str(outer),
        "--runner.save-interval": str(SAVE_OUTER), "--runner.log-interval": "20",
    }.items()), "Recorded command differs from the effective configuration")


def validate_timing(run, events):
    entry = single(events, "python_entry")
    completed = single(events, "complete")
    require(all(math.isfinite(value) and value >= 0 for value in completed["phase_host_seconds"].values()),
            "Non-finite or negative training phase duration")
    require(events[0] == entry and events[-1] == completed, "Expected one complete Python process")
    previous = -1.0
    utc_previous = None
    for row in events:
        at = datetime.fromisoformat(row["utc"])
        current = row["elapsed_s"]
        require(at.utcoffset() == timedelta(0) and (utc_previous is None or at >= utc_previous)
                and math.isfinite(current) and current >= 0 and current >= previous,
                f"Invalid event time order at {row['event']}")
        previous, utc_previous = current, at
    wall = (run / "wall.txt").read_text()
    elapsed = re.search(r"^\s*Elapsed \(wall clock\) time .*: ([\d:.]+)$", wall, re.M)
    require(re.search(r"^\s*Exit status: 0\s*$", wall, re.M) is not None and elapsed,
            "Missing externally timed successful exit")
    seconds = 0.0
    for part in elapsed[1].split(":"):
        seconds = seconds * 60 + float(part)
    require(seconds + 0.02 >= completed["elapsed_s"] > 0, "External process wall shorter than recorded Python span")
    result = {
        **gpu_evidence(run, entry["pid"]), "process_wall_s": seconds, "python_wall_s": completed["elapsed_s"],
        "start_utc": entry["utc"], "end_utc": completed["utc"],
        "torch_peak_allocated_bytes": completed["torch_peak_allocated_bytes"],
        "torch_peak_reserved_bytes": completed["torch_peak_reserved_bytes"],
    }
    require(result["torch_peak_reserved_bytes"] >= result["torch_peak_allocated_bytes"] > 0,
            "Missing or invalid PyTorch CUDA memory peaks")
    return completed, result


def learner_proof(events, complete, method, outer):
    counts = complete["counts"]
    require(counts["physical_env_step"] == outer, "Physical collection events disagree with checkpoint ticks")
    if method == "A":
        updates = [row for row in events if row["event"] == "ppo_update_end"]
        end = single(events, "ppo_sim_complete")
        n = outer // 32
        require(n >= 2 and n * 32 == outer and len(updates) == end["updates"] == n,
                "A does not end on an actual completed PPO rollout")
        for index, row in enumerate(updates, 1):
            require(
                (row["iteration"], row["physical_steps"], row["updates"]) == (32 * index, 8192 * index, index)
                and row["actor_optimizer_steps"] == row["critic_optimizer_steps"] == 16 * index
                and row["imagined_steps"] == row["wm_optimizer_steps"] == 0
                and 0 <= row["train_elapsed_s"] <= row["elapsed_s"]
                and row["collect_wall_s"] > 0 and row["update_wall_s"] > 0, "A update counters/clock disagree",
            )
        for name in ("initial_ratio_max_abs_error", "first_minibatch_ratio_max_abs_error"):
            require(0 <= updates[0]["metrics"][name] <= 0.001, "A initial PPO action ratio mismatch")
        require(all(end[key] == updates[-1][key] for key in (
            "iteration", "physical_steps", "updates", "actor_optimizer_steps", "critic_optimizer_steps",
            "wm_optimizer_steps", "imagined_steps",
        )), "A endpoint completion does not match the last optimizer event")
        require(not any(row["event"] == "capture_begin" for row in events),
                "Unexpected learner graph for the frozen A configuration")
        return {
            "policy_updates": n, "wm_optimizer_steps": 0, "actor_optimizer_steps": 16 * n,
            "critic_optimizer_steps": 16 * n, "imagined_control_steps": 0,
            "graph_replays_including_first": {}, "stopped_at_wall_cap": end["stopped_for_wall_limit"],
            "policy_learner_wall_s": math.fsum(row["update_wall_s"] for row in updates),
            "collection_wall_s": math.fsum(row["collect_wall_s"] for row in updates),
        }
    kind, label, actor, critic = LEARNERS[method]
    n = (outer - 1) // 40
    expected_ticks = list(range(40, outer, 40))
    expected_kinds = ("wm_begin", "wm_end", kind + "_begin", kind + "_end")
    observed_pairs = [
        (row["iteration"], row["event"]) for row in events if row["event"] in expected_kinds
    ]
    require(n >= 5 and observed_pairs == [(tick, event) for tick in expected_ticks for event in expected_kinds],
            f"{method} whole WM/Actor-Critic pairs do not match the native update cadence")
    actual_actor = counts["ppo_actor_minibatches" if method == "B" else "actor_bptt_minibatches"]
    require(
        complete["iteration"] == outer - 1 and counts["real_control_steps"] == outer * ENVS
        and counts["scheduled_pairs"] == n + 1 and counts["wm_updates"] == counts[kind + "_updates"] == n
        and counts["wm_minibatches"] == n * 10 and counts[kind + "_minibatches"] == n
        and actual_actor == n * actor and counts["critic_minibatches"] == n * critic
        and counts["imagined_control_steps"] == n * 131072, "Native collector or optimizer counters disagree",
    )
    if method == "B":
        require(all(0 <= row["metrics"]["Policy/old_ratio_max_error"] <= 0.001
                    for row in events if row["event"] == "ppo_wm_end"), "B PPO old action ratio mismatch")
    captures = {}
    observed = [row for row in events if row["event"] in {"capture_begin", "capture_and_first_replay_complete"}]
    require([(row["learner"], row["event"], row["iteration"]) for row in observed] == [
        (learner, event, 160) for learner in ("WorldModelLearner", label)
        for event in ("capture_begin", "capture_and_first_replay_complete")
    ], "Native Graph capture and first replay evidence missing")
    for learner in ("WorldModelLearner", label):
        require(counts[learner + "_graph_replays"] == n - 3, f"{learner} replay count differs")
        captures[learner] = n - 3
    wall_events = [row for row in events if row["event"] == "wall_budget_reached"]
    require(len(wall_events) <= 1 and all(
        row["elapsed_s"] >= WALL_CAP and row["real_control_steps"] == outer * ENVS for row in wall_events
    ), "Incorrect recorded wall stop")
    phase = complete["phase_host_seconds"]
    return {
        "policy_updates": n, "wm_optimizer_steps": 10 * n, "actor_optimizer_steps": actor * n,
        "critic_optimizer_steps": critic * n, "imagined_control_steps": n * 131072,
        "graph_replays_including_first": captures, "stopped_at_wall_cap": bool(wall_events),
        "policy_learner_wall_s": phase[kind], "collection_wall_s": phase["collection"],
        "wm_learner_wall_s": phase["wm"],
    }


def validate_checkpoints(events, method):
    """Use observed legal save events. Nominal targets label points without altering coordinates."""
    by_step = {}
    archive = [row for row in events if row["event"] == "checkpoint_archived"]
    boundaries = [row for row in events if row["event"] == "checkpoint_boundary"]
    require(len(archive) == len(boundaries) >= 2, "Missing checkpoint archive/boundary events")
    checkpoints = [Path(row["path"]).name for row in archive]
    require(checkpoints == [Path(row["path"]).name for row in boundaries], "Save and boundary labels differ")

    wall = WALL_SAVE
    previous_outer = -1
    previous_time = -1.0
    for index, (saved, row) in enumerate(zip(archive, boundaries, strict=True)):
        path = Path(row["path"])
        name, outer = path.name, row["outer_steps"]
        at, deferred = row["boundary_elapsed_s"], row["elapsed_s"]
        completed_iterations = outer if method == "A" else outer - 1
        require(
            name == f"step-{outer:06d}" and path.parent.name == "checkpoints"
            and outer > previous_outer
            and previous_time < min(at, saved["elapsed_s"]) <= max(at, saved["elapsed_s"]) <= deferred
            and (method != "A" or at <= saved["elapsed_s"])
            and row["physical_steps"] == outer * ENVS
            and (row["iteration"] == completed_iterations or (index == 0 and row["iteration"] == -1)),
            f"Invalid physical step, archive completion, or boundary clock at {name}",
        )
        if method == "A":
            require(outer % 32 == 0 and saved["physical_steps"] == row["physical_steps"], "Non-rollout A save")
            n = outer // 32
        else:
            n = max(0, (outer - 1) // 40)
        require(
            (row["wm_updates"], row["policy_updates"], row["imagined_steps"])
            == (0 if method == "A" else n, n, 0 if method == "A" else n * 131072),
            f"{name} has inconsistent observed learner counts",
        )

        is_final = index == len(boundaries) - 1
        physical_target = row["step_target_physical_steps"]
        scheduled_target = (completed_iterations * ENVS
                            if completed_iterations > 0 and completed_iterations % SAVE_OUTER == 0 else None)
        require(physical_target == (0 if outer == 0 else scheduled_target), f"Wrong nominal target at {name}")
        targets = row["wall_targets_s"]
        triggers = row["triggers"]
        expected_triggers = set()
        if index == 0:
            require(outer == 0, "No saved pre-collection initial state")
            expected_triggers.add("initial")
        if scheduled_target is not None:
            expected_triggers.add("step_interval")
        if targets:
            expected_triggers.add("wall_interval")
        for target in targets:
            require(target == wall and target <= deferred, f"Unexpected elapsed target at {name}")
            wall += WALL_SAVE
        require(at < wall, f"Missing crossed wall grid point at {name}")
        if outer == MAX_OUTER + (method != "A"):
            require(is_final, "Steps continued past the iteration cap")
            expected_triggers.add("iteration_limit")
        if "wall_limit" in triggers:
            require(is_final and deferred >= WALL_CAP and WALL_CAP in targets, "Invalid wall-limit save")
            expected_triggers.add("wall_limit")
        if not is_final:
            require(deferred < WALL_CAP, "Training continued beyond an observed capped boundary")
        require(bool(triggers) and len(triggers) == len(expected_triggers) and set(triggers) == expected_triggers,
                f"Unexpected checkpoint triggers at {name}")
        by_step[name] = row
        previous_outer, previous_time = outer, deferred
    end = next(reversed(by_step.values()))
    required_physical = {value * ENVS for value in range(0, end["outer_steps"] + (method == "A"), SAVE_OUTER)}
    require({row["step_target_physical_steps"] for row in by_step.values()} - {None} == required_physical,
            "Missing scheduled physical checkpoint")
    require(any(trigger in end["triggers"] for trigger in ("iteration_limit", "wall_limit")),
            "Terminal archive reached neither actual stopping boundary")
    return by_step


def tensors_in(value):
    import torch

    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for nested in value.values():
            yield from tensors_in(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            yield from tensors_in(nested)
    elif isinstance(value, float):
        require(math.isfinite(value), "Non-finite scalar in saved training state")


def verify_payloads(run, method, checkpoints, config):
    import torch

    declared = score.checkpoint_entries(run)
    archive = run / "checkpoints"
    require(declared.keys() == checkpoints.keys() == {path.name for path in archive.iterdir()},
            "Final checkpoint digest list, disk snapshot folders, and events do not match")
    initial_state, observed_changes = {}, {}
    endpoint = next(reversed(checkpoints))
    verified = 0
    config_sha = sha256(run / "effective-config.json")
    for step in checkpoints:
        folder = archive / step
        hashes = declared[step]
        required = {"effective-config.json", *MODELS[method], *OPT_RECORDS[method]}
        if config["runner_cfg"]["sampling_mode"] == "return":
            required.add("sampling-distribution.pt")
        require(folder.is_dir() and not folder.is_symlink() and required == hashes.keys()
                and hashes.keys() == file_inventory(folder) and len(list(folder.iterdir())) == len(hashes),
                f"Incomplete, undeclared or non-original payload in {folder}")
        require(hashes["effective-config.json"] == config_sha, f"{step} effective configuration differs from the run")
        for name, digest in sorted(hashes.items()):
            path = folder / name
            require(sha256(path) == digest, f"SHA-256 mismatch in {path}")
            verified += 1
            if path.suffix != ".pt":
                continue
            value = torch.load(path, map_location="cpu", weights_only=True)
            count = 0
            for tensor in tensors_in(value):
                require(bool(torch.isfinite(tensor).all().item()), f"Non-finite state in {path}")
                count += 1
            require(count > 0, f"No saved tensors in {path}")
            if name not in MODELS[method] or step not in {"step-000000", endpoint}:
                continue
            model = value["dynamics"] if name == "world_model.pt" else value
            params = {key: item for key, item in model.items() if key.endswith((".weight", ".bias"))}
            require(bool(params), f"No model parameters in {path}")
            if step == "step-000000":
                initial_state[name] = params
                continue
            start = initial_state[name]
            require(start.keys() == params.keys() and all(
                start[key].shape == params[key].shape and start[key].dtype == params[key].dtype for key in params
            ), f"Model parameter layout changed in {path}")
            observed_changes[name] = sum(not torch.equal(start[key], item) for key, item in params.items())
            require(observed_changes[name] > 0, f"No actual model parameter update in {path}")
    return declared, {"number_of_raw_files_rehashed": verified, "changed_parameter_tensors_at_end": observed_changes}


def validate_run(run, method, assets, seed):
    expected_name = f"r1-s4-{method.lower()}-seed{seed}"
    require(run.name == expected_name, f"Expected named raw run {expected_name}")
    phases = score.records(run / "phases.jsonl")
    finite_metrics(phases)
    config = read_json(run / "effective-config.json")
    validate_config(run, method, config, phases, assets, seed)
    complete, timing = validate_timing(run, phases)
    checkpoints = validate_checkpoints(phases, method)
    endpoint = next(reversed(checkpoints))
    final = checkpoints[endpoint]
    outer = final["outer_steps"]
    learner = learner_proof(phases, complete, method, outer)
    terminal_triggers = set(final["triggers"])
    require(
        ("wall_limit" in terminal_triggers) == learner["stopped_at_wall_cap"]
        and (outer == MAX_OUTER + (method != "A")) == ("iteration_limit" in terminal_triggers)
        and (not learner["stopped_at_wall_cap"] or timing["python_wall_s"] >= WALL_CAP),
        "Endpoint cap provenance disagrees across training and checkpoint records",
    )
    if method == "A":
        updates = {row["iteration"]: row for row in phases if row["event"] == "ppo_update_end"}
        for row in list(checkpoints.values())[1:]:
            outer_at_save = row["outer_steps"]
            boundary_clock = row["boundary_elapsed_s"]
            require(boundary_clock == updates[outer_at_save]["train_elapsed_s"],
                    "A checkpoint clock differs from its last successful optimizer boundary")
            targets = row["wall_targets_s"]
            if targets and outer_at_save > 32:
                require(updates[outer_at_save - 32]["train_elapsed_s"] < targets[0],
                        "A wall target skipped a prior completed PPO boundary")
    hashes, payloads = verify_payloads(run, method, checkpoints, config)
    snapshots = score.checkpoint_events(run)
    require(snapshots.keys() == checkpoints.keys(), "Scorer and formal checkpoint labels disagree")
    return {
        "name": run.name, "train_seed": seed, "final_checkpoint": endpoint, "actual_physical_steps": final["physical_steps"],
        "stop_triggers": final["triggers"], **timing, **learner, **payloads,
        "endpoint_checkpoint_sha256": hashes[endpoint],
        "raw_training_evidence_sha256": {name: sha256(run / name) for name in (
            "checkpoint-sha256.txt", "effective-config.json", "parsed-config.json", "phases.jsonl", "command.txt", "wall.txt",
        )},
        "events": checkpoints, "snapshots": snapshots, "sha256": hashes,
    }


def frozen_priority(runs):
    """Union observed shared physical targets, shared wall targets, and each endpoint."""
    physical = defaultdict(set)
    time_grid = defaultdict(set)
    for method, run in runs.items():
        for row in run["events"].values():
            if row["step_target_physical_steps"] is not None:
                physical[row["step_target_physical_steps"]].add(method)
            for target in row["wall_targets_s"]:
                time_grid[target].add(method)
    common_physical = {target for target, methods in physical.items() if methods == set(METHODS)}
    common_wall = {target for target, methods in time_grid.items() if methods == set(METHODS)}
    expected = []
    for method, run in runs.items():
        for name, row in run["events"].items():
            reasons = []
            if row["step_target_physical_steps"] in common_physical:
                reasons.append("common_physical_target")
            if set(row["wall_targets_s"]) & common_wall:
                reasons.append("common_wall_target")
            if name == run["final_checkpoint"]:
                reasons.append("endpoint")
            if reasons:
                expected.append({
                    "method": method, "run": run["name"], "train_seed": run["train_seed"], "checkpoint": name,
                    "priority_reasons": "|".join(reasons),
                    "actual_physical_steps": row["physical_steps"], "actual_boundary_wall_s": row["boundary_elapsed_s"],
                    "nominal_step_target": row["step_target_physical_steps"],
                    "nominal_wall_targets": "|".join(map(str, row["wall_targets_s"])),
                })
    return expected, sorted(common_physical), sorted(common_wall)


def check_score_proof(path, row, joined, hashes, snapshot, runtime, assets, seed):
    proof = read_json(path / "evaluation-run.json")
    identity = proof["identity"]
    actor, config = hashes["actor.pt"], hashes["effective-config.json"]
    require(identity == {"runtime": runtime, "motion_assets": assets, "actor_sha256": actor, "config_sha256": config},
            f"Wrong frozen scorer identity at {path}")
    require(set(proof["score_sha256"]) == set(score.SCORE_FILES) and all(
        sha256(path / name) == proof["score_sha256"][name] for name in score.SCORE_FILES
    ), f"Scorer output digest mismatch at {path}")
    command = proof["command"]
    flags = {item: command[index + 1] for index, item in enumerate(command[:-1]) if item.startswith("--")}
    require(
        Path(command[2]).as_posix().endswith("/scripts/evaluate.py") and command[1] == "-I"
        and flags.get("--seed") == "0" and flags.get("--device") == "cpu" and flags.get("--expected-clips") == "40"
        and Path(flags["--checkpoint"]).parts[-3:] == ("checkpoints", path.name, "actor.pt")
        and Path(flags["--runner-config"]).parts[-3:] == ("checkpoints", path.name, "effective-config.json"),
        f"Invalid independent scorer command at {path}",
    )
    summary, clips = score.validate_score(path, identity, assets)
    require(summary["actor_obs"] == "rep_state" and summary["history_length"] == 1
            and math.isfinite(proof["external_wall_s"]) and proof["external_wall_s"] >= summary["wall_seconds"],
            f"Invalid physical score/timing identity at {path}")
    if row is None:
        return None
    counts = {
        "eval_clips": summary["clips_evaluated"], "complete": summary["completed"], "failed": summary["failed"],
        "actual_control_steps": summary["total_control_steps"], "reference_control_steps": summary["reference_control_steps"],
    }
    times = {
        "normalized_return": summary["mean_clip_normalized_return"], "rollout_seconds": summary["rollout_seconds"],
        "eval_wall_s": summary["wall_seconds"], "eval_process_wall_s": proof["external_wall_s"],
    }
    warnings = (path / "eval.log").read_text(errors="replace").lower().splitlines()
    counts.update({name: sum(any(phrase in line for phrase in phrases) for line in warnings)
                   for name, phrases in score.WARNING_TEXT.items()})
    require(
        row["train_seed"] == str(seed) and row["actor_sha256"] == actor and row["runner_config_sha256"] == config
        and all(int(row[key]) == expected for key, expected in counts.items())
        and all(float(row[key]) == expected for key, expected in times.items())
        and all(row[key] == str(value if value is not None else "") for key, value in snapshot.items()),
        f"Aggregated checkpoint row disagrees with {path}",
    )
    require(len(joined) == len(clips) and {clip["clip"] for clip in joined} == set(assets),
            f"Missing or duplicate aggregated per-clip scoring rows for {path}")
    by_clip = {clip["clip"]: clip for clip in joined}
    for raw in clips:
        combined = by_clip[raw["clip"]]
        require(
            all(combined[key] == value for key, value in raw.items() if key != "checkpoint")
            and combined["train_seed"] == str(seed)
            and all(combined[key] == str(value if value is not None else "") for key, value in snapshot.items())
            and float(combined["coverage"]) == int(raw["actual_control_steps"]) / int(raw["expected_control_steps"]),
            f"Aggregated {raw['clip']} row differs from raw scoring at {path}",
        )
    return row


def accession_scores(root, runs, runtime, assets, seed):
    known = {(run["name"], point): (run, point) for run in runs.values() for point in run["events"]}
    checkpoint_csv = root / "eval-checkpoints.csv"
    clip_csv = root / "eval-per-clip.csv"
    index = {}
    for row in (score.read_csv(checkpoint_csv) if checkpoint_csv.exists() else []):
        key = row["run"], row["checkpoint"]
        require(key not in index and key in known and row["status"] in {"PASS", "BLOCKED"},
                f"Unexpected scoring index row for {key}")
        index[key] = row
    per_clip = defaultdict(list)
    for row in (score.read_csv(clip_csv) if clip_csv.exists() else []):
        key = row["run"], row["checkpoint"]
        require(key in index and index[key]["status"] == "PASS", f"Unexpected aggregated scoring row for {key}")
        per_clip[key].append(row)
    for proof in root.glob("*/*/evaluation-run.json"):
        name = proof.parent.name
        if not re.fullmatch(r"step-\d{6,}", name):
            continue
        key = proof.parent.parent.name, name
        require(key in known, f"Scorer root contains an unknown valid-looking checkpoint {key}")

    validated, not_indexed = {}, []
    for key, (run, point) in known.items():
        path = root.joinpath(*key)
        row = index.get(key)
        raw = (path / "evaluation-run.json").is_file()
        indexed = row is not None and row["status"] == "PASS"
        require(raw or not indexed, f"Aggregate claims PASS but raw scorer proof is missing for {key}")
        if not raw:
            continue
        result = check_score_proof(path, row if indexed else None, per_clip[key], run["sha256"][point],
                                   run["snapshots"][point], runtime, assets, seed)
        if result is None:
            not_indexed.append("/".join(key))
        else:
            validated[key] = result
    return validated, not_indexed, index


def validate(args):
    seed = args.seed
    require(type(seed) is int and seed in (1, 2), "S4 requires an exact training seed of 1 or 2")
    with tempfile.TemporaryDirectory(prefix="s4-accession-assets-") as temporary:
        require(sha256(REPO / "data-manifest.csv") == MANIFEST_SHA, "Unexpected LAFAN1 asset manifest")
        assets = score.motions("all", Path(temporary))
    require(len(assets) == 40 and sum(clip["frames"] for clip in assets.values()) == 441140,
            "Expected the frozen full-library physical denominator")
    _, _, runtime = score.environment()
    inputs = (args.a, args.b, args.c)
    runs = {method: validate_run(directory.resolve(), method, assets, seed)
            for method, directory in zip(METHODS, inputs, strict=True)}
    for a, b in zip(METHODS, METHODS[1:]):
        require(datetime.fromisoformat(runs[a]["end_utc"]) <= datetime.fromisoformat(runs[b]["start_utc"]),
                "S4 training runs do not follow the verified serial GPU order")
    expected, physical, times = frozen_priority(runs)
    if args.expected_grid:
        rows = score.read_csv(args.expected_grid)
        identities = {(row["method"], row["checkpoint"]) for row in rows}
        require(len(rows) == len(identities) and identities == {
            (row["method"], row["checkpoint"]) for row in expected
        }, "Supplied priority grid differs from the observed common-grid/endpoints rule")
    passed, not_indexed, index = accession_scores(args.scores, runs, runtime, assets, seed)
    missing = []
    for row in expected:
        key = row["run"], row["checkpoint"]
        row["score_status"] = "PASS" if key in passed else "UNSCORED"
        if key not in passed:
            reason = "raw_score_not_in_aggregate" if "/".join(key) in not_indexed else "no_completed_score"
            if key in index and index[key]["status"] == "BLOCKED":
                reason = index[key].get("error") or "scorer_blocked"
            row["score_status"] = reason
            missing.append({"run": key[0], "checkpoint": key[1], "reason": reason})
    priority_keys = {(row["run"], row["checkpoint"]) for row in expected}
    trajectories = [
        {
            "run": run["name"], "train_seed": seed, "checkpoint": step, **snapshot,
            "scope": "priority" if (run["name"], step) in priority_keys else "retained",
            "score_validated": (run["name"], step) in passed,
            "actor_sha256": run["sha256"][step]["actor.pt"],
            "runner_config_sha256": run["sha256"][step]["effective-config.json"],
        }
        for run in runs.values() for step, snapshot in run["snapshots"].items()
    ]
    result = {
        "status": "PARTIAL" if missing else "PASS", "training_validation": "PASS", "train_seed": seed, "eval_seed": 0,
        "purpose": "Core training and frozen priority score accession. Endpoint tracking-error diagnostics separate.",
        "manifest_sha256": MANIFEST_SHA, "scorer_runtime": runtime,
        "actual_common_physical_upper_steps": min(run["actual_physical_steps"] for run in runs.values()),
        "actual_common_final_boundary_wall_s": min(run["events"][run["final_checkpoint"]]["boundary_elapsed_s"]
                                                   for run in runs.values()),
        "nominal_shared_physical_targets": physical, "nominal_shared_wall_targets_s": times,
        "actual_coordinates_preserved": True, "interpolated_points": 0,
        "priority_checkpoint_count": len(expected), "validated_score_checkpoints": len(passed),
        "validated_score_clip_rows": 40 * len(passed), "missing_priority_scores": missing,
        "validated_raw_but_unindexed_scores": not_indexed,
        "aggregate_score_inputs_sha256": {
            name: sha256(args.scores / name) for name in ("eval-checkpoints.csv", "eval-per-clip.csv")
            if (args.scores / name).is_file()
        },
        "runs": {method: {key: value for key, value in run.items() if key not in {"events", "snapshots", "sha256"}}
                 for method, run in runs.items()},
    }
    return result, expected, trajectories, list(passed.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(1, 2), required=True, help="Exact S4 training seed")
    for method in METHODS:
        parser.add_argument(f"--{method.lower()}", type=Path, required=True, metavar="RAW_RUN")
    parser.add_argument("--scores", type=Path, required=True, help="Unified local score root with raw and aggregate files")
    parser.add_argument("--expected-grid", type=Path, help="Optional independently supplied CSV with method,checkpoint")
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for validation JSON and computed grids")
    args = parser.parse_args()

    import torch
    torch.set_num_threads(1)
    args.out_dir.mkdir()
    try:
        result, expected, trajectories, observed = validate(args)
        score.publish_csv(args.out_dir, "priority-checkpoints.csv", expected)
        score.publish_csv(args.out_dir, "all-checkpoints.csv", trajectories)
        score.publish_csv(args.out_dir, "validated-score-checkpoints.csv", observed)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, IndexError) as error:
        result = {"status": "FAIL", "blocker": str(error)}
    score.write_json(args.out_dir / "validation.json", result)
    print(result["status"], result.get("blocker", f"{len(result.get('missing_priority_scores', []))} scores missing"))
    return {"PASS": 0, "PARTIAL": 2, "FAIL": 1}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
