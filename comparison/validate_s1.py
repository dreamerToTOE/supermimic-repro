"""Validate the R1-S1 RTX 4090 run logs, checkpoint hashes and CPU scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CLIP = "walk1_subject1"
ENVS = 256
PILOT_ITERATIONS = 4000
PILOT_WALL = 600
SMOKE_ITERATIONS = {"A": 256, "B": 241, "C": 241}
ROLES = ("a-smoke", "b-smoke", "c-smoke", "a-pilot", "b-pilot", "c-pilot", "d-ppo", "d-bptt")
PPO_CONFIG = {
    "epochs": 4, "minibatches": 4, "clip_range": 0.2, "init_std": 0.5,
    "lr": 0.0002, "value_coef": 0.5, "entropy_coef": 0.0, "max_grad_norm": 1.0,
}
SOURCE_FILES = ("actor.pt", "critic.pt", "world_model.pt", "effective-config.json")
SHA256 = re.compile(r"[a-f0-9]{64}")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def single(events: list[dict], name: str) -> dict:
    found = [row for row in events if row["event"] == name]
    require(len(found) == 1, f"Expected exactly one {name} event, found {len(found)}")
    return found[0]


def finite_metrics(events: list[dict]) -> None:
    for row in events:
        kind = row["event"]
        require(kind not in {"failed", "phase_error", "nonfinite"}, f"Failure event {kind}")
        if "metrics" in row:
            values = row["metrics"].values()
            require(
                bool(values) and all(isinstance(value, (int, float)) and math.isfinite(value) for value in values),
                f"Missing or non-finite metrics in {kind}",
            )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_hashes(run: Path, endpoint: int, method: str) -> tuple[dict[str, str], dict]:
    entries: dict[str, str] = {}
    verified = 0
    for line in (run / "checkpoint-sha256.txt").read_text().splitlines():
        match = re.fullmatch(r"([a-f0-9]{64}) [ *](.+)", line)
        require(match is not None, "Malformed checkpoint digest line")
        digest, name = match.groups()
        relative = Path(name)
        require(
            not relative.is_absolute() and ".." not in relative.parts and relative.parts[:1] == ("checkpoints",),
            "Unexpected checkpoint digest path",
        )
        key = relative.as_posix()
        require(key not in entries, f"Duplicate checkpoint digest entry {key}")
        payload = run / relative
        if payload.is_file():
            require(sha256(payload) == digest, f"SHA-256 mismatch for {key}")
            verified += 1
        entries[key] = digest

    names = ["actor.pt", "critic.pt", "effective-config.json"]
    files_by_method = {
        "A": ("ppo-state.pt",),
        "B": ("world_model.pt", "ppo-policy.pt"),
        "C": ("world_model.pt",),
        "D-ppo": ("log_std.pt", "frozen-source.json"),
        "D-bptt": ("frozen-source.json",),
    }
    names.extend(files_by_method[method])
    for step in {0, endpoint}:
        directory = f"checkpoints/step-{step:06d}"
        for name in names:
            require(f"{directory}/{name}" in entries, f"Missing checkpoint digest for {directory}/{name}")
    directory = f"checkpoints/step-{endpoint:06d}"
    final = {name: entries[f"{directory}/{name}"] for name in names}
    for name in ("actor.pt", "critic.pt"):
        require(entries[f"checkpoints/step-000000/{name}"] != final[name], f"Unchanged {name} digest")
    return final, {
        "endpoint": directory,
        "endpoint_sha256": final,
        "payloads_rehashed": verified,
        "manifest_only_entries": len(entries) - verified,
    }


def evaluate(run: Path, eval_root: Path | None, final: dict[str, str], motion: dict) -> dict:
    if eval_root is not None:
        path = eval_root / run.name
    else:
        path = run / ("evaluation" if (run / "evaluation").exists() else "cpu-eval")
    summary = json.loads((path / "eval-summary.json").read_text())
    with (path / "eval.csv").open(newline="") as data:
        rows = list(csv.DictReader(data))
    require(len(rows) == 1, "Expected one independent CPU evaluation row")
    row = rows[0]
    require(
        summary["device"] == "cpu" and summary["seed"] == 0 and row["seed"] == "0"
        and summary["clips_evaluated"] == summary["clips_expected"] == 1,
        "Evaluation did not use the frozen one-clip CPU protocol",
    )
    require(
        row["clip"] == CLIP and row["motion_sha256"] == motion["npz_sha256"]
        and int(row["expected_control_steps"]) == int(motion["output_frames"]),
        "Evaluation motion hash or full denominator differs from manifest",
    )
    require(
        summary["actor_sha256"] == row["actor_sha256"] == final["actor.pt"]
        and summary["runner_config_sha256"] == final["effective-config.json"],
        "Evaluation Actor or config hash differs from final checkpoint",
    )
    actual = int(row["actual_control_steps"])
    expected = int(row["expected_control_steps"])
    require(0 < actual <= expected and int(row["last_scored_reference_frame"]) == actual - 1, "Invalid physical evaluation step count")
    if row["outcome"] == "failed":
        require(int(row["failure_step"]) == actual and bool(row["failure_reason"]), "Missing scored failure step or reason")
    else:
        require(row["outcome"] == "complete" and actual == expected and not row["failure_reason"], "Invalid completion record")
    score = float(row["normalized_return"])
    reward = float(row["cumulative_reward"])
    upper = float(row["max_cumulative_reward"])
    wall = float(summary["wall_seconds"])
    require(all(map(math.isfinite, (score, reward, upper, wall))) and wall > 0, "Non-finite CPU score or wall time")
    require(math.isclose(upper, 0.1 * expected) and math.isclose(score, reward / upper, abs_tol=1e-10), "CPU full-reference reward denominator mismatch")
    require(
        summary["total_control_steps"] == actual and summary["reference_control_steps"] == expected
        and math.isclose(summary["mean_clip_normalized_return"], score, abs_tol=1e-10),
        "CPU aggregate disagrees with its per-clip row",
    )
    return {
        "clip": CLIP, "actual_control_steps": actual, "expected_control_steps": expected,
        "outcome": row["outcome"], "failure_reason": row["failure_reason"],
        "normalized_return": score, "wall_s": wall,
    }


def gpu_evidence(run: Path, pid: int) -> dict:
    before = (run / "gpu-before.txt").read_text()
    require(re.search(r"\bRTX 4090\b(?! *D\b)", before) is not None, "RTX 4090 not recorded at startup")
    with (run / "gpu-device.csv").open(newline="") as data:
        device = list(csv.DictReader(data, skipinitialspace=True))
    require(bool(device), "Missing sampled RTX 4090 device rows")
    require(all(23500 <= int(row["memory.total [MiB]"]) <= 25000 for row in device), "Unexpected sampled GPU memory capacity")
    with (run / "gpu-process.csv").open(newline="") as data:
        memory = [
            int(row["used_gpu_memory [MiB]"])
            for row in csv.DictReader(data, skipinitialspace=True)
            if row["pid"] == str(pid)
        ]
    require(bool(memory), "Missing process GPU samples for the recorded Python PID")
    return {
        "gpu": "RTX 4090",
        "device_peak_sampled_mib": max(int(row["memory.used [MiB]"]) for row in device),
        "process_peak_sampled_mib": max(memory),
        "mean_sampled_device_utilization_percent": (
            sum(int(row["utilization.gpu [%]"]) for row in device) / len(device)
        ),
    }


def configuration(evidence: dict, method: str, motion: dict) -> dict:
    runner = evidence["runner_cfg"]
    env = evidence["env_cfg"]
    require(
        evidence["task"] == "SuperMimic-GenCoord-G1" and str(evidence["device"]).startswith("cuda")
        and env["scene"]["num_envs"] == ENVS and env["seed"] == 0 and env["decimation"] == 4,
        "Expected 256-environment, seed-0 GenCoord G1 CUDA configuration",
    )
    require(
        isinstance(env["commands"]["motion"]["motion_file"], str)
        and Path(env["commands"]["motion"]["motion_file"]).name == Path(motion["npz_path"]).name,
        "Run did not select the preregistered motion file",
    )
    require(
        runner["representation"] == "gencoord" and runner["actor_obs"] == "rep_state" and runner["history_length"] == 1,
        "Actor input differs from locked GenCoord configuration",
    )
    if method in {"B", "C"}:
        require((runner["buffer_size"], runner["replay_ratio"]) == (1000, 16), "Replay configuration changed")
        wm = runner["wm"]
        require((wm["num_batches"], wm["batch_size"], wm["horizon"]) == (10, 2048, 8), "WM learner configuration changed")
    if method != "A":
        policy = runner["policy"]
        require(
            (policy["num_batches"], policy["batch_size"], policy["horizon"]) == (1, 4096, 32)
            and policy["survival_masking"] and (policy["gamma"], policy["lam"]) == (0.99, 0.95),
            "World-model policy configuration changed",
        )
    if method in {"A", "B", "D-ppo"}:
        ppo = evidence["frozen_wm"]["ppo"] if method == "D-ppo" else evidence["ppo_cfg"]
        require(all(ppo[key] == value for key, value in PPO_CONFIG.items()), "Preregistered PPO hyperparameters changed")
        if method == "A":
            require((ppo["horizon"], ppo["gamma"], ppo["lam"]) == (32, 0.99, 0.95), "A rollout or GAE changed")
    return runner


def windows(events: list[dict], updates: list[dict], method: str) -> list[dict]:
    if method == "A":
        end_times = {row["iteration"]: row["elapsed_s"] for row in updates}
        require(all(step in end_times for step in (1024, 1344, 1664)), "Two 10-update A steady windows unavailable")
        spans = [
            (low, high, end_times[high] - end_times[low], sum(low < row["iteration"] <= high for row in updates))
            for low, high in ((1024, 1344), (1344, 1664))
        ]
    else:
        policy = "ppo_wm" if method == "B" else "actor_bptt"
        by_start = {
            row["start_iter"]: row for row in events if row["event"] == "steady_window"
        }
        require({1000, 1400} <= by_start.keys(), "Two native steady_window events unavailable")
        spans = []
        for low, high in ((1000, 1400), (1400, 1800)):
            row = by_start[low]
            counts = row["counts"]
            require(
                row["end_iter_exclusive"] == high and row["real_control_steps"] == (high - low) * ENVS
                and counts["wm_updates"] == counts[policy + "_updates"] == 10,
                "Steady window does not contain the expected control steps and complete learner pairs",
            )
            spans.append((low, high, row["wall_s"], counts["wm_updates"]))
    for _, _, wall, count in spans:
        require(math.isfinite(wall) and wall > 0 and count >= 10, "Invalid steady-window timing or learner count")
    return [
        {
            "start_boundary": low, "end_boundary": high, "wall_s": wall, "learner_updates": count,
            "physical_steps": (high - low) * ENVS, "physical_steps_per_s": (high - low) * ENVS / wall,
        }
        for low, high, wall, count in spans
    ]


def online(events: list[dict], evidence: dict, method: str, phase: str, runner: dict) -> tuple[int, dict]:
    pilot = phase == "pilot"
    budget = PILOT_ITERATIONS if pilot else SMOKE_ITERATIONS[method]
    require(runner["max_iterations"] == budget, "Unexpected configured collection budget")
    config = single(events, "run_config")
    require(
        config["envs"] == ENVS and config["seed"] == 0 and config["motion_clips"] == 1
        and config["max_iterations"] == budget,
        "Recorded collection config does not match planned smoke/pilot",
    )
    launch = single(events, "comparison_method")
    require(not pilot or launch["wall_limit_s"] == PILOT_WALL, "Unexpected configured 600-second pilot wall guard")
    complete = single(events, "complete")
    if method == "A":
        end = single(events, "ppo_sim_complete")
        updates = [row for row in events if row["event"] == "ppo_update_end"]
        require(
            evidence["ppo_inductor_enabled"] and config["compile_ppo"]
            and not evidence["ppo_update_cuda_graph"]
            and all(evidence[f"simulation_{stage}_cuda_graph"] for stage in ("step", "forward", "reset")),
            "A GPU backend metadata does not confirm Inductor and native Warp graphs",
        )
        steps = end["physical_steps"]
        require(
            end["updates"] == len(updates) == steps // (ENVS * 32) >= 2
            and steps % (ENVS * 32) == 0 and end["iteration"] == steps // ENVS,
            "A rollout counts do not match measured physical steps",
        )
        require(
            end["actor_optimizer_steps"] == end["critic_optimizer_steps"] == 16 * len(updates)
            and end["wm_optimizer_steps"] == end["imagined_steps"] == 0
            and updates[0]["metrics"]["initial_ratio_max_abs_error"] <= 1e-3
            and updates[0]["metrics"]["first_minibatch_ratio_max_abs_error"] <= 1e-3,
            "A did not record expected PPO-only optimizer counts or old logprob agreement",
        )
        endpoint = end["iteration"]
        capped = end["stopped_for_wall_limit"]
        update_counts = {
            "policy_updates": len(updates), "wm_optimizer_steps": 0, "imagined_control_steps": 0,
            "actor_optimizer_steps": end["actor_optimizer_steps"], "critic_optimizer_steps": end["critic_optimizer_steps"],
            "ppo_update_cuda_graph": False,
            "first_policy_update_finish_s": updates[0]["elapsed_s"],
            "collector_wall_s": sum(row["collect_wall_s"] for row in updates),
            "policy_learner_wall_s": sum(row["update_wall_s"] for row in updates),
        }
    else:
        counts = complete["counts"]
        policy = "ppo_wm" if method == "B" else "actor_bptt"
        learner = "PpoWorldModelLearner" if method == "B" else "ActorCriticPolicyLearner"
        steps = counts["real_control_steps"]
        endpoint = complete["iteration"]
        expected = endpoint // 40
        require(steps == (endpoint + 1) * ENVS and expected >= 5, "Insufficient or inconsistent native physical steps")
        measured = {
            kind: [row for row in events if row["event"] == kind + "_end"]
            for kind in ("wm", policy)
        }
        for kind in ("wm", policy):
            require(
                len(measured[kind]) == counts[kind + "_updates"] == expected
                and all(row["metrics"] for row in measured[kind]),
                f"Expected {expected} complete {kind} updates",
            )
        captures = {}
        for label in ("WorldModelLearner", learner):
            begins = [row for row in events if row["event"] == "capture_begin" and row["learner"] == label]
            finishes = [
                row for row in events
                if row["event"] == "capture_and_first_replay_complete" and row["learner"] == label
            ]
            replays = counts[label + "_graph_replays"]
            require(
                len(begins) == len(finishes) == 1 and begins[0]["iteration"] == finishes[0]["iteration"] == 160
                and replays == expected - 3 >= 2,
                f"Missing actual {label} capture and subsequent replays",
            )
            captures[label] = replays
        if method == "B":
            require(
                all(row["metrics"]["Policy/old_ratio_max_error"] <= 1e-3 for row in measured[policy]),
                "B old logprob changed before PPO optimization",
            )
        actor, critic = (16, 16) if method == "B" else (1, 20)
        observed_actor = counts["ppo_actor_minibatches"] if method == "B" else counts["actor_bptt_minibatches"]
        require(
            counts["wm_minibatches"] == 10 * expected and observed_actor == actor * expected
            and counts["critic_minibatches"] == critic * expected
            and counts["imagined_control_steps"] == expected * 4096 * 32,
            "Native WM/Actor/Critic optimizer or real/imagined accounting mismatch",
        )
        capped = any(row["event"] == "wall_budget_reached" for row in events)
        update_counts = {
            "policy_updates": expected, "wm_optimizer_steps": counts["wm_minibatches"],
            "imagined_control_steps": counts["imagined_control_steps"],
            "actor_optimizer_steps": observed_actor, "critic_optimizer_steps": counts["critic_minibatches"],
            "graph_replays_including_first": captures,
            "first_policy_update_finish_s": measured[policy][0]["elapsed_s"],
            "collector_wall_s": complete["phase_host_seconds"]["collection"],
            "policy_learner_wall_s": complete["phase_host_seconds"][policy],
            "wm_learner_wall_s": complete["phase_host_seconds"]["wm"],
        }
    require(
        50000 <= steps <= budget * ENVS and (steps == budget * ENVS or (pilot and capped)),
        "Run did not reach the scheduled smoke/pilot budget or a recorded wall cap",
    )
    wall = complete["elapsed_s"]
    require(math.isfinite(wall) and wall > 0 and (not capped or wall >= PILOT_WALL), "Invalid training wall time")
    summary = {
        "physical_steps": steps, "training_wall_s": wall, "stopped_at_wall_cap": capped,
        "torch_peak_allocated_bytes": complete["torch_peak_allocated_bytes"],
        "torch_peak_reserved_bytes": complete["torch_peak_reserved_bytes"],
        **update_counts,
    }
    if pilot:
        summary["steady_windows"] = windows(events, updates if method == "A" else [], method)
    return endpoint, summary


def frozen(events: list[dict], mode: str) -> tuple[int, dict]:
    finite_metrics(events)
    start = single(events, "start")
    end = single(events, "end")
    updates = [row for row in events if row["event"] == "policy_update"]
    count = end["policy_updates"]
    require(
        len(updates) == count == 5 and all(row["mode"] == mode for row in events)
        and end["training_physical_steps"] == 0 and start["source_capture_real_steps"] == ENVS * 16
        and start["pool_rows"] == start["source_capture_real_steps"] and start["sample_seed"] == 0,
        "D missing frozen updates or mixes source capture with optimizer budget",
    )
    actor, critic = (16, 16) if mode == "ppo" else (1, 20)
    hashes = []
    for index, row in enumerate(updates, start=1):
        signature = row["start_indices_sha256"]
        require(SHA256.fullmatch(signature) is not None, "Invalid D start-index digest")
        hashes.append(signature)
        require(
            row["policy_updates"] == index and row["training_physical_steps"] == row["wm_optimizer_steps"] == 0
            and row["actor_optimizer_steps"] == actor * index
            and row["critic_optimizer_steps"] == critic * index
            and row["imagined_control_steps"] == index * 4096 * 32 and row["metrics"]
            and math.isfinite(row["learner_seconds"]) and row["learner_seconds"] > 0,
            "D optimizer or imagined step accounting mismatch",
        )
        if mode == "ppo":
            require(row["metrics"]["Policy/old_ratio_max_error"] <= 1e-3, "D-PPO old log probability changed")
    require(
        start["wm_sha256"] == end["wm_before_sha256"] == end["wm_after_sha256"]
        and start["actor_sha256"] != end["actor_after_sha256"] and start["critic_sha256"] != end["critic_after_sha256"]
        and end["imagined_control_steps"] == count * 4096 * 32,
        "D WM changed or policy/critic failed to change",
    )
    require(all(SHA256.fullmatch(start[key]) for key in ("pool_sha256", "wm_sha256", "actor_sha256", "critic_sha256", "score_indices_sha256")), "Invalid D shared asset or weight digest")
    initial_score = single([row for row in events if row.get("policy_updates") == 0], "checkpoint")
    outputs = {key: initial_score[key] for key in ("fixed_input_actor_sha256", "fixed_input_critic_sha256")}
    require(all(SHA256.fullmatch(value) for value in outputs.values()), "Invalid D fixed-input output digest")
    require(
        updates[-1]["graph_captures"] == 1 and updates[-1]["graph_replays"] >= 2,
        "D requires policy capture, first replay, and subsequent replay",
    )
    return count, {
        "physical_steps": 0, "source_capture_physical_steps": start["source_capture_real_steps"],
        "policy_updates": count, "imagined_control_steps": end["imagined_control_steps"],
        "wm_optimizer_steps": 0, "actor_optimizer_steps": actor * count, "critic_optimizer_steps": critic * count,
        "start": start, "sample_indices_sha256": hashes, "initial_outputs": outputs,
        "training_wall_s": end["wall_seconds"],
        "policy_learner_wall_s": sum(row["learner_seconds"] for row in updates),
        "torch_peak_allocated_bytes": updates[-1]["peak_allocated_bytes"],
        "torch_peak_reserved_bytes": updates[-1]["peak_reserved_bytes"],
        "graph_captures": updates[-1]["graph_captures"], "graph_replays": updates[-1]["graph_replays"],
    }


def validate(role: str, run: Path, eval_root: Path | None, motion: dict) -> dict:
    events = records(run / "phases.jsonl")
    finite_metrics(events)
    gpu = gpu_evidence(run, single(events, "python_entry")["pid"])
    upper = role[0].upper()
    phase = role.split("-", maxsplit=1)[1]
    if upper == "D":
        require(
            single(events, "comparison_method")["method"] == ("D-PPO" if phase == "ppo" else "D-BPTT")
            and single(events, "complete")["counts"].get("physical_env_step", 0) == 0,
            "D method label differs or an environment step ran during the frozen learner",
        )
        method = "D-" + phase
        endpoint, measured = frozen(records(run / "frozen-wm.jsonl"), phase)
        config_path = run / "checkpoints" / f"step-{endpoint:06d}" / "effective-config.json"
        if not config_path.is_file():
            config_path = run / "effective-config.json"
        configuration(json.loads(config_path.read_text()), method, motion)
    else:
        config = json.loads((run / "effective-config.json").read_text())
        method = upper
        require(
            config.get("algorithm", config.get("comparison_method")) == method
            and single(events, "comparison_method")["method"] == method,
            "Run method differs from requested acceptance role",
        )
        runner = configuration(config, method, motion)
        endpoint, measured = online(events, config, method, phase, runner)
    hashes, checkpoint = verify_hashes(run, endpoint, method)
    score = evaluate(run, eval_root, hashes, motion)
    return {"run": run.name, **measured, **gpu, "checkpoint": checkpoint, "cpu_evaluation": score}


def validate_pair(summary: dict) -> dict:
    ppo = summary["d-ppo"]
    bptt = summary["d-bptt"]
    source = summary["c-smoke"]["checkpoint"]["endpoint_sha256"]
    left, right = ppo["start"], bptt["start"]
    fields = (
        "source_sha256", "pool_sha256", "source_capture_real_steps", "pool_rows", "sample_seed",
        "wm_sha256", "actor_sha256", "critic_sha256", "score_indices_sha256",
    )
    require(all(left[key] == right[key] for key in fields), "D source, pool, or initial state does not match")
    require(ppo["initial_outputs"] == bptt["initial_outputs"], "D fixed-input initial policy or critic differs")
    require(left["source_sha256"] == {name: source[name] for name in SOURCE_FILES}, "D did not use the C-smoke checkpoint")
    count = min(len(ppo["sample_indices_sha256"]), len(bptt["sample_indices_sha256"]))
    require(
        count >= 2 and ppo["sample_indices_sha256"][:count] == bptt["sample_indices_sha256"][:count],
        "D first shared pool index sequences differ",
    )
    return {"matched_update_index_hashes": count, "pool_sha256": left["pool_sha256"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ROLES:
        parser.add_argument("--" + role, type=Path, help="Directory with copied training and checkpoint evidence")
    parser.add_argument("--eval-root", type=Path, help="CPU evidence grouped by run name (default: in each run folder)")
    parser.add_argument("--out", type=Path, help="Optional output JSON path")
    args = parser.parse_args()
    with (ROOT / "data-manifest.csv").open(newline="") as data:
        motion = next(row for row in csv.DictReader(data) if row["clip"] == CLIP)
    summary: dict = {}
    blocked: dict = {}
    for role in ROLES:
        run = getattr(args, role.replace("-", "_"))
        try:
            require(run is not None, "No run evidence supplied")
            summary[role] = validate(role, run, args.eval_root, motion)
        except FileNotFoundError as error:
            blocked[role] = f"Missing evidence: {Path(error.filename).name}"
        except (ValueError, KeyError, TypeError) as error:
            blocked[role] = str(error)
    if all(role in summary for role in ("d-ppo", "d-bptt", "c-smoke")):
        try:
            summary["d-pair"] = validate_pair(summary)
        except (ValueError, KeyError, TypeError) as error:
            blocked["d-pair"] = str(error)
    result = {"stage": "R1-S1", "status": "BLOCKED" if blocked else "PASS", "runs": summary, "blockers": blocked}
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text, end="")
    return int(bool(blocked))


if __name__ == "__main__":
    raise SystemExit(main())
