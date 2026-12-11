"""Verify the training archive against frozen checkpoint and motion manifests."""

from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import mean


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HEX = re.compile(r"[0-9a-f]{64}")
METRICS = ("actual_control_steps", "last_scored_reference_frame", "outcome", "failure_step",
           "failure_reason", "cumulative_reward", "max_cumulative_reward", "normalized_return")
EXPECTED = {
    "formal": (0, range(0, 40001, 4000)),
    "seed0-long": (0, range(0, 160001, 40000)),
    "seed1-attempt1": (1, range(0, 160001, 40000)),
    "seed1-attempt2": (1, (0, 40000)),
    "seed1-attempt3": (1, (0,)),
    "seed1-attempt4": (1, range(0, 240001, 40000)),
}
WEIGHT_FILES = ("actor.pt", "critic.pt", "world_model.pt", "effective-config.json")
FINISHED = {"formal": (40000, 1000), "seed0-long": (160000, 4000), "seed1-attempt4": (240000, 6000)}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scores_match(left, right):
    return isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-12)


def read_manifests():
    manifests = {}
    for run, (_, steps) in EXPECTED.items():
        path = HERE / "runs" / run / "checkpoint-sha256.txt"
        records = {}
        for line in path.read_text().splitlines():
            digest, member = line.split(maxsplit=1)
            require(HEX.fullmatch(digest) and member not in records, line)
            records[member] = digest
        require(records.keys() == {f"checkpoints/step-{step:06d}/{name}" for step in steps
                                   for name in WEIGHT_FILES}, f"{run}: wrong checkpoint set")
        manifests[run] = records
    return manifests


def verify_results(digests):
    data = read_csv(ROOT / "data-manifest.csv")
    by_motion = {row["clip"]: row for row in data}
    require(len(data) == len(by_motion) == 40, "data manifest must have 40 unique motions")
    require(sum(int(row["output_frames"]) for row in data) == 441140, "reference frame count differs")
    clips = defaultdict(list)
    for row in read_csv(HERE / "eval-per-clip.csv"):
        clips[row["run"], row["step"], row["repeat"]].append(row)

    seen = set()
    for point in read_csv(HERE / "eval-checkpoints.csv"):
        run, step, repeat = key = point["run"], point["step"], point["repeat"]
        expected_frames = int(point["reference_control_steps"])
        expected_control_steps = 256 * (int(step) + 1)
        require(key not in seen, f"{key}: duplicate checkpoint summary")
        seen.add(key)
        rows = clips[key]
        require(len(rows) == int(point["clips"]) == 40 and [row["clip"] for row in rows] == sorted(by_motion),
                f"{key}: expected each motion once in lexical order")
        require(expected_frames == 441140 and int(point["train_control_steps"]) == expected_control_steps,
                f"{key}: checkpoint control budget differs")
        require(int(point["train_seed"]) == EXPECTED[run][0] and point["eval_seed"] == "0", f"{key}: seed differs")
        prefix = f"checkpoints/step-{int(step):06d}"
        require(point["actor_sha256"] == digests[run][f"{prefix}/actor.pt"] and
                point["runner_config_sha256"] == digests[run][f"{prefix}/effective-config.json"],
                f"{key}: weight/config identity differs")
        require(HEX.fullmatch(point["original_eval_csv_sha256"]), f"{key}: invalid archived source hash")
        returns, coverage, executed_quality = [], [], []
        for row in rows:
            clip = row["clip"]
            n, n_ref = int(row["actual_control_steps"]), int(row["expected_control_steps"])
            require(row["actor_sha256"] == point["actor_sha256"] and row["checkpoint"].endswith(f"{prefix}/actor.pt"),
                    f"{key}/{clip}: wrong actor")
            require(row["eval_seed"] == row["seed"] == "0" and row["train_seed"] == point["train_seed"],
                    f"{key}/{clip}: seed differs")
            require(row["motion_sha256"] == by_motion[clip]["npz_sha256"] and
                    n_ref == int(by_motion[clip]["output_frames"]), f"{key}/{clip}: motion identity differs")
            require(1 <= n <= n_ref and int(row["last_scored_reference_frame"]) == n - 1,
                    f"{key}/{clip}: inconsistent frame or control count")
            if row["outcome"] == "complete":
                require(n == n_ref and not row["failure_step"] and not row["failure_reason"],
                        f"{key}/{clip}: invalid complete status")
            else:
                causes = row["failure_reason"].split("|")
                require(row["outcome"] == "failed" and int(row["failure_step"]) == n and
                        len(causes) == len(set(causes)) and set(causes) <= {"anchor_pos", "anchor_ori"},
                        f"{key}/{clip}: invalid early termination")
            cumulative = float(row["cumulative_reward"])
            fraction = n / n_ref
            score = cumulative / (0.1 * n_ref)
            require(isfinite(score) and score <= fraction + 1e-6 and
                    scores_match(row["max_cumulative_reward"], 0.1 * n_ref) and
                    scores_match(row["normalized_return"], score), f"{key}/{clip}: wrong return")
            returns.append(score)
            coverage.append(fraction)
            executed_quality.append(score / fraction)
        completions = sum(row["outcome"] == "complete" for row in rows)
        require(completions == int(point["completed"]) and 40 - completions == int(point["failed"]),
                f"{key}: complete/failed aggregate differs")
        require(sum(int(row["actual_control_steps"]) for row in rows) == int(point["actual_control_steps"]),
                f"{key}: actual control-step total differs")
        for metric, values in (("normalized_return", returns), ("equal_clip_coverage", coverage),
                               ("equal_clip_executed_quality", executed_quality)):
            require(scores_match(point[metric], mean(values)), f"{key}: aggregate {metric} differs")

    expected_points = {
        *(("formal", str(step), "0") for step in range(4000, 40001, 4000)),
        *(("seed0-long", str(step), "0") for step in range(40000, 160001, 40000)),
        *(("seed1-attempt4", str(step), "0") for step in (160000, 200000, 240000)),
        ("seed1-attempt1", "160000", "0"), ("formal", "40000", "1"),
    }
    require(seen == clips.keys() == expected_points, "checkpoint evaluation set differs from archive")
    first, second = (clips["formal", "40000", run_repeat] for run_repeat in ("0", "1"))
    require(all(all(a[field] == b[field] for field in METRICS) for a, b in zip(first, second)),
            "frozen A endpoint did not reproduce its scored fields")
    return sum(map(len, clips.values())), len(seen)


def verify_events():
    for run, (step, learner_rounds) in FINISHED.items():
        path = HERE / "runs" / run / "phase-events-excerpt.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        final = events[-1]
        require(final["event"] == "complete" and final["iteration"] == step, f"{run}: missing complete event")
        counts = final["counts"]
        require(counts["real_control_steps"] == (step + 1) * 256 and
                counts["wm_updates"] == counts["actor_bptt_updates"] == learner_rounds and
                counts["critic_minibatches"] == 20 * learner_rounds, f"{run}: update counters differ")
        captures = [row for row in events if row["event"] == "capture_and_first_replay_complete"]
        require(len(captures) == 2 and all(row["iteration"] == 160 for row in captures) and
                counts["WorldModelLearner_graph_replays"] ==
                counts["ActorCriticPolicyLearner_graph_replays"] == learner_rounds - 3,
                f"{run}: CUDA Graph counters differ")
    for row in read_csv(HERE / "source-digests.csv"):
        archived = HERE / row["archive_file"]
        require(sha256(archived.read_bytes()).hexdigest() == row["archive_sha256"], f"{archived.name}: wrong digest")


if __name__ == "__main__":
    total, points = verify_results(read_manifests())
    verify_events()
    print(f"Verified {total} archived clip records across {points} evaluations and all three completed training excerpts.")
