"""Verify the selected R0 evidence from the archive and the frozen motion manifest."""

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def main():
    inputs = {row["clip"]: row for row in rows(ROOT / "data-manifest.csv")}
    assert len(inputs) == 40
    assert sum(int(row["output_frames"]) for row in inputs.values()) == 441_140
    summary = {row["run"]: row for row in rows(HERE / "run-summary.csv")}
    windows = []
    for name, values in summary.items():
        source = HERE / "runs" / name
        events = [json.loads(line) for line in (source / "phases.jsonl").read_text().splitlines()]
        config, = (event for event in events if event["event"] == "run_config")
        final = events[-1]
        assert config["envs"] == int(values["num_envs"]) and config["seed"] == 0
        assert config["max_iterations"] == int(values["max_iterations"])
        assert final["event"] == values["outcome"] and final["iteration"] == int(values["last_iteration"])
        for field, metric in (
            ("main_control_steps", "real_control_steps"),
            ("completed_wm_updates", "wm_updates"),
            ("completed_actor_bptt_updates", "actor_bptt_updates"),
            ("completed_critic_minibatches", "critic_minibatches"),
            ("wm_graph_replays", "WorldModelLearner_graph_replays"),
            ("policy_graph_replays", "ActorCriticPolicyLearner_graph_replays"),
        ):
            assert int(values[field]) == final["counts"].get(metric, 0), (name, field)
        ends = [event["iteration"] for event in events if event["event"] == "checkpoint_archived"]
        assert int(values["latest_checkpoint_iteration"]) == ends[-1]
        if final["event"] == "failed":
            assert ends == [0] and final["type"] == "OutOfMemoryError"
            assert final["phase"] == "actor_bptt" and final["counts"]["wm_updates"] == 1
            assert "torch.OutOfMemoryError" in (source / "train.log").read_text()
        if name.startswith("r0-4080-eta-"):
            retained = [event for event in events if event["event"] == "steady_window"]
            assert len(retained) == 2
            for window in retained:
                assert window["real_control_steps"] == 81_920
                assert window["counts"]["WorldModelLearner_graph_replays"] == 8
                assert window["counts"]["ActorCriticPolicyLearner_graph_replays"] == 8
                windows.append((name, window["start_iter"], window["wall_s"]))
    assert sorted(windows) == sorted(
        (row["run"], int(row["start_iter"]), float(row["wall_s"])) for row in rows(HERE / "windows.csv")
    )

    for path in sorted((HERE / "eval").glob("*/eval.csv")):
        evaluation = rows(path)
        record = json.loads(path.with_name("eval-summary.json").read_text())
        assert len(evaluation) == record["clips_evaluated"] == len({row["clip"] for row in evaluation})
        assert len(evaluation) in (1, 40)
        scores = []
        for row in evaluation:
            asset = inputs[row["clip"]]
            assert row["motion_sha256"] == asset["npz_sha256"] and row["seed"] == "0"
            assert row["actor_sha256"] == record["actor_sha256"]
            expected, actual = int(row["expected_control_steps"]), int(row["actual_control_steps"])
            denominator = float(row["max_cumulative_reward"])
            assert 0 < actual <= expected == int(asset["output_frames"])
            assert int(row["last_scored_reference_frame"]) == actual - 1
            assert math.isclose(denominator, 0.1 * expected)
            score = float(row["cumulative_reward"]) / denominator
            assert math.isclose(score, float(row["normalized_return"]), rel_tol=1e-12)
            if row["outcome"] == "failed":
                assert int(row["failure_step"]) == actual and row["failure_reason"]
            else:
                assert row["outcome"] == "complete" and actual == expected and not row["failure_reason"]
            scores.append(score)
        assert math.isclose(math.fsum(scores) / len(scores), record["mean_clip_normalized_return"], rel_tol=1e-12)
        assert sum(int(row["actual_control_steps"]) for row in evaluation) == record["total_control_steps"]
    print(f"Verified {len(summary)} hardware runs, {len(windows)} steady windows, and five CPU evaluations.")


if __name__ == "__main__":
    main()
