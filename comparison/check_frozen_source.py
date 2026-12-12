"""Fail closed between S4 frozen-model stages. Read only the named run and its source."""

import argparse
import json
import os
from pathlib import Path

from validate_s1 import finite_metrics, records, require, sha256, single


def validate(run, method, seed, motions):
    events = records(run / "phases.jsonl")
    finite_metrics(events)
    launch = single(events, "comparison_method")
    env = single(events, "run_config")
    end = single(events, "complete")
    config = json.loads((run / "effective-config.json").read_text())
    parsed = json.loads((run / "parsed-config.json").read_text())
    require(events[-1] == end and launch["method"] == method and launch["wall_limit_s"] == 3600,
            "Incomplete or mismatched job")
    require((env["seed"], env["envs"], env["motion_clips"], env["motion_frames"]) == (seed, 256, 3, 38613)
            and parsed["env"]["seed"] == config["env_cfg"]["seed"] == seed, "Seed or workload differs")
    require(config["env_cfg"]["commands"]["motion"]["motion_file"] == motions, "Motion order differs")
    runner = config["runner_cfg"]
    if method == "C":
        require((runner["max_iterations"], runner["save_interval"], runner["log_interval"]) == (40001, 8000, 20),
                "Wrong three-motion source schedule")
        step = end["iteration"]
        counts = end["counts"]
        require(0 < counts["real_control_steps"] == 256 * (step + 1) <= 10_240_256, "Source budget differs")
        if step != 40000:
            cap = single(events, "wall_budget_reached")
            require(end["elapsed_s"] >= 3600 and cap["real_control_steps"] == counts["real_control_steps"],
                    "Unexpected source stop")
        for learner in ("WorldModelLearner", "ActorCriticPolicyLearner"):
            require(counts[learner + "_graph_replays"] >= 2, "Source did not replay both graphs")
        endpoint = run / "checkpoints" / f"step-{step:06d}"
        for name in ("world_model.pt", "actor.pt", "critic.pt", "effective-config.json"):
            require((endpoint / name).is_file(), f"Missing source checkpoint file {name}")
        return endpoint.resolve()

    pool = Path(os.environ["R1_START_POOL"])
    source = Path(os.environ["R1_WM_CHECKPOINT"])
    meta = json.loads(pool.with_suffix(".pt.json").read_text())
    require((meta["rows"], meta["real_control_steps"], meta["seed"], meta["physical_envs"], meta["reset_sampling"])
            == (16384, 16384, seed, 256, "uniform"), "Unexpected start pool")
    require(meta["pool_sha256"] == sha256(pool), "Pool SHA mismatch")
    require(meta["source_sha256"] == {name: sha256(source / name) for name in
                                      ("world_model.pt", "actor.pt", "critic.pt", "effective-config.json")},
            "Wrong C source")
    if method == "D-pool":
        require(end["counts"]["physical_env_step"] == 64, "Wrong capture step count")
        return
    require((runner["max_iterations"], runner["save_interval"]) == (1000, 50), "Wrong D schedule")
    rows = records(run / "frozen-wm.jsonl")
    finite_metrics(rows)
    start, last = single(rows, "start"), single(rows, "end")
    require(start["sample_seed"] == seed and start["source_sha256"] == meta["source_sha256"]
            and start["pool_sha256"] == meta["pool_sha256"], "Wrong D identity")
    require(last["wm_before_sha256"] == last["wm_after_sha256"] == start["wm_sha256"], "WM changed")
    updates = [row for row in rows if row["event"] == "policy_update"]
    n = len(updates)
    require(0 < n == last["policy_updates"] <= 1000 and last["imagined_control_steps"] == n * 131072
            and last["training_physical_steps"] == 0 and (n == 1000 or last["stop_reason"] == "wall_cap"),
            "Wrong D budget")
    require(updates[-1]["graph_captures"] == 1 and updates[-1]["graph_replays"] >= 2, "D graph not replayed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("method", choices=("C", "D-pool", "D-PPO", "D-BPTT"))
    p.add_argument("seed", type=int, choices=(0, 1, 2))
    p.add_argument("motions")
    args = p.parse_args()
    endpoint = validate(args.run, args.method, args.seed, args.motions.split(","))
    if endpoint:
        print(endpoint)
