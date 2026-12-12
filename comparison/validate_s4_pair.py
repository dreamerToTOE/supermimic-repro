"""Rebuild one matched D grid from original models and published local CPU proofs."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from check_frozen_source import validate as verify_source
import score_saved as score
from validate_s1 import records, require, sha256
from validate_s2 import validate_pair, validate_run


def grid_rows(run, method, seed, scores, assets, runtime):
    grid = score.checkpoint_events(run)
    entries = score.checkpoint_entries(run)
    steps = {max(grid)}
    if method != "C":
        steps.update(k for k in grid if int(k[5:]) % 200 == 0)
    for step in sorted(steps):
        folders = [root / run.name / step for root in scores if (root / run.name / step / "evaluation-run.json").is_file()]
        require(len(folders) == 1, f"Missing or ambiguous score proof for {run.name}/{step}")
        path, = folders
        proof = json.loads((path / "evaluation-run.json").read_text())
        identity = {"runtime": runtime, "motion_assets": assets, "actor_sha256": entries[step]["actor.pt"],
                    "config_sha256": entries[step]["effective-config.json"]}
        require(proof["identity"] == identity and all(sha256(path / f) == proof["score_sha256"][f]
                                                      for f in score.SCORE_FILES), "Wrong score identity or hashes")
        require(math.isfinite(proof["external_wall_s"]) and proof["external_wall_s"] > 0, "No process timing")
        summary, clips = score.validate_score(path, identity, assets)
        prefix = {"run": run.name, "checkpoint": step, "train_seed": seed, **grid[step]}
        logs = (path / "eval.log").read_text(errors="replace").lower().splitlines()
        warnings = {key: sum(any(t in line for t in terms) for line in logs)
                    for key, terms in score.WARNING_TEXT.items()}
        point = {**prefix, "status": "PASS", "eval_clips": len(clips),
                 "actor_sha256": identity["actor_sha256"], "runner_config_sha256": identity["config_sha256"],
                 "complete": summary["completed"], "failed": summary["failed"],
                 "actual_control_steps": summary["total_control_steps"],
                 "reference_control_steps": summary["reference_control_steps"],
                 "normalized_return": summary["mean_clip_normalized_return"],
                 "eval_process_wall_s": proof["external_wall_s"], "score_attempt_utc": proof["attempt_utc"],
                 "evaluation_run_sha256": sha256(path / "evaluation-run.json"), **proof["score_sha256"], **warnings}
        yield point, [{**r, **prefix, "coverage": int(r["actual_control_steps"]) / int(r["expected_control_steps"])}
                      for r in clips]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=(0, 1, 2))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    seed, raw = args.seed, args.runs
    prefix = f"r1-s4-d{seed}" if seed else "r1-s2"
    source = raw / f"{prefix}-{'c-source' if seed else 'c'}-seed{seed}"
    pool = raw / (f"{prefix}-shared-seed{seed}.pt" if seed else "r1-s2-d-shared-seed0.pt")
    with tempfile.TemporaryDirectory() as temp:
        assets = score.motions("s2", Path(temp))
    runtime = score.environment()[2]
    motions = json.loads((source / "effective-config.json").read_text())["env_cfg"]["commands"]["motion"]["motion_file"]
    order = ("walk1_subject1", "run1_subject5", "sprint1_subject2")
    require([Path(m).stem for m in motions] == list(order), "Wrong source motions")
    endpoint = verify_source(source, "C", seed, motions)
    os.environ.update(R1_WM_CHECKPOINT=str(endpoint), R1_START_POOL=str(pool))
    metadata = json.loads(pool.with_suffix(".pt.json").read_text())
    require(metadata["motions"] == [{"file": m+".npz", "sha256": assets[m]["sha256"]} for m in order],
            "Start-pool motion identity or order differs")
    verify_source(raw / f"{prefix}-d-pool-seed{seed}", "D-pool", seed, motions)
    runs, points, clips, fixed = {}, [], [], []
    for method in ("C", "D-PPO", "D-BPTT"):
        run = source if method == "C" else raw / f"{prefix}-{method.lower()}-seed{seed}"
        if method != "C":
            verify_source(run, method, seed, motions)
        for point, motion_rows in grid_rows(run, method, seed, args.scores, assets, runtime):
            points.append(point)
            clips.extend(motion_rows)
        rows = [{k: str(v) for k, v in item.items()} for item in points]
        result = validate_run(run, method, rows, seed=seed, source_endpoint_only=True)
        runs[method] = result
        if method == "C":
            continue
        events = records(run / "frozen-wm.jsonl")
        updates = [e for e in events if e["event"] == "policy_update"]
        for n, event in enumerate(updates, start=1):
            require((event["policy_updates"], event["training_physical_steps"], event["imagined_control_steps"],
                     event["wm_optimizer_steps"], event["actor_optimizer_steps"], event["critic_optimizer_steps"])
                    == (n, 0, n * 131072, 0, n * (16 if method == "D-PPO" else 1),
                        n * (16 if method == "D-PPO" else 20)), "D update counts differ")
        for event in (e for e in events if e["event"] == "checkpoint"):
            n = event["policy_updates"]
            ckpt = run / "checkpoints" / f"step-{n:06d}"
            info = json.loads((ckpt / "frozen-source.json").read_text())
            require(info["sample_seed"] == seed and info["source_sha256"] == metadata["source_sha256"]
                    and info["pool_sha256"] == metadata["pool_sha256"] and info["policy_updates"] == n
                    and all(sha256(ckpt / k) == d for k, d in info["checkpoint_sha256"].items()),
                    "D checkpoint provenance mismatch")
            fixed.append({"run": run.name, "method": method, "train_seed": seed, **event})
        result["frozen_log_sha256"] = sha256(run / "frozen-wm.jsonl")
        result["index_sequence_sha256"] = hashlib.sha256("".join(result["indices"]).encode()).hexdigest()
        result["optimizer_steps"] = {k: v for k, v in updates[-1].items() if k.endswith("_optimizer_steps")}
    shared, source_hashes = validate_pair(runs, pool, seed)
    for result in runs.values():
        result.pop("indices", None)
    proof = {"status": "PASS", "seed": seed, "runtime": runtime, "source_sha256": source_hashes,
             "shared_indices_count": shared, "pool_sha256": metadata["pool_sha256"], "runs": runs,
             "physical_checkpoint_count": len(points), "physical_clip_count": len(clips)}
    args.out_dir.mkdir()
    score.publish_csv(args.out_dir, "eval-checkpoints.csv", points)
    score.publish_csv(args.out_dir, "eval-per-clip.csv", clips)
    score.publish_csv(args.out_dir, "fixed-observations.csv", fixed)
    score.write_json(args.out_dir / "validation.json", proof)
    print(f"PASS seed {seed}, {shared} matched updates, {len(points)} scores, {len(clips)} clips")


if __name__ == "__main__":
    main()
