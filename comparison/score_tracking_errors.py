"""Replay a frozen CPU score with read-only joint, pelvis, and body diagnostics.

Typical entry using the locked Python and a previous score_saved.py result:
  python -I comparison/score_tracking_errors.py --checkpoint RUN/checkpoints/step-NNNNNN
      --baseline-dir SCORES/RUN/step-NNNNNN --out-dir DIAGNOSTICS

With --wait-for-baseline-s, measure all 40 locked motions in parallel with
the primary process, then verify its published proof before comparing. The original
score files stay intact. Add --trace to save compressed per-step diagnostics.
"""

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
EVAL_SHA256 = "2832cae79ca01e08c0e3508875f3b23601f07a2115a38829a5dd66548f5c20ad"
EXACT_FIELDS = (
    "actor_sha256", "motion_sha256", "seed", "expected_control_steps", "actual_control_steps",
    "last_scored_reference_frame", "outcome", "failure_step", "failure_reason",
    "cumulative_reward", "max_cumulative_reward", "normalized_return",
)
MEASUREMENTS = (
    "root_position_error_m", "root_rotation_error_rad", "pelvis_height_error_m",
    "joint_angle_rms_rad", "global_body_mpjpe_m", "aligned_body_mpjpe_m",
)
TIMING = {
    "scored_frame": "Reference t used by the action, reward and termination. Index starts at zero per clip.",
    "scored_state": "Read at termination compute after four physics substeps and before the native forward refresh. Joint qpos is integrated; derived link kinematics lag one 5 ms substep.",
    "returned_frame": "Reference command returned by the unchanged environment step. It advances to t+1 unless the clip completes or fails.",
    "returned_pelvis_height_error_vs_scored_frame_m": "Refreshed physical pelvis z at return minus the same scored reference t pelvis z.",
    "joint_angle_rms_rad": "RMS of direct qpos angle differences across the 29 bounded G1 joints, following the R0 diagnostics.",
    "global_body_mpjpe_m": "Mean Euclidean world position error over the task's 14 corresponding body links.",
    "aligned_body_mpjpe_m": "Mean Euclidean body position error using the native yaw/xy-aligned target cache. Reference pelvis height is retained.",
    "pelvis_height_error_m": "Signed actual minus reference pelvis z. Absolute aggregates are reported separately.",
    "coverage": "Error aggregates describe executed steps, including the last scored step. They do not fill the unexecuted tail of a failed clip.",
}


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class Measurement:
    """Read the native scoring state and return the unmodified environment results."""

    def __init__(self, env, command):
        self.env, self.command = env, command
        self.termination_manager = env.termination_manager
        self.base_compute = self.termination_manager.compute
        self.rows = []

    def reset(self):
        return self.env.reset()

    def score_snapshot(self):
        import torch
        from mjlab.utils.lab_api.math import quat_error_magnitude

        result = self.base_compute()
        cmd = self.command
        root = cmd.robot_anchor_pos_w[0] - cmd.anchor_pos_w[0]
        joints = cmd.robot_joint_pos[0] - cmd.joint_pos[0]
        body = cmd.robot_body_pos_w[0]
        values = (
            root.norm(),
            quat_error_magnitude(cmd.robot_anchor_quat_w, cmd.anchor_quat_w)[0],
            root[2],
            joints.square().mean().sqrt(),
            (body - cmd.body_pos_w[0]).norm(dim=-1).mean(),
            (body - cmd.body_pos_relative_w[0]).norm(dim=-1).mean(),
        )
        metrics = dict(zip(MEASUREMENTS, torch.stack(values).tolist(), strict=True))
        self.rows.append({
            "control_step": len(self.rows) + 1,
            "scored_frame": int(cmd.time_steps.item()) - int(cmd.first),
            "reference_pelvis_z_m": cmd.anchor_pos_w[0, 2].item(),
            **metrics,
        })
        return result

    def step(self, action):
        result = self.env.step(action)
        row = self.rows[-1]
        row["returned_frame"] = int(self.command.time_steps.item()) - int(self.command.first)
        row["returned_pelvis_height_error_vs_scored_frame_m"] = (
            self.command.robot_anchor_pos_w[0, 2].item() - row["reference_pelvis_z_m"]
        )
        row["reward"] = result[1].item()
        return result

    def trace(self, run_clip, index, policy, max_step_reward):
        self.termination_manager.compute = self.score_snapshot
        try:
            result = run_clip(self, self.command, index, policy, max_step_reward)
        finally:
            self.termination_manager.compute = self.base_compute
        nsteps = result["actual_control_steps"]
        if len(self.rows) != nsteps or math.fsum(row["reward"] for row in self.rows) != result["cumulative_reward"]:
            raise ValueError("Motion-error trace length or reward does not match the frozen score")
        for step, row in enumerate(self.rows):
            if row["scored_frame"] != step or row["returned_frame"] != min(step + 1, nsteps - 1):
                raise ValueError(f"Reference time alignment failed at scored frame {step}")
        return result


def summarize(rows):
    result = {}
    for name in MEASUREMENTS:
        values = [row[name] for row in rows]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite physical motion error in {name}")
        result[f"mean_{name}"] = math.fsum(values) / len(values)
        result[f"max_abs_{name}"] = max(map(abs, values))
        result[f"last_{name}"] = values[-1]
        if name == "pelvis_height_error_m":
            result[f"mean_abs_{name}"] = math.fsum(map(abs, values)) / len(values)
    return result


def baseline(summary_file, csv_file, actor_hash, config_hash):
    summary = json.loads(summary_file.read_text())
    original = read_csv(csv_file)
    by_name = {row["clip"]: row for row in original}
    if (
        summary["device"] != "cpu" or summary["seed"] != 0 or summary["task"] != "SuperMimic-GenCoord-G1"
        or not len(original) == len(by_name) == summary["clips_evaluated"] == summary["clips_expected"]
        or not by_name or summary["actor_sha256"] != actor_hash or summary["runner_config_sha256"] != config_hash
        or any(row["actor_sha256"] != actor_hash or row["seed"] != "0" for row in original)
    ):
        raise ValueError("The input checkpoint or baseline does not match frozen CPU scoring")
    return by_name


def published_baseline(directory, wait_s, actor_hash, config_hash, manifest, output):
    # score_saved publishes the entire score directory atomically after verification.
    proof_path = directory / "evaluation-run.json"
    start = time.monotonic()
    while not proof_path.is_file():
        if time.monotonic() - start >= wait_s:
            raise TimeoutError("Primary score not published within the allowed wait")
        time.sleep(1)
    sys.path.insert(0, str(ROOT / "comparison"))
    import score_saved as scores

    proof = json.loads(proof_path.read_text())
    with tempfile.TemporaryDirectory(prefix="verify-tracking-inputs-") as tmp:
        assets = scores.motions("all", Path(tmp))
    identity = {"actor_sha256": actor_hash, "config_sha256": config_hash,
                "motion_assets": assets, "runtime": scores.environment()[2]}
    if (proof["identity"] != identity or list(assets) != sorted(manifest)
            or {name: sha256(directory / name) for name in scores.SCORE_FILES} != proof["score_sha256"]):
        raise ValueError("Primary score proof or hashes disagree with the diagnostic inputs")
    scores.validate_score(directory, identity, assets)
    scores.validate_score(output, identity, assets)
    return sha256(proof_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Directory with original Actor and configuration")
    parser.add_argument("--baseline-dir", type=Path, required=True, help="Existing frozen eval.csv and eval-summary.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for diagnostic outputs")
    parser.add_argument("--trace", action="store_true", help="Also save a compressed step trace for each clip")
    parser.add_argument("--wait-for-baseline-s", type=int, default=0,
                        help="Measure all 40 clips independently, then wait up to this many seconds for score_saved")
    args = parser.parse_args()

    original_evaluator = ROOT / "scripts/evaluate.py"
    if sha256(original_evaluator) != EVAL_SHA256:
        raise ValueError("The original evaluator source differs from the frozen R0 evaluator")
    summary_file = args.baseline_dir / "eval-summary.json"
    csv_file = args.baseline_dir / "eval.csv"
    actor = args.checkpoint.resolve() / "actor.pt"
    config = actor.with_name("effective-config.json")
    actor_hash = sha256(actor)
    config_hash = sha256(config)
    if args.wait_for_baseline_s < 0:
        parser.error("--wait-for-baseline-s must be nonnegative")
    overlapping = args.wait_for_baseline_s > 0
    manifest = {row["clip"]: row for row in read_csv(ROOT / "data-manifest.csv")}
    if overlapping:
        if len(manifest) != 40 or sha256(ROOT / "data-manifest.csv") != "74eb49166d24907e831b35835cbf5e36c71d3ab0da96b8a98e4dadfae6b0b609":
            raise ValueError("Overlapping diagnostics require the locked 40-motion manifest")
        clips = sorted(manifest)
    else:
        by_name = baseline(summary_file, csv_file, actor_hash, config_hash)
        clips = list(by_name)
    output = args.out_dir.resolve()

    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    source_root = (ROOT / "upstream/supermimic").resolve().parents[1]
    os.environ["WARP_CACHE_PATH"] = str(source_root / ".cache/warp")
    spec = importlib.util.spec_from_file_location("r1_frozen_evaluate", original_evaluator)
    evaluator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = evaluator
    spec.loader.exec_module(evaluator)
    run_clip = evaluator.run_clip
    metrics = {}

    def observed_run_clip(env, command, index, policy, max_step_reward):
        if not (
            str(env.device) == "cpu" and env.num_envs == 1 and not env.cfg.auto_reset
            and env.sim.wp_data.naconmax == env.cfg.sim.nconmax == 35
            and command.robot_body_pos_w.shape[1] == 14 and command.robot_joint_pos.shape[1] == 29
            and math.isclose(env.step_dt, 0.02) and math.isclose(env.physics_dt, 0.005)
        ):
            raise ValueError("Unexpected CPU physical measurement configuration")
        measurement = Measurement(env, command)
        row = measurement.trace(run_clip, index, policy, max_step_reward)
        clip = command.motion.motion_names[index]
        metrics[clip] = summarize(measurement.rows)
        if args.trace:
            trace = output / f"{clip}.csv.gz"
            with gzip.open(trace, "xt", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, measurement.rows[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(measurement.rows)
            metrics[clip]["trace_sha256"] = sha256(trace)
        return row

    evaluator.run_clip = observed_run_clip
    with tempfile.TemporaryDirectory(prefix="r1-tracking-motions-") as directory:
        stage = Path(directory)
        for clip in clips:
            motion = manifest[clip]
            path = (ROOT / motion["npz_path"]).resolve(strict=True)
            if path.name != f"{clip}.npz" or sha256(path) != motion["npz_sha256"] or (
                not overlapping and by_name[clip]["motion_sha256"] != motion["npz_sha256"]
            ):
                raise ValueError(f"Motion does not match the locked manifest and baseline for {clip}")
            (stage / path.name).symlink_to(path)
        output.mkdir(parents=True, exist_ok=False)
        sys.argv = [
            str(original_evaluator), "--device", "cpu", "--seed", "0", "--checkpoint", str(actor),
            "--runner-config", str(config), "--out-dir", str(output),
            "--motion-file", str(stage / "*.npz"), "--expected-clips", str(len(clips)),
        ]
        evaluator.main()

    if overlapping:
        proof_hash = published_baseline(args.baseline_dir, args.wait_for_baseline_s, actor_hash,
                                        config_hash, manifest, output)
        by_name = baseline(summary_file, csv_file, actor_hash, config_hash)
        if list(by_name) != clips or sha256(actor) != actor_hash or sha256(config) != config_hash:
            raise ValueError("Checkpoint or clip order changed during the diagnostic")

    records = []
    for observed in read_csv(output / "eval.csv"):
        clip = observed["clip"]
        changed = [key for key in EXACT_FIELDS if observed[key] != by_name[clip][key]]
        records.append({
            "clip": clip,
            **{key: observed[key] for key in EXACT_FIELDS},
            "frozen_score_exact": not changed,
            "different_score_fields": "|".join(changed),
            **metrics[clip],
        })
    if len(records) != len(by_name) or len(metrics) != len(by_name):
        raise ValueError("The wrapper did not measure the complete baseline action set")
    write_csv(output / "tracking-errors.csv", records)
    exact = sum(row["frozen_score_exact"] for row in records)
    proof = {
        "status": "PASS" if exact == len(records) else "MISMATCH",
        "clips": len(records), "exact_frozen_scores": exact, "actor_sha256": actor_hash,
        "runner_config_sha256": config_hash, "evaluator_sha256": EVAL_SHA256,
        "measurement_source_sha256": sha256(Path(__file__)),
        "baseline_eval_csv_sha256": sha256(csv_file), "baseline_eval_summary_sha256": sha256(summary_file),
        "device": "cpu", "seed": 0, "candidate_capacity": 35, "scoring_dt_s": 0.02,
        "measurement": TIMING,
    }
    if overlapping:
        proof["baseline_proof_sha256"] = proof_hash
        proof["measurement_schedule"] = "independent_full_manifest_then_verify_primary"
    with (output / "tracking-summary.json").open("x", encoding="utf-8") as stream:
        json.dump(proof, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(proof, indent=2), flush=True)
    return int(exact != len(records))


if __name__ == "__main__":
    raise SystemExit(main())
