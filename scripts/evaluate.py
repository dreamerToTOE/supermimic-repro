"""Headless physical evaluation of a local SuperMimic-GenCoord-G1 actor."""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import yaml
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp.commands import (
    MotionCommand,
    MotionCommandCfg,
    resolve_motion_file,
)
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.representations import extract_actor_goal
from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.viewers import SuperMimicViewerMixin
from supermimic.tasks.task_spec import build_actor_obs_td

TASK = "SuperMimic-GenCoord-G1"
FIELDS = (
    "checkpoint",
    "actor_sha256",
    "clip",
    "motion_sha256",
    "seed",
    "expected_control_steps",
    "actual_control_steps",
    "last_scored_reference_frame",
    "outcome",
    "failure_step",
    "failure_reason",
    "cumulative_reward",
    "max_cumulative_reward",
    "normalized_return",
    "rollout_seconds",
)


class EvalMotionCommand(MotionCommand):
    """One clip at a time, with the true terminal reference preserved."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        assert self.num_envs == 1
        self.boundaries = [0, *self.motion.motion_ends.cpu().tolist()]
        self.select_clip(0)

    def select_clip(self, index):
        self.first, end = self.boundaries[index : index + 2]
        self.last = end - 1

    def _resample_command(self, env_ids):
        if torch.any(self.command_counter[env_ids] != 0):
            raise RuntimeError("unexpected motion timer resample during evaluation")
        self.reset_to_frame(env_ids, self.first)

    def _update_command(self, env_ids=None):
        # reset() passes explicit IDs; step() uses None, even on a terminal step.
        if env_ids is None and not self._env.reset_buf[0].item():
            next_frame = torch.clamp(self.time_steps + 1, max=self.last)
            self.set_time_steps(slice(None), next_frame)
        self.update_relative_body_poses()


class EvalMotionCfg(MotionCommandCfg):
    def build(self, env):
        return EvalMotionCommand(self, env)


def evaluation_cfg(files, seed):
    cfg = load_env_cfg(TASK)
    training_limit = math.ceil(
        cfg.episode_length_s / (cfg.sim.mujoco.timestep * cfg.decimation)
    )
    cfg.seed = seed
    cfg.scene.num_envs = 1
    cfg.auto_reset = False
    cfg.episode_length_s = 1e9
    del cfg.terminations["time_out"]
    for group in cfg.observations.values():
        group.enable_corruption = False
    # Fixed startup values preserve the model's SimContext layout.
    cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
    cfg.events["base_com"].params["ranges"] = {axis: (0.0, 0.0) for axis in range(3)}
    cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    motion_cfg = EvalMotionCfg(**vars(cfg.commands["motion"]))
    motion_cfg.motion_file = [str(path) for path in files]
    motion_cfg.sampling_mode = "start"
    motion_cfg.pose_range = {}
    motion_cfg.velocity_range = {}
    motion_cfg.joint_position_range = (0.0, 0.0)
    cfg.commands["motion"] = motion_cfg
    return cfg, training_limit


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class PhysicalPolicy:
    # The official viewer's history implementation is independent of rendering.
    _advance_history = SuperMimicViewerMixin._advance_history

    def __init__(self, env, cfg, checkpoint, device):
        wm = build_world_model(cfg, RslRlVecEnvWrapper(env), device)
        self.representation = wm.representation
        self.sim_ctx = wm.sim_context.read(env)
        self.policy = build_actor(cfg, wm, device)
        self.policy.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True)
        )
        self.policy.eval()
        self.policy.set_slot_mix({"motion": 1.0})
        self.history = None

    def __call__(self, obs):
        state = self.representation.represent(obs["full_state"])
        proprio = self.representation.actor_obs_mode == "proprio"
        sensor = self.representation.compute_actor_sensor(
            state,
            self.sim_ctx,
            sim_actor_obs=obs["actor"] if proprio else None,
            noisy=False,
        )
        self.history = self._advance_history(self.history, sensor)
        goal = extract_actor_goal(obs["goal"])
        return self.policy(build_actor_obs_td({"motion": goal}, self.history))


@torch.inference_mode()
def run_clip(env, command, index, policy, max_step_reward):
    started = time.perf_counter()
    command.select_clip(index)
    obs, _ = env.reset()
    policy.history = None
    expected = command.last - command.first + 1
    if command.time_steps.item() != command.first:
        raise RuntimeError("reset did not preserve the first reference frame")
    rewards = []
    failures = []
    for step in range(1, expected + 1):
        action = policy(obs)
        if not torch.isfinite(action).all().item():
            raise RuntimeError(f"non-finite action at clip {index}, step {step}")
        obs, reward, terminated, truncated, _ = env.step(action)
        value = reward.item()
        if (
            not math.isfinite(value)
            or not torch.isfinite(obs["full_state"]).all().item()
        ):
            raise RuntimeError(f"non-finite simulation at clip {index}, step {step}")
        rewards.append(value)
        ended = bool(truncated.item())
        failed = bool(terminated.item())
        if ended != (step == expected):
            raise RuntimeError(f"motion_end disagreement at clip {index}, step {step}")
        want_frame = command.first + step - int(ended or failed)
        if (
            command.time_steps.item() != want_frame
            or command.command_counter.item() != 1
        ):
            raise RuntimeError(
                f"reference advanced or resampled incorrectly at clip {index}, step {step}"
            )
        if failed:
            manager = env.termination_manager
            failures = [
                name
                for name in manager.active_terms
                if not manager.get_term_cfg(name).time_out
                and manager.get_term(name).item()
            ]
            if not failures:
                raise RuntimeError("terminated without a tracking termination reason")
            break
    cumulative = math.fsum(rewards)
    maximum = expected * max_step_reward
    result = cumulative / maximum
    if result > 1.0 + 1e-6:
        raise RuntimeError(
            f"reward or step count outside its expected bound in clip {index}"
        )
    return {
        "expected_control_steps": expected,
        "actual_control_steps": step,
        "last_scored_reference_frame": step - 1,
        "outcome": "failed" if failures else "complete",
        "failure_step": step if failures else "",
        "failure_reason": "|".join(failures),
        "cumulative_reward": cumulative,
        "max_cumulative_reward": maximum,
        "normalized_return": result,
        "rollout_seconds": time.perf_counter() - started,
    }


@torch.inference_mode()
def boundary_probe(env, command, training_limit):
    """Exercise the real clock and final frame with reference-assisted physics."""
    lengths = [
        end - start for start, end in zip(command.boundaries, command.boundaries[1:])
    ]
    index = min(
        (i for i, n in enumerate(lengths) if n > training_limit + 1),
        key=lengths.__getitem__,
    )
    command.select_clip(index)
    env.reset()
    ids = torch.arange(env.num_envs, device=env.device)
    action_term = env.action_manager.get_term("joint_pos")

    def supported_step(frame):
        # This diagnostic resets qpos/qvel to the current reference before stepping.
        command.reset_to_frame(ids, frame)
        env.scene.write_data_to_sim(env_ids=ids)
        env.sim.forward()
        command.update_relative_body_poses()
        joints = command.robot_joint_pos[:, action_term.target_ids]
        action = (joints - action_term.offset) / action_term.scale
        _, reward, terminated, truncated, _ = env.step(action)
        assert not terminated.item(), "reference-assisted diagnostic failed tracking"
        assert torch.isfinite(reward).all().item()
        return bool(truncated.item())

    for step in range(training_limit + 1):
        if supported_step(command.first + step):
            raise RuntimeError("training timeout still applies")
    assert env.episode_length_buf.item() == training_limit + 1
    assert command.time_steps.item() == command.first + training_limit + 1
    # Jump to the last frame after the live timeout probe to test final-step ordering.
    if not supported_step(command.last):
        raise RuntimeError("missing final-frame motion_end")
    assert (
        command.time_steps.item() == command.last
        and command.command_counter.item() == 1
    )
    return {
        "mode": "reference-assisted boundary diagnostic only",
        "clip": command.motion.motion_names[index],
        "reference_frames": lengths[index],
        "training_limit_control_steps": training_limit,
        "consecutive_live_steps_without_timeout": training_limit + 1,
        "explicit_final_frame": command.last - command.first,
        "terminal_reference_frame_preserved": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--motion-file", required=True, help="An NPZ or quoted NPZ glob"
    )
    parser.add_argument("--expected-clips", required=True, type=int)
    parser.add_argument("--checkpoint", type=Path, help="Local actor.pt")
    parser.add_argument(
        "--runner-config", type=Path, help="JSON or YAML with runner_cfg"
    )
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boundary-probe", action="store_true")
    args = parser.parse_args()
    if not args.boundary_probe and not (args.checkpoint and args.runner_config):
        parser.error(
            "--checkpoint and --runner-config are required for actor evaluation"
        )
    started = time.perf_counter()
    files = [Path(path).resolve() for path in resolve_motion_file(args.motion_file)]
    names = [path.stem for path in files]
    if len(set(names)) != args.expected_clips or len(files) != args.expected_clips:
        raise ValueError(f"expected {args.expected_clips} distinct clips, got {names}")
    if not all(path.is_file() and path.suffix == ".npz" for path in files):
        raise ValueError("each motion must resolve to an existing .npz file")

    configure_torch_backends(allow_tf32=False, deterministic=True)
    if args.device == "cpu":
        torch.set_num_threads(1)
    cfg, training_limit = evaluation_cfg(files, args.seed)
    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        command = env.command_manager.get_term("motion")
        assert command.motion.motion_names == names
        assert math.isclose(command.motion.fps * env.step_dt, 1.0)
        robot = env.scene["robot"]
        pattern = cfg.events["foot_friction"].params["asset_cfg"].geom_names
        local_ids, foot_names = robot.find_geoms(pattern)
        foot_friction = env.sim.model.geom_friction[
            0, robot.indexing.geom_ids[local_ids], 0
        ]
        assert len(foot_names) == 14 and torch.all(foot_friction == 1.0).item()
        assert torch.count_nonzero(robot.data.encoder_bias).item() == 0
        load_seconds = time.perf_counter() - started
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if args.boundary_probe:
            result = boundary_probe(env, command, training_limit)
            destination = args.out_dir / "boundary-probe.json"
        else:
            result = evaluate(args, env, command, files, load_seconds)
            destination = args.out_dir / "eval-summary.json"
        result.update(
            {
                "device": args.device,
                "seed": args.seed,
                "wall_seconds": time.perf_counter() - started,
            }
        )
        with destination.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
            file.write("\n")
        print(json.dumps(result, indent=2), flush=True)
    finally:
        env.close()


def evaluate(args, env, command, files, load_seconds):
    checkpoint = args.checkpoint.resolve()
    runner_config = args.runner_config.resolve()
    runner = load_runner_cfg(yaml.safe_load(runner_config.read_text(encoding="utf-8")))
    check_representation_matches(TASK, runner.representation)
    checkpoint_started = time.perf_counter()
    policy = PhysicalPolicy(env, runner, checkpoint, args.device)
    checkpoint_seconds = time.perf_counter() - checkpoint_started
    actor_hash = sha256(checkpoint)
    # Each positive tracking term is bounded by 1 and penalties are nonpositive.
    reward_scale = env.step_dt if env.cfg.scale_rewards_by_dt else 1.0
    max_step_reward = (
        math.fsum(max(0.0, term.weight) for term in env.cfg.rewards.values())
        * reward_scale
    )
    assert math.isclose(max_step_reward, 0.1)

    rows = []
    with (args.out_dir / "eval.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for index, path in enumerate(files):
            row = run_clip(env, command, index, policy, max_step_reward)
            row.update(
                checkpoint=str(checkpoint),
                actor_sha256=actor_hash,
                clip=path.stem,
                motion_sha256=sha256(path),
                seed=args.seed,
            )
            rows.append(row)
            writer.writerow(row)
            file.flush()
            print(
                f"[eval] {index + 1}/{len(files)} {path.stem} {row['outcome']} "
                f"{row['actual_control_steps']}/{row['expected_control_steps']} "
                f"return={row['normalized_return']:.6f}",
                flush=True,
            )
    assert len({row["clip"] for row in rows}) == args.expected_clips
    return {
        "task": TASK,
        "checkpoint": str(checkpoint),
        "actor_sha256": actor_hash,
        "runner_config_sha256": sha256(runner_config),
        "actor_obs": runner.actor_obs,
        "history_length": runner.history_length,
        "clips_evaluated": len(rows),
        "clips_expected": args.expected_clips,
        "completed": sum(row["outcome"] == "complete" for row in rows),
        "failed": sum(row["outcome"] == "failed" for row in rows),
        "mean_clip_normalized_return": math.fsum(
            row["normalized_return"] for row in rows
        )
        / len(rows),
        "total_control_steps": sum(row["actual_control_steps"] for row in rows),
        "reference_control_steps": sum(row["expected_control_steps"] for row in rows),
        "max_step_reward": max_step_reward,
        "physics_dt": env.physics_dt,
        "control_dt": env.step_dt,
        "foot_tangential_friction": 1.0,
        "asset_load_seconds": load_seconds,
        "checkpoint_load_seconds": checkpoint_seconds,
        "rollout_seconds": math.fsum(row["rollout_seconds"] for row in rows),
    }


if __name__ == "__main__":
    main()
