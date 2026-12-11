"""CPU regression checks for the matched A environment and deployment actor."""

import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train import TrainConfig
from supermimic.scripts.train_utils import create_env, setup_device

from comparison.src import ppo_sim
from comparison.src.ppo_sim import PpoSimCfg, PpoSimRunner, integrated_full_state


ROOT = Path(__file__).resolve().parents[2]
TASK = "SuperMimic-GenCoord-G1"


@pytest.fixture(scope="module")
def motion_path():
    motion = Path(os.environ.get("R1_TEST_MOTION", ROOT / "data/npz/walk1_subject1.npz"))
    if not motion.is_file():
        pytest.skip("R1_TEST_MOTION must point to the converted walk1_subject1 NPZ")
    torch.set_num_threads(1)
    return motion


def make_env(motion_path, *, num_envs=3, auto_reset=True):
    cfg = TrainConfig.from_task(TASK).env
    cfg.seed = 0
    cfg.auto_reset = auto_reset
    cfg.commands["motion"].motion_file = str(motion_path)
    cfg.commands["motion"].sampling_mode = "external"
    return create_env(cfg, num_envs, "cpu")


def make_runner(env, out, emit=None):
    runner_cfg = SuperMimicRunnerCfg(
        actor_hidden_dims=(32,),
        critic_hidden_dims=(16,),
        max_iterations=8,
        save_interval=4,
        log_interval=1,
    )
    return PpoSimRunner(
        env, runner_cfg, TASK, device="cpu",
        ppo_cfg=PpoSimCfg(horizon=4, epochs=2, minibatches=2), out=out, emit=emit,
    )


def set_boundary_states(env, *, force_clip_end):
    raw_env = env.unwrapped
    raw_env.reset(seed=0)
    command = raw_env.command_manager.get_term("motion")
    command.reset_to_frame(torch.arange(env.num_envs), 100)
    if force_clip_end:
        command.reset_to_frame(torch.tensor([1]), int(command.motion.motion_ends[0]) - 1)
    raw_env.episode_length_buf[0] = env.max_episode_length - 1
    raw_env.scene.write_data_to_sim()
    raw_env.sim.forward()
    command.update_relative_body_poses()


@torch.no_grad()
def test_fixed_action_step_preserves_native_boundary_reset(motion_path, tmp_path):
    adapted = make_env(motion_path)
    reference = make_env(motion_path)
    try:
        runner = make_runner(adapted, tmp_path)
        actions = torch.linspace(-0.1, 0.1, 29).expand(3, -1).contiguous()
        for env in (adapted, reference):
            set_boundary_states(env, force_clip_end=True)

        runner.obs = adapted.get_observations()
        policy_inputs = runner.current_inputs()
        full_state = runner.obs["full_state"]
        native_actor = SimpleNamespace(
            cfg=runner.cfg,
            _representation=runner.representation,
            _active_task_specs=[spec for spec in runner.actor.task_specs if spec.name == "motion"],
            motion=runner.motion,
            _collection_history=lambda sensor: sensor.unsqueeze(1),
        )
        oracle = SuperMimicRunner._build_sim_obs_td(
            native_actor,
            runner.representation.represent(full_state),
            runner.representation.extract_aux_state(full_state),
            runner.obs["actor"],
            runner.motion_cmd.time_steps,
            runner.sim_context.read(adapted.unwrapped),
        )
        assert policy_inputs["history"].shape == (3, 1, 68)
        assert policy_inputs["goal_motion"].shape == (3, 640)
        assert policy_inputs["critic"].shape == (3, 771)
        for key in oracle.keys():
            torch.testing.assert_close(policy_inputs[key], oracle[key])
        torch.testing.assert_close(runner.policy_mean(policy_inputs), runner.actor(oracle))

        for index in range(3):
            torch.manual_seed(731)
            actual_obs, actual_reward, actual_done, _ = adapted.step(actions)
            torch.manual_seed(731)
            native_obs, native_reward, native_done, _ = reference.step(actions)

            torch.testing.assert_close(actual_obs, native_obs)
            torch.testing.assert_close(actual_reward, native_reward)
            assert torch.equal(actual_done, native_done)
            reference_motion = reference.unwrapped.command_manager.get_term("motion")
            torch.testing.assert_close(runner.motion_cmd.time_steps, reference_motion.time_steps)
            actual_terms = adapted.unwrapped.termination_manager
            native_terms = reference.unwrapped.termination_manager
            for term in native_terms.active_terms:
                assert torch.equal(actual_terms.get_term(term), native_terms.get_term(term))
            if index == 0:
                assert actual_terms.get_term("time_out").tolist() == [True, False, False]
                assert actual_terms.get_term("motion_end").tolist() == [False, True, False]

        assert adapted.num_actions == 29
        assert adapted.unwrapped.physics_dt == pytest.approx(0.005)
        assert adapted.unwrapped.step_dt == pytest.approx(0.020)
    finally:
        adapted.close()
        reference.close()


@torch.no_grad()
def test_timeout_inputs_use_true_post_action_state_before_reset(motion_path, tmp_path):
    adapted = make_env(motion_path)
    manual = make_env(motion_path, auto_reset=False)
    try:
        runner = make_runner(adapted, tmp_path)
        for env in (adapted, manual):
            set_boundary_states(env, force_clip_end=False)

        ids = torch.tensor([0])
        original = runner._pre_reset_recorder
        captured = []

        def capture_pre_reset(env_ids):
            original(env_ids)
            captured.append(integrated_full_state(adapted.unwrapped, ids))

        runner._pre_reset_recorder = capture_pre_reset
        actions = torch.linspace(-0.1, 0.1, 29).expand(3, -1).contiguous()
        reset_observations, actual_reward, actual_done, _ = adapted.step(actions)
        terminal_observations, true_reward, true_done, _ = manual.step(actions)
        assert captured and runner._timeout_input is not None
        timeout_ids, actual_input = runner._timeout_input
        assert timeout_ids.tolist() == [0]
        assert actual_done.tolist() == true_done.tolist() == [1, 0, 0]
        torch.testing.assert_close(actual_reward, true_reward)
        torch.testing.assert_close(captured[0], terminal_observations["full_state"][ids], atol=1e-5, rtol=1e-5)
        terminal_frames = manual.unwrapped.command_manager.get_term("motion").time_steps[ids]
        torch.testing.assert_close(terminal_frames, torch.tensor([101]))
        context = runner.sim_context.read(adapted.unwrapped)[ids]
        target_input = runner.policy_inputs(terminal_observations["full_state"][ids], terminal_frames, context)
        torch.testing.assert_close(actual_input, target_input["critic"], atol=1e-5, rtol=1e-5)
        assert not torch.allclose(reset_observations["full_state"][ids], terminal_observations["full_state"][ids])
    finally:
        adapted.close()
        manual.close()


def test_updates_checkpoints_and_independent_cpu_evaluator(motion_path, tmp_path):
    assert setup_device("cpu") == "cpu"
    env = make_env(motion_path, num_envs=2)
    events = []
    runner = make_runner(env, tmp_path, emit=lambda name, **fields: events.append((name, fields)))
    baseline = {name: value.clone() for name, value in runner.actor.named_parameters()}
    runner.run()

    assert runner.updates == 2
    assert runner.optimizer_steps == 8
    assert runner.physical_steps == 16
    assert any(not torch.equal(baseline[name], value) for name, value in runner.actor.named_parameters())
    updates = [fields for name, fields in events if name == "ppo_update_end"]
    assert [fields["physical_steps"] for fields in updates] == [8, 16]
    assert updates[0]["metrics"]["initial_ratio_max_abs_error"] <= 1e-6
    assert updates[0]["metrics"]["first_minibatch_ratio_max_abs_error"] <= 1e-5
    assert all(0 < row["metrics"]["gradient_l2"] and math.isfinite(row["metrics"]["loss"]) for row in updates)
    assert all(row["wm_optimizer_steps"] == row["imagined_steps"] == 0 for row in updates)

    checkpoints = sorted((tmp_path / "checkpoints").iterdir())
    assert [path.name for path in checkpoints] == ["step-000000", "step-000004", "step-000008"]
    states = [torch.load(path / "ppo-state.pt", map_location="cpu", weights_only=True) for path in checkpoints]
    assert [state["physical_steps"] for state in states] == [0, 8, 16]
    assert all(torch.isfinite(tensor).all() for tensor in runner.actor.state_dict().values())
    initial_critic, final_critic = [
        torch.load(path / "critic.pt", map_location="cpu", weights_only=True)
        for path in (checkpoints[0], checkpoints[-1])
    ]
    assert any(not torch.equal(value, final_critic[name]) for name, value in initial_critic.items())

    endpoint = checkpoints[-1]
    effective_config = json.loads((endpoint / "effective-config.json").read_text())
    assert effective_config["cuda_float32_matmul_precision"] == "tf32"
    evaluation = tmp_path / "evaluation"
    completed = subprocess.run(
        [
            sys.executable, str(ROOT / "scripts/evaluate.py"), "--device", "cpu",
            "--motion-file", str(motion_path), "--expected-clips", "1",
            "--checkpoint", str(endpoint / "actor.pt"),
            "--runner-config", str(endpoint / "effective-config.json"),
            "--out-dir", str(evaluation),
        ],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
        text=True, capture_output=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = json.loads((evaluation / "eval-summary.json").read_text())
    assert result["device"] == "cpu"
    assert result["seed"] == 0
    assert result["clips_evaluated"] == 1
    assert result["total_control_steps"] > 0
    assert math.isfinite(result["mean_clip_normalized_return"])


def test_wall_cap_at_completed_update_deduplicates_step_and_wall_saves(
    motion_path, tmp_path, monkeypatch
):
    env = make_env(motion_path, num_envs=2)
    events = []
    runner = make_runner(env, tmp_path, emit=lambda name, **fields: events.append((name, fields)))
    runner.ppo_cfg = replace(runner.ppo_cfg, save_wall_interval_s=5.0)
    runner.record_checkpoint_boundaries = True
    runner.max_train_seconds = 10.0
    runner.started = 0.0
    now = 0.0
    real_update = runner.update

    def update(rollout):
        nonlocal now
        result = real_update(rollout)
        now += 10.5
        return result

    monkeypatch.setattr(ppo_sim, "time", SimpleNamespace(perf_counter=lambda: now))
    monkeypatch.setattr(runner, "update", update)
    runner.run()

    checkpoints = [fields for name, fields in events if name == "checkpoint_boundary"]
    assert [point["physical_steps"] for point in checkpoints] == [0, 8]
    assert checkpoints[0]["triggers"] == ["initial"]
    assert set(checkpoints[1]["triggers"]) == {"step_interval", "wall_interval", "wall_limit"}
    assert checkpoints[1]["step_target_physical_steps"] == 8
    assert checkpoints[1]["wall_targets_s"] == [5.0, 10.0]
    assert checkpoints[1]["boundary_elapsed_s"] == 10.5
    assert checkpoints[1]["policy_updates"] == 1
    assert [path.name for path in sorted((tmp_path / "checkpoints").iterdir())] == [
        "step-000000", "step-000004",
    ]
