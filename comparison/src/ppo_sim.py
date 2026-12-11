"""R1 A: on-policy PPO with the unmodified GenCoord G1 physical step."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from mjlab.utils.lab_api.math import quat_apply
from tensordict import TensorDict

from supermimic.models import build_mlp
from supermimic.representations import create_representation
from supermimic.runners.reset_sampling import ReturnSampler
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor
from supermimic.sim_context import SimContext
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.helpers import unpack_obs_dims

from .ppo import actor_mean, gae, normal_logprob, normalize_advantages, ppo_loss, sample_action


@dataclass(frozen=True)
class PpoSimCfg:
    horizon: int = 32
    epochs: int = 4
    minibatches: int = 4
    clip_range: float = 0.2
    init_std: float = 0.5
    entropy_coef: float = 0.0
    value_coef: float = 0.5
    lr: float = 2e-4
    gamma: float = 0.99
    lam: float = 0.95
    max_grad_norm: float = 1.0
    compile_ppo: bool = True
    save_wall_interval_s: float = 1200.0


def integrated_full_state(env, env_ids: torch.Tensor) -> torch.Tensor:
    """Read the post-integration GenCoord state before native auto-reset overwrites it.

    At the recorder's pre-reset hook, cached MuJoCo body kinematics lag one
    substep. The floating pelvis free joint stores world position/orientation
    and world linear velocity, but its angular velocity is body-local.
    Reading qpos/qvel avoids an extra forward pass or a disturbance to reset.
    """
    robot = env.scene["robot"]
    index = robot.indexing
    rows = env_ids[:, None]
    pos = env.sim.data.qpos[rows, index.free_joint_q_adr]
    vel = env.sim.data.qvel[rows, index.free_joint_v_adr]
    orientation = pos[:, 3:7]
    return torch.cat(
        [
            pos[:, :3] - env.scene.env_origins[env_ids],
            orientation,
            robot.data.joint_pos[env_ids],
            vel[:, :3],
            quat_apply(orientation, vel[:, 3:]),
            robot.data.joint_vel[env_ids],
        ],
        dim=-1,
    )


class PpoSimRunner:
    def __init__(
        self,
        env,
        cfg: SuperMimicRunnerCfg,
        task_id: str,
        registry_name: str | None = None,
        device: str = "cuda:0",
        *,
        ppo_cfg: PpoSimCfg | None = None,
        emit: Callable | None = None,
        out: Path | None = None,
        max_train_seconds: float | None = None,
        started_at: float | None = None,
        record_checkpoint_boundaries: bool = False,
    ):
        self.started = time.perf_counter() if started_at is None else started_at
        self.env = env
        self.raw_env = env.unwrapped
        self.cfg = cfg
        self.ppo_cfg = ppo_cfg or PpoSimCfg()
        self.task_id = task_id
        self.device = torch.device(device)
        self.emit = emit or (lambda _event, **_fields: None)
        self.out = Path(out or os.environ["R0_RUN"])
        self.max_train_seconds = max_train_seconds
        self.record_checkpoint_boundaries = record_checkpoint_boundaries
        if registry_name is not None:
            raise ValueError("PPO-Sim requires the fixed local motion input")
        self._validate_config()

        obs, _ = env.reset()
        full_state_dim, num_goals = unpack_obs_dims(obs)
        robot = self.raw_env.scene["robot"]
        self.representation = create_representation(
            cfg.representation,
            full_state_dim,
            env.num_actions,
            self.raw_env.step_dt,
            env.cfg.decimation,
            robot.data.default_joint_pos[0].to(self.device),
            actor_obs_mode=cfg.actor_obs,
        ).to(self.device)
        self.sim_context = SimContext.from_env(self.raw_env)
        self.representation.bind(self.raw_env, self.sim_context)
        self.motion_cmd = self.raw_env.command_manager.get_term("motion")
        self.motion = self.motion_cmd.motion
        # The actor factory reads dimensions, not dynamics, from this descriptor.
        self.actor = build_actor(
            cfg,
            SimpleNamespace(
                representation=self.representation,
                num_goals=num_goals,
                num_actions=env.num_actions,
            ),
            str(self.device),
        )
        self.critic = build_mlp(
            self.representation.rep_state_dim + num_goals + self.sim_context.output_dim,
            cfg.critic_hidden_dims,
            output_dim=1,
        ).to(self.device)
        self.log_std = torch.nn.Parameter(
            torch.full((env.num_actions,), math.log(self.ppo_cfg.init_std), device=self.device)
        )
        self.parameters = [*self.actor.parameters(), *self.critic.parameters(), self.log_std]
        self.optimizer = torch.optim.Adam(
            self.parameters, lr=self.ppo_cfg.lr, fused=self.device.type == "cuda"
        )
        self.compile_ppo = self.device.type == "cuda" and self.ppo_cfg.compile_ppo
        self.actor_forward = torch.compile(self.actor) if self.compile_ppo else self.actor
        self.critic_forward = torch.compile(self.critic) if self.compile_ppo else self.critic

        expected_mode = "external" if cfg.sampling_mode == "return" else cfg.sampling_mode
        if self.motion_cmd.cfg.sampling_mode != expected_mode:
            raise ValueError(f"PPO-Sim requires motion sampling mode {expected_mode!r}")
        self.sampler = None
        if cfg.sampling_mode == "return":
            reward_scale = self.raw_env.step_dt if env.cfg.scale_rewards_by_dt else 1.0
            self.sampler = ReturnSampler(
                cfg.return_sampler,
                self.motion_cmd.bin_count,
                self.motion.time_step_total,
                env.num_envs,
                reward_scale * sum(term.weight for term in env.cfg.rewards.values() if term.weight > 0),
                str(self.device),
            )

        self._timeout_input: tuple[torch.Tensor, torch.Tensor] | None = None
        self._pre_reset_recorder = self.raw_env.recorder_manager.record_pre_reset
        self.raw_env.recorder_manager.record_pre_reset = self._record_pre_reset

        self.outer_steps = 0
        self.updates = 0
        self.optimizer_steps = 0
        self.obs = obs

    def _validate_config(self) -> None:
        cfg = self.ppo_cfg
        if (
            self.task_id != "SuperMimic-GenCoord-G1"
            or self.cfg.representation != "gencoord"
            or self.cfg.actor_obs != "rep_state"
            or self.cfg.history_length != 1
            or self.env.num_actions != 29
            or self.cfg.slot_mix.get("motion") != 1.0
            or any(fraction for task, fraction in self.cfg.slot_mix.items() if task != "motion")
            or not self.env.cfg.auto_reset
            or self.env.cfg.is_finite_horizon
        ):
            raise ValueError("PPO-Sim requires the locked GenCoord G1 motion task with native auto-reset")
        if (
            min(cfg.horizon, cfg.epochs, cfg.minibatches, self.cfg.save_interval, self.cfg.log_interval) < 1
            or self.cfg.max_iterations < cfg.horizon
            or self.env.num_envs * cfg.horizon % cfg.minibatches
            or not all(math.isfinite(value) for value in (
                cfg.clip_range, cfg.init_std, cfg.entropy_coef, cfg.value_coef,
                cfg.lr, cfg.gamma, cfg.lam, cfg.max_grad_norm, cfg.save_wall_interval_s,
            ))
            or not 0 < cfg.clip_range < 1
            or not 0 < cfg.gamma < 1
            or not 0 <= cfg.lam <= 1
            or min(cfg.init_std, cfg.lr, cfg.max_grad_norm) <= 0
            or min(cfg.entropy_coef, cfg.value_coef, cfg.save_wall_interval_s) < 0
            or self.max_train_seconds is not None
            and (not math.isfinite(self.max_train_seconds) or self.max_train_seconds <= 0)
        ):
            raise ValueError("Invalid PPO schedule, optimizer, or rollout/minibatch configuration")

    def policy_inputs(
        self, full_state: torch.Tensor, motion_times: torch.Tensor, context: torch.Tensor
    ) -> TensorDict:
        rep_state = self.representation.represent(full_state)
        aux_state = self.representation.extract_aux_state(full_state)
        wm_goal, actor_goal = self.representation.compute_wm_goal(
            self.motion, motion_times, aux_state
        )
        critic = torch.cat([rep_state, wm_goal, context], dim=-1)
        return build_actor_obs_td({"motion": actor_goal}, rep_state.unsqueeze(1), critic)

    def current_inputs(self) -> TensorDict:
        return self.policy_inputs(
            self.obs["full_state"],
            self.motion_cmd.time_steps,
            self.sim_context.read(self.raw_env),
        )

    def policy_mean(self, inputs: TensorDict) -> torch.Tensor:
        return actor_mean(self.actor_forward, inputs.select("history", "goal_motion"))

    def _record_pre_reset(self, env_ids: torch.Tensor) -> None:
        self._pre_reset_recorder(env_ids)
        end = self.raw_env.termination_manager.get_term("motion_end")
        eligible = self.raw_env.reset_time_outs & ~self.raw_env.reset_terminated & ~end
        timeout_ids = env_ids[eligible[env_ids]]
        if timeout_ids.numel():
            terminal = self.policy_inputs(
                integrated_full_state(self.raw_env, timeout_ids),
                self.motion_cmd.time_steps[timeout_ids] + 1,
                self.sim_context.read(self.raw_env)[timeout_ids],
            )
            self._timeout_input = timeout_ids, terminal["critic"]

    @torch.no_grad()
    def collect(self) -> TensorDict:
        cfg = self.ppo_cfg
        collected = []
        timeout_inputs = []
        for index in range(cfg.horizon):
            policy_input = self.current_inputs()
            raw_action, old_logprob = sample_action(self.policy_mean(policy_input), self.log_std)
            value = self.critic_forward(policy_input["critic"]).squeeze(-1)
            frames = self.motion_cmd.time_steps.clone()
            self._timeout_input = None
            self.obs, reward, _done, _extras = self.env.step(raw_action)
            manager = self.raw_env.termination_manager
            failure = manager.terminated
            timeout = manager.time_outs
            clip_end = manager.get_term("motion_end")
            # Clip end completes the finite tracking task. Only pure time limits
            # bootstrap the reached state. A true failure takes precedence for GAE.
            terminated = failure | clip_end
            truncated = timeout & ~terminated
            if self._timeout_input is not None:
                ids, critic_input = self._timeout_input
                timeout_inputs.append((index, ids, critic_input))
            if self.sampler is not None:
                # Preserve the original sampler's timeout precedence independently
                # of the PPO value target convention.
                weights = self.sampler.record(
                    frames, reward, failure & ~timeout, clip_end, timeout & ~clip_end
                )
                if weights is not None:
                    self.motion_cmd.set_sampling_distribution(weights)
            collected.append(
                TensorDict(
                    {
                        **dict(policy_input.items()),
                        "action": raw_action,
                        "old_logprob": old_logprob,
                        "value": value,
                        "reward": reward.clone(),
                        "terminated": terminated,
                        "truncated": truncated,
                        "failure": failure.clone(),
                        "clip_end": clip_end.clone(),
                    },
                    batch_size=[self.env.num_envs],
                )
            )
            self.outer_steps += 1

        rollout = torch.stack(collected)
        last_inputs = self.current_inputs()
        last_values = self.critic_forward(last_inputs["critic"]).squeeze(-1)
        next_values = torch.cat([rollout["value"][1:], last_values.unsqueeze(0)])
        if timeout_inputs:
            time_indices = torch.cat([torch.full_like(ids, index) for index, ids, _ in timeout_inputs])
            env_indices = torch.cat([ids for _, ids, _ in timeout_inputs])
            critic_inputs = torch.cat([inputs for _, _, inputs in timeout_inputs])
            # Timeout batch size varies while the main training shapes are fixed.
            next_values[time_indices, env_indices] = self.critic(critic_inputs).squeeze(-1)
        rollout["next_value"] = torch.where(rollout["terminated"], 0.0, next_values)
        return rollout.detach()

    def update(self, rollout: TensorDict) -> dict[str, float]:
        cfg = self.ppo_cfg
        value, reward = rollout["value"], rollout["reward"]
        terminated, truncated = rollout["terminated"], rollout["truncated"]
        adv, returns = gae(
            reward, value, rollout["next_value"], ~terminated, ~(terminated | truncated),
            gamma=cfg.gamma, lam=cfg.lam,
        )
        rollout["advantage"] = normalize_advantages(adv)
        rollout["return"] = returns
        samples = rollout.flatten(0, 1)

        # Check the same saved actions under the as-yet unchanged behavior policy.
        # Use rollout batch shapes so this also verifies normalizer/precision parity.
        ratio_error = None
        if self.updates == 0:
            with torch.no_grad():
                ratios = [
                    (
                        normal_logprob(self.policy_mean(batch), self.log_std, batch["action"])
                        - batch["old_logprob"]
                    ).exp()
                    for batch in rollout.unbind(0)
                ]
                ratio_error = float((torch.stack(ratios) - 1).abs().max())
            if not math.isfinite(ratio_error) or ratio_error > 1e-3:
                raise RuntimeError(f"PPO behavior likelihood changed before the first update: {ratio_error}")
        sums = []
        first_minibatch_error = None
        metric_names = ("loss", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")
        for _ in range(cfg.epochs):
            shuffle = torch.randperm(samples.shape[0], device=self.device)
            for ids in shuffle.chunk(cfg.minibatches):
                batch = samples[ids]
                self.optimizer.zero_grad(set_to_none=True)
                metrics = ppo_loss(
                    self.policy_mean(batch),
                    self.log_std,
                    batch["action"],
                    batch["old_logprob"],
                    batch["advantage"],
                    self.critic_forward(batch["critic"]).squeeze(-1),
                    batch["return"],
                    clip_range=cfg.clip_range,
                    value_coef=cfg.value_coef,
                    entropy_coef=cfg.entropy_coef,
                )
                if ratio_error is not None and not sums:
                    first_minibatch_error = float((metrics["ratio"] - 1).abs().max())
                    if not math.isfinite(first_minibatch_error) or first_minibatch_error > 1e-3:
                        raise RuntimeError(
                            "PPO behavior likelihood changed in the first optimizer minibatch: "
                            f"{first_minibatch_error}"
                        )
                metrics["loss"].backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters, cfg.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    self.log_std.clamp_(-5.0, 2.0)
                sums.append(torch.stack([*(metrics[name].detach() for name in metric_names), grad_norm]))
                self.optimizer_steps += 1

        with torch.no_grad():
            # Stats are held fixed for all behavior-policy and SGD evaluations of
            # this rollout. The next rollout gets the newly accumulated stats.
            self.actor.update_normalization(samples)
        values = torch.stack(sums).mean(dim=0).tolist()
        metrics_out = dict(zip((*metric_names, "gradient_l2"), values, strict=True))
        metrics_out["mean_reward"] = float(reward.mean())
        if ratio_error is not None:
            metrics_out["initial_ratio_max_abs_error"] = ratio_error
            metrics_out["first_minibatch_ratio_max_abs_error"] = first_minibatch_error
        if not all(math.isfinite(value) for value in metrics_out.values()):
            raise FloatingPointError("Non-finite PPO rollout or update metric")
        self.updates += 1
        return metrics_out

    def effective_config(self) -> dict:
        sim = self.raw_env.sim
        config = {
            "algorithm": "A",
            "task": self.task_id,
            "device": str(self.device),
            "env_cfg": asdict(self.env.cfg),
            "runner_cfg": asdict(self.cfg),
            "ppo_cfg": asdict(self.ppo_cfg),
            "max_train_seconds": self.max_train_seconds,
            "actor_critic_dtype": "float32",
            "cuda_float32_matmul_precision": torch.backends.cuda.matmul.fp32_precision,
            "ppo_actor_matmul_precision": "ieee",
            "ppo_inductor_enabled": self.compile_ppo,
            "ppo_update_cuda_graph": False,
            "simulation_step_cuda_graph": sim.use_cuda_graph and sim.step_graph is not None,
            "simulation_forward_cuda_graph": sim.use_cuda_graph and sim.forward_graph is not None,
            "simulation_reset_cuda_graph": sim.use_cuda_graph and sim.reset_graph is not None,
            "wrapper_action_clip": self.env.clip_actions,
            "processed_action_clip": self.env.cfg.actions["joint_pos"].clip,
            "log_std_bounds": [-5.0, 2.0],
            "timeout_target": "native pre-reset integrated GenCoord state at next reference frame",
            "motion_end_bootstrap": False,
            "equivalent_resume_supported": False,
            "resume_limit": "Simulator state, motion/episode counters and sampler history not saved.",
        }
        if self.record_checkpoint_boundaries:
            config["checkpoint_schedule"] = {
                "wall_interval_s": self.ppo_cfg.save_wall_interval_s,
                "wall_limit_s": self.max_train_seconds,
                "step_interval": self.cfg.save_interval,
                "step_label": "completed_outer_steps",
                "physical_interval_boundary": "completed_ppo_rollout",
            }
        return config

    @property
    def physical_steps(self) -> int:
        return self.outer_steps * self.env.num_envs

    def save_checkpoint(self, effective_config: str, reason: str) -> Path:
        checkpoint_dir = self.out / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        destination = checkpoint_dir / f"step-{self.outer_steps:06d}"
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=".pending-", dir=checkpoint_dir) as dirname:
            pending = Path(dirname)
            torch.save(self.actor.state_dict(), pending / "actor.pt")
            torch.save(self.critic.state_dict(), pending / "critic.pt")
            torch.save(
                {
                    "optimizer": self.optimizer.state_dict(),
                    "log_std": self.log_std.detach(),
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state(self.device)
                    if self.device.type == "cuda" else None,
                    "physical_steps": self.physical_steps,
                    "optimizer_steps": self.optimizer_steps,
                    "updates": self.updates,
                },
                pending / "ppo-state.pt",
            )
            if self.sampler is not None:
                torch.save(
                    {
                        "probabilities": self.motion_cmd._external_probs,
                        "value": self.sampler.value,
                        "count": self.sampler.count,
                    },
                    pending / "sampling-distribution.pt",
                )
            (pending / "effective-config.json").write_text(effective_config, encoding="utf-8")
            pending.rename(destination)
        self.emit(
            "checkpoint_archived", iteration=self.outer_steps, physical_steps=self.physical_steps,
            path=str(destination), reason=reason, wall_s=time.perf_counter() - start,
        )
        return destination

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def run(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        cfg = self.ppo_cfg
        config = json.dumps(self.effective_config(), indent=2, default=repr) + "\n"
        (self.out / "effective-config.json").write_text(config, encoding="utf-8")
        self.emit(
            "run_config", algorithm="A", envs=self.env.num_envs, seed=self.env.cfg.seed,
            ppo_horizon=cfg.horizon, motion_clips=len(self.motion.motion_names),
            motion_frames=self.motion.time_step_total, compile_ppo=self.compile_ppo,
            max_iterations=self.cfg.max_iterations, max_train_seconds=self.max_train_seconds,
        )
        next_step_save = self.cfg.save_interval
        next_wall_save = cfg.save_wall_interval_s or math.inf
        wall_stop = False

        def archive(reason, triggers, boundary_s, step_target=None):
            nonlocal next_wall_save, wall_stop
            target = self.save_checkpoint(config, reason)
            elapsed = time.perf_counter() - self.started
            if not self.record_checkpoint_boundaries:
                elapsed = boundary_s
            wall_targets = []
            while elapsed >= next_wall_save:
                wall_targets.append(next_wall_save)
                next_wall_save += cfg.save_wall_interval_s
            if self.record_checkpoint_boundaries:
                if wall_targets:
                    triggers.append("wall_interval")
                wall_stop = self.max_train_seconds is not None and elapsed >= self.max_train_seconds
                if wall_stop:
                    triggers.append("wall_limit")
                self.emit(
                    "checkpoint_boundary", iteration=self.outer_steps, path=str(target),
                    outer_steps=self.outer_steps, physical_steps=self.physical_steps,
                    boundary_elapsed_s=boundary_s, triggers=triggers,
                    step_target_physical_steps=step_target, wall_targets_s=wall_targets,
                    policy_updates=self.updates, wm_updates=0, imagined_steps=0,
                )

        try:
            self.obs, _ = self.env.reset()
            archive("initial", ["initial"], time.perf_counter() - self.started, step_target=0)
            while not wall_stop and self.outer_steps + cfg.horizon <= self.cfg.max_iterations:
                begin = time.perf_counter()
                self.emit("ppo_collect_begin", iteration=self.outer_steps, physical_steps=self.physical_steps)
                rollout = self.collect()
                self.synchronize()
                collect_ended = time.perf_counter()
                self.emit("ppo_update_begin", iteration=self.outer_steps, physical_steps=self.physical_steps)
                metrics = self.update(rollout)
                self.synchronize()
                update_ended = time.perf_counter()
                train_elapsed = update_ended - self.started
                self.emit(
                    "ppo_update_end", iteration=self.outer_steps, physical_steps=self.physical_steps,
                    updates=self.updates, actor_optimizer_steps=self.optimizer_steps,
                    critic_optimizer_steps=self.optimizer_steps, wm_optimizer_steps=0,
                    imagined_steps=0, failure_count=int(rollout["failure"].sum()),
                    timeout_count=int(rollout["truncated"].sum()),
                    clip_end_count=int(rollout["clip_end"].sum()),
                    collect_wall_s=collect_ended - begin, update_wall_s=update_ended - collect_ended,
                    train_elapsed_s=train_elapsed, metrics=metrics,
                )
                if self.updates == 1 or self.updates % self.cfg.log_interval == 0:
                    print(
                        f"[PPO-Sim] updates={self.updates} physical_steps={self.physical_steps} "
                        f"return_per_step={metrics['mean_reward']:.5f} "
                        f"kl={metrics['approx_kl']:.5f}",
                        flush=True,
                    )
                endpoint = self.outer_steps + cfg.horizon > self.cfg.max_iterations
                wall_stop = self.max_train_seconds is not None and train_elapsed >= self.max_train_seconds
                step_due = self.outer_steps >= next_step_save
                if endpoint or wall_stop or step_due or train_elapsed >= next_wall_save:
                    reason = "iteration_limit" if endpoint else "wall_limit" if wall_stop else "interval"
                    triggers = ["step_interval"] if step_due else []
                    if endpoint:
                        triggers.append("iteration_limit")
                    step_target = next_step_save * self.env.num_envs if step_due else None
                    archive(reason, triggers, train_elapsed, step_target=step_target)
                    if step_due:
                        next_step_save = (self.outer_steps // self.cfg.save_interval + 1) * self.cfg.save_interval
        finally:
            self.raw_env.recorder_manager.record_pre_reset = self._pre_reset_recorder
            self.env.close()
        self.emit(
            "ppo_sim_complete", iteration=self.outer_steps, physical_steps=self.physical_steps,
            updates=self.updates, actor_optimizer_steps=self.optimizer_steps,
            critic_optimizer_steps=self.optimizer_steps, wm_optimizer_steps=0,
            imagined_steps=0, stopped_for_wall_limit=wall_stop,
            wall_s=time.perf_counter() - self.started,
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device)
            if self.device.type == "cuda" else None,
            torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device)
            if self.device.type == "cuda" else None,
        )
