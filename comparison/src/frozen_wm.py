"""Independent physical starts and fixed-world-model policy comparisons."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import torch
from mjlab.tasks.tracking.mdp.commands import resolve_motion_file
from tensordict import TensorDict

from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
from supermimic.runners.supermimic_runner import SuperMimicRunner, build_world_model

from .ppo_wm import PpoWorldModelCfg, PpoWorldModelLearner


SOURCE_FILES = ("world_model.pt", "actor.pt", "critic.pt", "effective-config.json")
POOL_FIELDS = ("state", "sim_ctx", "motion_time", "prev_action")
RUNNER_FIELDS = (
    "representation", "actor_obs", "history_length", "termination_softness",
    "dynamics_hidden_dims", "latent_dim", "actor_hidden_dims", "critic_hidden_dims",
    "latent_bc_weight", "tasks", "slot_mix",
)
ENV_FIELDS = ("decimation", "actions", "events", "rewards", "terminations", "sim")


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _tensor_digest(*values: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for value in values:
        tensor = value.detach().to("cpu").contiguous()
        digest.update(f"{tensor.dtype},{tuple(tensor.shape)};".encode())
        digest.update(tensor.flatten().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, default=repr, allow_nan=False) + "\n")


def _finite_state(state: dict[str, torch.Tensor]) -> bool:
    return bool(torch.stack([torch.isfinite(value).all() for value in state.values()]).all())


def _portable_config(data: dict) -> dict:
    serialized = json.dumps(data, default=repr)
    return json.loads(re.sub(r" at 0x[0-9A-Fa-f]+>", ">", serialized))


def _motion_hashes(source) -> list[dict]:
    paths = map(Path, resolve_motion_file(source))
    return [{"file": path.name, "sha256": _sha256(path)} for path in paths]


def _start_indices(
    generator: torch.Generator, pool_rows: int, batches: int, batch_size: int
) -> torch.Tensor:
    return torch.randint(pool_rows, (batches, batch_size), generator=generator, device="cpu")


def _load_pool(
    path: Path, expected_source: dict, expected_motions: list[dict], device: str
) -> tuple[TensorDict, dict]:
    metadata = json.loads(path.with_suffix(path.suffix + ".json").read_text())
    signatures = {
        "source_sha256": expected_source,
        "motions": expected_motions,
        "pool_sha256": _sha256(path),
    }
    for key, value in signatures.items():
        if metadata[key] != value:
            raise ValueError(f"Frozen start pool has a different {key}")
    payload = torch.load(path, map_location=device, weights_only=True)
    if set(payload) != set(POOL_FIELDS):
        raise ValueError("Unexpected fields in the frozen start pool")
    pool = TensorDict(payload, batch_size=[metadata["rows"]], device=device)
    if not len(pool) or not all(torch.isfinite(pool[key]).all() for key in POOL_FIELDS):
        raise ValueError("Frozen start pool is empty or contains non-finite values")
    return pool, metadata


def runner_class(
    mode: Literal["capture", "ppo", "bptt"],
    *,
    checkpoint: str | Path,
    pool: str | Path,
    sample_seed: int = 0,
    pool_steps: int = 16,
    max_seconds: float | None = None,
    ppo: PpoWorldModelCfg | None = None,
) -> type[SuperMimicRunner]:
    """Adapt the official CLI to capture starts or run one frozen learner branch."""
    if mode not in ("capture", "ppo", "bptt"):
        raise ValueError(f"Unsupported frozen-WM mode: {mode}")
    if pool_steps < 1 or (max_seconds is not None and max_seconds <= 0):
        raise ValueError("Frozen-WM capture steps and time cap must be positive")
    checkpoint, pool = Path(checkpoint).resolve(), Path(pool).resolve()
    started = time.perf_counter()

    class FrozenWorldModelRunner(SuperMimicRunner):
        def _init_common(self) -> None:
            if (self.cfg.representation, self.cfg.actor_obs, self.cfg.history_length) != (
                "gencoord", "rep_state", 1
            ):
                raise ValueError("R1 frozen starts require GenCoord, rep_state, and history=1")
            if not isinstance(self.cfg.policy, ActorCriticPolicyLearnerCfg):
                raise ValueError("R1 requires the locked actor-critic policy config")
            if not self.cfg.policy.survival_masking or not 0 < self.cfg.policy.gamma < 1:
                raise ValueError("R1 requires soft survival and a discounted value bootstrap")
            if mode == "capture" and self.cfg.sampling_mode != "uniform":
                raise ValueError("The independent physical capture requires uniform reset sampling")
            if self.cfg.wandb_run_path is not None:
                raise ValueError("Supply only the designated local C checkpoint")

            self.action_manager = self.env.unwrapped.action_manager
            self.motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
            self.motion = self.motion_cmd.motion
            self._sim_history = None
            self.source_hashes = {name: _sha256(checkpoint / name) for name in SOURCE_FILES}
            source = json.loads((checkpoint / "effective-config.json").read_text())
            self.config = {
                "task": self.task_id,
                "device": self.device,
                "runner_cfg": _portable_config(asdict(self.cfg)),
                "env_cfg": _portable_config(asdict(self.env.cfg)),
            }
            source = _portable_config(source)
            self.motions = _motion_hashes(self.motion_cmd.cfg.motion_file)
            if source["task"] != self.task_id:
                raise ValueError("Frozen source checkpoint has a different task")
            source_motions = source["env_cfg"]["commands"]["motion"]["motion_file"]
            if _motion_hashes(source_motions) != self.motions:
                raise ValueError("Frozen source checkpoint has different motion data or order")
            for section, keys in (("runner_cfg", RUNNER_FIELDS), ("env_cfg", ENV_FIELDS)):
                for key in keys:
                    if source[section][key] != self.config[section][key]:
                        raise ValueError(f"Frozen source checkpoint differs in {section}.{key}")

            self._wm = build_world_model(self.cfg, self.env, self.device)
            self._representation = self._wm.representation
            self._dynamics = self._wm.dynamics
            self._num_goals = self._wm.num_goals
            self._num_actions = self._wm.num_actions
            self._sim_context = self._wm.sim_context
            bundle = torch.load(checkpoint / "world_model.pt", map_location=self.device, weights_only=True)
            for name in ("action_scale", "action_offset"):
                if not torch.equal(getattr(self._dynamics, name), bundle["dynamics"][name]):
                    raise ValueError(f"Loaded WM {name} differs from the physical task")
            self._wm.load_bundle(bundle)

        def _init_policy(self) -> None:
            super()._init_policy()
            learner = self.policy_learner
            for model, name in ((learner.actor, "actor.pt"), (learner.critic, "critic.pt")):
                model.load_state_dict(torch.load(checkpoint / name, map_location=self.device, weights_only=True))
            if mode == "ppo":
                self.policy_learner = PpoWorldModelLearner(
                    learner.actor, learner.critic, self.wm_env, self.cfg.policy,
                    device=self.device, ppo=ppo or PpoWorldModelCfg(),
                )

        def run(self) -> None:
            try:
                self._create_log_dir()
                if mode == "capture":
                    self._capture_starts()
                else:
                    self._fit_frozen_policy()
            finally:
                self._cleanup()

        @torch.inference_mode()
        def _capture_starts(self) -> None:
            metadata_path = pool.with_suffix(pool.suffix + ".json")
            if pool.exists() or metadata_path.exists():
                raise FileExistsError(f"Refusing to overwrite frozen start pool {pool.name}")
            actor = self.policy_learner.actor.eval()
            self.env.reset()
            rows = []
            rewards = []
            actions = []
            resets = []
            began = time.perf_counter()
            for _ in range(pool_steps):
                obs = self.env.get_observations()
                state = obs["full_state"].to(self.device)
                frame = self.motion_cmd.time_steps.clone().to(self.device)
                context = self._sim_context.read(self.env.unwrapped)
                actor_obs = self._build_sim_obs_td(
                    self._representation.represent(state),
                    self._representation.extract_aux_state(state),
                    obs["actor"].to(self.device),
                    frame,
                    context,
                )
                batch = TensorDict(
                    {"state": state, "sim_ctx": context, "motion_time": frame,
                     "prev_action": self.action_manager.action},
                    batch_size=[self.env.num_envs],
                )
                # The simulator mutates action/history buffers in place.
                rows.append(batch.to("cpu").clone())
                action = actor(actor_obs)
                _, reward, done, _ = self.env.step(action)
                rewards.append(reward.to("cpu").clone())
                if pool_steps >= 33:
                    actions.append(action.cpu().clone())
                    resets.append(done.bool().cpu().clone())
            starts = torch.cat(rows)
            if not all(torch.isfinite(starts[key]).all() for key in POOL_FIELDS):
                raise FloatingPointError("Non-finite physical start state")
            scores = torch.stack(rewards)
            if not torch.isfinite(scores).all():
                raise FloatingPointError("Non-finite physical capture reward")
            pool.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=pool.parent, prefix=".start-pool-") as temporary:
                temporary = Path(temporary)
                data_file, json_file = temporary / pool.name, temporary / metadata_path.name
                torch.save(dict(starts.items()), data_file)
                metadata = {
                    "source_sha256": self.source_hashes,
                    "motions": self.motions,
                    "pool_sha256": _sha256(data_file),
                    "rows": len(starts),
                    "real_control_steps": self.env.num_envs * pool_steps,
                    "physical_envs": self.env.num_envs,
                    "seed": self.env.cfg.seed,
                    "reset_sampling": "uniform",
                    "behavior": "C checkpoint mean actor",
                    "mean_physical_step_reward": scores.mean().item(),
                    "physical_capture_seconds": time.perf_counter() - began,
                    "wall_seconds": time.perf_counter() - started,
                }
                if actions:
                    metadata["prediction_diagnostic"] = self._prediction_diagnostic(
                        rows, torch.stack(actions), torch.stack(resets)
                    )
                    metadata["wall_seconds"] = time.perf_counter() - started
                _write_json(json_file, metadata)
                data_file.rename(pool)
                json_file.rename(metadata_path)
            print(json.dumps({"event": "captured_frozen_start_pool", **metadata}, allow_nan=False), flush=True)

        def _prediction_diagnostic(self, rows, actions, resets) -> dict:
            """Compare open-loop WM states with held-out actions and simulator states."""
            started = time.perf_counter()
            elapsed = {}
            depths = (1, 7, 32)
            available = len(rows) - depths[-1]
            next_frame = torch.stack([row["motion_time"] for row in rows])
            clip = torch.searchsorted(self.motion.motion_ends.cpu(), next_frame[:available], right=True)
            states = torch.stack([row["state"] for row in rows])
            contexts = torch.stack([row["sim_ctx"] for row in rows])
            device = self.device
            self._dynamics.eval()
            config = self.cfg.wm
            generator = torch.Generator(device="cpu").manual_seed(sample_seed)
            for motion_index, motion in enumerate(self.motion.motion_names):
                match = (clip == motion_index).nonzero()
                match = match[torch.randperm(len(match), generator=generator)[:512]]
                if not len(match):
                    elapsed[motion] = {}
                    continue
                tick, env = match.unbind(-1)
                initial = states[tick, env].to(device)
                auxiliary = self._representation.extract_aux_state(initial)
                representation = self._representation.represent(initial)
                context = contexts[tick, env].to(device)
                alive = torch.ones(len(match), dtype=torch.bool)
                by_depth = {}
                for offset in range(depths[-1]):
                    auxiliary, representation = self._dynamics(
                        representation, actions[tick + offset, env].to(device), auxiliary, context,
                    )
                    alive &= ~resets[tick + offset, env]
                    depth = offset + 1
                    if depth not in depths:
                        continue
                    actual = states[tick + depth, env].to(device)
                    predicted = self._representation.loss_blocks(representation, auxiliary)
                    truth = self._representation.loss_blocks(
                        self._representation.represent(actual),
                        self._representation.extract_aux_state(actual),
                    )
                    total = int(alive.sum())
                    block_mse = {}
                    weighted = channels = 0
                    if total:
                        valid = alive.to(device)
                        for name, estimate in predicted.items():
                            error = (estimate[valid] - truth[name][valid]).square()
                            block_mse[name] = float(error.mean())
                            width = estimate.shape[-1]
                            normalizer = getattr(config, self._representation.LOSS_WEIGHT_CONFIG[name])
                            weighted += block_mse[name] * width / normalizer**2
                            channels += width
                    by_depth[str(depth)] = {
                        "uninterrupted_windows": total,
                        "block_mse": block_mse,
                        "normalized_mse": weighted / channels if channels else None,
                    }
                elapsed[motion] = by_depth
            return {
                "motion_results": elapsed, "max_windows_per_motion": 512,
                "test_depths": list(depths), "no_fit_or_extra_physical_steps": True,
                "elapsed_seconds": time.perf_counter() - started,
            }

        def _wm_digest(self) -> str:
            return _tensor_digest(
                *self._dynamics.state_dict().values(),
                *self._representation.state_dict().values(),
                *self._sim_context.state_dict().values(),
            )

        @torch.no_grad()
        def _score(self, start: TensorDict) -> dict:
            """Use a held-fixed selection of pool rows and deterministic mean actions."""
            learner = self.policy_learner
            was_training = learner.actor.training
            learner.actor.eval()
            self._dynamics.eval()
            self._representation.eval()
            cfg = self.cfg.policy
            with torch.random.fork_rng(devices=[torch.device(self.device)] if torch.device(self.device).type == "cuda" else []):
                torch.manual_seed(sample_seed)
                obs = self.wm_env.reset(start)
                alive, reward_sum = 1.0, 0.0
                outputs = {}
                for t in range(cfg.horizon):
                    with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
                        action = learner.actor(obs).float()
                    if t == 0:
                        outputs["fixed_input_actor_sha256"] = _tensor_digest(action)
                        outputs["fixed_input_critic_sha256"] = _tensor_digest(learner.critic(obs["critic"]))
                    obs, reward, probability = self.wm_env.step(action)
                    reward_sum = reward_sum + cfg.gamma**t * alive * reward
                    alive = alive * (1 - probability)
                terminal_value = learner.critic(obs["critic"]).squeeze(-1)
                bootstrap = cfg.gamma**cfg.horizon * alive * terminal_value.clamp(
                    max=self.wm_env.max_step_reward / (1 - cfg.gamma)
                )
            learner.actor.train(was_training)
            return {
                **outputs,
                "wm_eval_reward": reward_sum.mean().item(),
                "wm_eval_bootstrap": bootstrap.mean().item(),
                "wm_eval_objective": (reward_sum + bootstrap).mean().item(),
                "wm_eval_steps_excluded_from_training": len(start) * cfg.horizon,
            }

        def _save_checkpoint(self, update: int, score: dict) -> None:
            learner = self.policy_learner
            root = Path("checkpoints")
            root.mkdir(exist_ok=True)
            target = root / f"step-{update:06d}"
            if target.exists():
                raise FileExistsError(f"Refusing to overwrite checkpoint {target}")
            actor_state, critic_state = learner.actor.state_dict(), learner.critic.state_dict()
            if not _finite_state(actor_state) or not _finite_state(critic_state):
                raise FloatingPointError(f"Non-finite learner weights at frozen update {update}")
            with TemporaryDirectory(dir=root, prefix=".checkpoint-") as temporary:
                directory = Path(temporary)
                torch.save(actor_state, directory / "actor.pt")
                torch.save(critic_state, directory / "critic.pt")
                if mode == "ppo":
                    if not torch.isfinite(learner.log_std).all():
                        raise FloatingPointError(f"Non-finite PPO log_std at frozen update {update}")
                    torch.save(learner.log_std.detach(), directory / "log_std.pt")
                _write_json(directory / "effective-config.json", self.config)
                checksums = {path.name: _sha256(path) for path in directory.iterdir()}
                _write_json(
                    directory / "frozen-source.json",
                    {
                        "source_sha256": self.source_hashes,
                        "pool_sha256": self.pool_info["pool_sha256"],
                        "checkpoint_sha256": checksums,
                        "mode": mode,
                        "sample_seed": sample_seed,
                        "policy_updates": update,
                        "imagined_control_steps": update * self.imagined_per_update,
                        "training_physical_steps": 0,
                        "wm_score": score,
                    },
                )
                directory.rename(target)

        def _fit_frozen_policy(self) -> None:
            if self.cfg.max_iterations < 1 or self.cfg.save_interval < 1:
                raise ValueError("Frozen training needs positive iteration and save counts")
            starts, self.pool_info = _load_pool(pool, self.source_hashes, self.motions, self.device)
            cfg = self.cfg.policy
            learner = self.policy_learner
            cuda = torch.device(self.device).type == "cuda"
            generator = torch.Generator(device="cpu").manual_seed(sample_seed)
            score_generator = torch.Generator(device="cpu").manual_seed(sample_seed + 1)
            score_indices = _start_indices(score_generator, len(starts), 1, min(cfg.batch_size, 256))[0]
            score_starts = starts[score_indices.to(self.device)]
            self.imagined_per_update = cfg.num_batches * cfg.batch_size * cfg.horizon
            model_before = self._wm_digest()
            actor_before = _tensor_digest(*learner.actor.state_dict().values())
            critic_before = _tensor_digest(*learner.critic.state_dict().values())
            capture = learner.captured_update if mode == "ppo" else learner._captured_update
            ppo_minibatches = learner.ppo.minibatches * learner.ppo.epochs if mode == "ppo" else None
            self.config["frozen_wm"] = {
                "mode": mode, "sample_seed": sample_seed, "max_seconds": max_seconds,
                "ppo": asdict(learner.ppo) if mode == "ppo" else None,
            }
            with Path("frozen-wm.jsonl").open("x", buffering=1) as events:
                def record(event: str, **fields) -> None:
                    print(json.dumps(
                        {"event": event, "mode": mode, "wall_seconds": time.perf_counter() - started, **fields},
                        allow_nan=False,
                    ), file=events)

                record(
                    "start", source_sha256=self.source_hashes, pool_sha256=self.pool_info["pool_sha256"],
                    source_capture_real_steps=self.pool_info["real_control_steps"], pool_rows=len(starts),
                    sample_seed=sample_seed, wm_sha256=model_before, actor_sha256=actor_before,
                    critic_sha256=critic_before, score_indices_sha256=_tensor_digest(score_indices),
                )
                score = self._score(score_starts)
                self._save_checkpoint(0, score)
                record("checkpoint", policy_updates=0, imagined_control_steps=0, **score)
                capture_count = replay_count = 0
                for update in range(1, self.cfg.max_iterations + 1):
                    indices = _start_indices(generator, len(starts), cfg.num_batches, cfg.batch_size)
                    batches = starts[indices.to(self.device)].unbind(0)
                    if cuda:
                        torch.cuda.synchronize(self.device)
                    began = time.perf_counter()
                    was_captured = capture._graph is not None
                    warmup_remaining = capture._warmup
                    result = learner.update(batches)
                    numbers = dict(zip(result, torch.stack(tuple(result.values())).detach().tolist(), strict=True))
                    elapsed = time.perf_counter() - began
                    if not all(map(math.isfinite, numbers.values())):
                        raise FloatingPointError(f"Non-finite frozen {mode} update {update}: {numbers}")
                    if mode == "ppo" and numbers["Policy/old_ratio_max_error"] > 1e-3:
                        raise RuntimeError("Frozen PPO old logprob changed before optimization")
                    if capture._graph is not None:
                        capture_count += int(not was_captured)
                        graph_calls = cfg.num_batches if mode == "ppo" else 1
                        replay_count += max(0, graph_calls - warmup_remaining)
                    actor_minibatches = cfg.num_batches * (ppo_minibatches if mode == "ppo" else 1)
                    critic_minibatches = cfg.num_batches * (ppo_minibatches if mode == "ppo" else 20)
                    memory = {
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
                    } if cuda else {}
                    record(
                        "policy_update", policy_updates=update,
                        imagined_control_steps=update * self.imagined_per_update, training_physical_steps=0,
                        wm_optimizer_steps=0, actor_optimizer_steps=update * actor_minibatches,
                        critic_optimizer_steps=update * critic_minibatches,
                        start_indices_sha256=_tensor_digest(indices), learner_seconds=elapsed,
                        graph_captures=capture_count, graph_replays=replay_count, metrics=numbers,
                        **memory,
                    )
                    capped = max_seconds is not None and time.perf_counter() - started >= max_seconds
                    if capped or update == self.cfg.max_iterations or update % self.cfg.save_interval == 0:
                        score = self._score(score_starts)
                        self._save_checkpoint(update, score)
                        record("checkpoint", policy_updates=update, imagined_control_steps=update * self.imagined_per_update, **score)
                    if capped:
                        break

                model_after = self._wm_digest()
                actor_after = _tensor_digest(*learner.actor.state_dict().values())
                critic_after = _tensor_digest(*learner.critic.state_dict().values())
                record(
                    "end", stop_reason="wall_cap" if capped else "update_budget",
                    policy_updates=update, training_physical_steps=0,
                    imagined_control_steps=update * self.imagined_per_update,
                    wm_before_sha256=model_before, wm_after_sha256=model_after,
                    actor_after_sha256=actor_after, critic_after_sha256=critic_after,
                )
                if model_before != model_after:
                    raise RuntimeError("Frozen world model state changed")
                if actor_before == actor_after or critic_before == critic_after:
                    raise RuntimeError("Frozen comparison did not update both Actor and Critic")

    return FrozenWorldModelRunner
