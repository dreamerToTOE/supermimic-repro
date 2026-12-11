"""Matched PPO on rollouts from SuperMimic's locked WorldModelEnv."""

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from tensordict import TensorDict
from torch import nn

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.learners.learner_utils import CapturedUpdate, graph_state
from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg

from .ppo import gae, normal_logprob, normalize_advantages, ppo_loss, sample_action, survival_weights


@dataclass(frozen=True)
class PpoWorldModelCfg:
    epochs: int = 4
    minibatches: int = 4
    clip_range: float = 0.2
    init_std: float = 0.5
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    lr: float = 2e-4
    max_grad_norm: float = 1.0


class PpoWorldModelLearner:
    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        wm_env: WorldModelEnv,
        cfg: ActorCriticPolicyLearnerCfg,
        device: str = "cpu",
        *,
        ppo: PpoWorldModelCfg = PpoWorldModelCfg(),
    ):
        if not cfg.survival_masking or not 0 < cfg.gamma < 1:
            raise ValueError("PPO-WM requires the actor-critic soft survival configuration")
        if ppo.minibatches < 1 or ppo.epochs < 1 or ppo.init_std <= 0:
            raise ValueError("PPO needs positive epochs, minibatches and initial standard deviation")
        if cfg.horizon * cfg.batch_size % ppo.minibatches:
            raise ValueError("Imagined rollout must divide evenly into PPO minibatches")
        self.actor = actor
        self.critic = critic
        self.wm_env = wm_env
        self.cfg = cfg
        self.ppo = ppo
        self.cuda = torch.device(device).type == "cuda"
        action_dim = actor.decoder[-1].out_features
        self.log_std = nn.Parameter(torch.full((action_dim,), ppo.init_std, device=device).log())
        self.parameters = [*actor.parameters(), *critic.parameters(), self.log_std]
        self.optimizer = torch.optim.Adam(
            self.parameters, lr=ppo.lr, fused=self.cuda, capturable=self.cuda
        )
        self.rollout_actor = torch.compile(actor) if self.cuda else actor
        self.captured_update = CapturedUpdate(self._optimize, self._graph_state)
        self.updates = 0
        self.imagined_steps = 0
        self.optimizer_steps = 0

    @torch.no_grad()
    def collect_rollout(self, start: TensorDict) -> TensorDict:
        """Sample Gaussian actions and freeze their inputs and log probabilities."""
        obs = self.wm_env.reset(start.detach())
        steps = []
        for _ in range(self.cfg.horizon):
            with torch.autocast("cuda", torch.bfloat16, enabled=self.cuda):
                mean = self.rollout_actor(obs).float()
            raw_action, old_logprob = sample_action(mean, self.log_std)
            value = self.critic(obs["critic"]).squeeze(-1)
            next_obs, reward, term_prob = self.wm_env.step(raw_action)
            steps.append(
                obs.clone().set("raw_action", raw_action).set("old_logprob", old_logprob)
                .set("reward", reward).set("continuation", 1.0 - term_prob).set("value", value)
            )
            obs = next_obs

        batch = torch.stack(steps)
        values = batch["value"]
        last_value = self.critic(obs["critic"]).squeeze(-1)
        next_values = torch.cat((values[1:], last_value.unsqueeze(0)), dim=0)
        continuation = batch["continuation"]
        advantages, returns = gae(
            batch["reward"], values, next_values, continuation, continuation,
            gamma=self.cfg.gamma, lam=self.cfg.lam,
        )
        weights = survival_weights(continuation, gamma=self.cfg.gamma)
        max_value = self.wm_env.max_step_reward / (1 - self.cfg.gamma)
        return (
            batch.set("advantage", normalize_advantages(advantages, weights))
            .set("return", returns.clamp(max=max_value))
            .set("weight", weights)
        )

    def update(self, starts: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
        self.actor.train()
        self.critic.train()
        for model in (self.wm_env.dynamics, self.wm_env.representation):
            model.eval()
            model.requires_grad_(False)
        metrics = []
        for start in starts:
            rollout = self.collect_rollout(start)
            with torch.no_grad():
                first = rollout[0]
                with torch.autocast("cuda", torch.bfloat16, enabled=self.cuda):
                    old_mean = self.rollout_actor(first).float()
                ratio = (
                    normal_logprob(old_mean, self.log_std, first["raw_action"])
                    - first["old_logprob"]
                ).exp()
                ratio_error = (ratio - 1.0).abs().max()
                reward = (rollout["reward"] * rollout["weight"]).sum(0).mean()
            stats = self.captured_update(rollout.flatten(0, 1))
            row = {name: value.clone() for name, value in stats.items()}
            row.update(
                reward=reward / self.cfg.horizon / self.wm_env.representation.dt,
                old_ratio_max_error=ratio_error,
                discounted_survival_mass=rollout["weight"].sum(),
            )
            metrics.append(row)
            self.imagined_steps += rollout.numel()
            self.optimizer_steps += self.ppo.minibatches * self.ppo.epochs
        self.updates += 1
        return {
            f"Policy/{name}": torch.stack([row[name] for row in metrics]).mean()
            for name in metrics[0]
        }

    def _graph_state(self) -> list[torch.Tensor]:
        return [self.log_std, *graph_state((self.actor, self.critic), (self.optimizer,))]

    def _optimize(self, rollout: TensorDict) -> dict[str, torch.Tensor]:
        totals = {}
        for _ in range(self.ppo.epochs):
            order = torch.randperm(len(rollout), device=rollout.device)
            for indices in order.view(self.ppo.minibatches, -1):
                batch = rollout[indices]
                with torch.autocast("cuda", torch.bfloat16, enabled=self.cuda):
                    mean = self.actor(batch).float()
                result = ppo_loss(
                    mean, self.log_std, batch["raw_action"], batch["old_logprob"],
                    batch["advantage"], self.critic(batch["critic"]).squeeze(-1),
                    batch["return"], clip_range=self.ppo.clip_range,
                    value_coef=self.ppo.value_coef, entropy_coef=self.ppo.entropy_coef,
                    weights=batch["weight"],
                )
                self.optimizer.zero_grad(set_to_none=True)
                result["loss"].backward()
                grad_norm = nn.utils.clip_grad_norm_(self.parameters, self.ppo.max_grad_norm)
                self.optimizer.step()
                for name in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"):
                    totals[name] = totals.get(name, 0.0) + result[name].detach()
                totals["grad_norm"] = totals.get("grad_norm", 0.0) + grad_norm.detach()
        return {
            name: total / (self.ppo.epochs * self.ppo.minibatches)
            for name, total in totals.items()
        }
