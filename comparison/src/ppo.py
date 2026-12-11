"""On-policy PPO objectives shared by the R1 control groups."""

import math

import torch
from torch import Tensor


def actor_mean(actor, inputs):
    """Use the same IEEE FP32 actor math for behavior and PPO minibatches."""
    if not inputs["history"].is_cuda:
        return actor(inputs)
    matmul = torch.backends.cuda.matmul
    precision = matmul.fp32_precision
    matmul.fp32_precision = "ieee"
    try:
        return actor(inputs)
    finally:
        matmul.fp32_precision = precision


def normal_logprob(mean: Tensor, log_std: Tensor, raw_action: Tensor) -> Tensor:
    """Joint Gaussian log density of the sampled action before env processing."""
    residual = (raw_action.detach() - mean) * torch.exp(-log_std)
    return (-0.5 * residual.square() - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


@torch.no_grad()
def sample_action(
    mean: Tensor, log_std: Tensor, *, generator: torch.Generator | None = None
) -> tuple[Tensor, Tensor]:
    """Collect the raw draw and its old log density under the same parameters."""
    noise = torch.randn(
        mean.shape, device=mean.device, dtype=mean.dtype, generator=generator
    )
    action = mean + log_std.exp() * noise
    return action, normal_logprob(mean, log_std, action)


@torch.no_grad()
def gae(
    rewards: Tensor,
    values: Tensor,
    next_values: Tensor,
    bootstrap_mask: Tensor,
    trace_mask: Tensor,
    *,
    gamma: float,
    lam: float,
) -> tuple[Tensor, Tensor]:
    """Return detached advantages and value targets over matching time-major arrays.

    Real physics uses a bootstrap mask of zero at hard termination and one at
    timeout. At timeout next_values must use the final pre-reset observation.
    Both boundaries set the trace mask to zero. At the last rollout row there is
    still a one-step bootstrap when permitted, with no later advantage to trace.

    The locked C critic uses the same soft continuation (1 - p_t) in both
    masks. Reward at t is earned before that continuation discounts later
    rewards. Any upper bound on critic targets belongs at the call site.
    """
    advantage = torch.zeros_like(values[0])
    advantages = torch.empty_like(values)
    for t in reversed(range(values.shape[0])):
        delta = rewards[t] + gamma * bootstrap_mask[t] * next_values[t] - values[t]
        advantage = delta + gamma * lam * trace_mask[t] * advantage
        advantages[t] = advantage
    return advantages, advantages + values


@torch.no_grad()
def survival_weights(continuation: Tensor, *, gamma: float) -> Tensor:
    """Discounted visitation at t, the product of gamma * s_i for i < t.

    The locked C actor sums rewards with this prefix weight, beginning with
    one. A policy-gradient surrogate can assign the same visitation weights to
    its sampled actions and use soft GAE for the conditional future return.
    The weights stay fixed across all epochs of that rollout.
    """
    history = (gamma * continuation[:-1]).cumprod(dim=0)
    return torch.cat((torch.ones_like(continuation[:1]), history), dim=0)


@torch.no_grad()
def normalize_advantages(advantages: Tensor, weights: Tensor | None = None) -> Tensor:
    """Use rollout-wide moments, with soft visitation weights if supplied."""
    if weights is None:
        variance, mean = torch.var_mean(advantages, correction=0)
    else:
        mass = weights.sum().clamp_min(torch.finfo(weights.dtype).eps)
        mean = (weights * advantages).sum() / mass
        variance = (weights * (advantages - mean).square()).sum() / mass
    return (advantages - mean) / (variance.sqrt() + 1e-8)


def ppo_loss(
    mean: Tensor,
    log_std: Tensor,
    raw_action: Tensor,
    old_logprob: Tensor,
    advantages: Tensor,
    values: Tensor,
    returns: Tensor,
    *,
    clip_range: float,
    value_coef: float,
    entropy_coef: float,
    weights: Tensor | None = None,
) -> dict[str, Tensor]:
    """Return one minibatch loss and detached diagnostics.

    Actions have one trailing action axis. All other sample tensors have the
    joint logprob shape. PPO-WM weights policy/entropy by visitation without
    renormalizing minibatches. Its critic MSE remains uniformly weighted, as
    in the locked C implementation. PPO-Sim omits visitation weights.
    """
    log_ratio = normal_logprob(mean, log_std, raw_action) - old_logprob.detach()
    ratio = log_ratio.exp()
    advantages = advantages.detach()
    clipped_ratio = ratio.clamp(1 - clip_range, 1 + clip_range)
    surrogate = torch.minimum(ratio * advantages, clipped_ratio * advantages)
    entropy = (log_std + 0.5 * (1 + math.log(2 * math.pi))).expand_as(mean).sum(-1)
    approx_kl = torch.expm1(log_ratio.detach()) - log_ratio.detach()
    clipped = ((ratio.detach() - 1).abs() > clip_range).to(ratio.dtype)
    if weights is not None:
        weights = weights.detach()
        surrogate = weights * surrogate
        entropy = weights * entropy
        approx_kl = weights * approx_kl
        clipped = weights * clipped

    policy_loss = -surrogate.mean()
    value_loss = (returns.detach() - values).square().mean()
    mean_entropy = entropy.mean()
    return {
        "loss": policy_loss + value_coef * value_loss - entropy_coef * mean_entropy,
        "policy_loss": policy_loss.detach(),
        "value_loss": value_loss.detach(),
        "entropy": mean_entropy.detach(),
        "approx_kl": approx_kl.mean(),
        "clip_fraction": clipped.mean(),
        "ratio": ratio.detach(),
    }
