import math

import torch
from torch.testing import assert_close

from comparison.src.ppo import (
    gae,
    normal_logprob,
    normalize_advantages,
    ppo_loss,
    sample_action,
    survival_weights,
)


def test_hard_gae_distinguishes_termination_timeout_and_continuation():
    rewards = torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], requires_grad=True)
    values = torch.tensor([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]])
    next_values = torch.tensor([[90.0, 4.0, 3.0], [5.0, 6.0, 7.0]])
    terminated = torch.tensor([[True, False, False], [False, False, False]])
    timed_out = torch.tensor([[False, True, False], [False, False, False]])
    advantages, returns = gae(
        rewards,
        values,
        next_values,
        ~terminated,
        ~(terminated | timed_out),
        gamma=0.5,
        lam=0.75,
    )

    # The timeout uses V(final)=4, not V(reset)=2, and cuts the later trace.
    assert_close(advantages, torch.tensor([[0.0, 2.0, 2.4375], [3.5, 3.0, 2.5]]))
    assert_close(returns, advantages + values)
    assert not advantages.requires_grad
    assert not returns.requires_grad


def test_soft_survival_keeps_current_reward_and_matches_explicit_return():
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    values = torch.tensor([[0.0], [0.2], [0.4]], requires_grad=True)
    next_values = torch.tensor([[0.2], [0.4], [0.6]])
    continuation = torch.tensor([[0.5], [0.25], [0.75]], requires_grad=True)
    gamma = 0.8
    advantages, returns = gae(
        rewards, values, next_values, continuation, continuation, gamma=gamma, lam=1.0
    )
    weights = survival_weights(continuation, gamma=gamma)
    assert_close(weights, torch.tensor([[1.0], [0.4], [0.08]]))
    bootstrap = gamma * continuation[-1, 0] * weights[-1, 0] * next_values[-1, 0]
    assert_close(returns[0, 0], (weights * rewards).sum() + bootstrap)
    assert_close(returns, torch.tensor([[2.0688], [2.672], [3.36]]))
    assert not advantages.requires_grad
    assert not weights.requires_grad


def test_soft_gae_matches_locked_upstream_critic_target():
    from supermimic.learners.policy_learner import gae_returns

    generator = torch.Generator().manual_seed(0)
    values = torch.randn(8, 3, generator=generator)
    rewards = torch.randn(7, 3, generator=generator)
    term_prob = torch.rand(7, 3, generator=generator)
    _, actual = gae(
        rewards,
        values[:-1],
        values[1:],
        1 - term_prob,
        1 - term_prob,
        gamma=0.99,
        lam=0.95,
    )
    assert_close(actual, gae_returns(values[:-1], values[-1], rewards, term_prob, 0.99, 0.95))


def test_raw_action_keeps_fixed_old_logprob_and_only_updates_current_network():
    mean = torch.full((4, 2), 8.0, requires_grad=True)
    log_std = torch.zeros(2, requires_grad=True)
    raw, old = sample_action(mean, log_std, generator=torch.Generator().manual_seed(0))
    assert not raw.requires_grad
    assert not old.requires_grad
    assert not torch.allclose(normal_logprob(mean, log_std, raw.clamp(-1, 1)), old)

    raw.requires_grad_(True)
    old.requires_grad_(True)
    advantages = torch.tensor([1.0, -2.0, 0.5, -0.5], requires_grad=True)
    values = torch.zeros(4, requires_grad=True)
    returns = torch.ones(4, requires_grad=True)
    loss = ppo_loss(
        mean,
        log_std,
        raw,
        old,
        advantages,
        values,
        returns,
        clip_range=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
    )
    assert_close(loss["ratio"], torch.ones(4))
    assert_close(loss["approx_kl"], torch.zeros(()))
    assert_close(loss["clip_fraction"], torch.zeros(()))
    assert_close(loss["entropy"], torch.tensor(1 + math.log(2 * math.pi)))
    assert all(torch.isfinite(item).all() for item in loss.values())
    loss["loss"].backward()
    for parameter in (mean, log_std, values):
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad)
    for rollout_entry in (raw, old, advantages, returns):
        assert rollout_entry.grad is None


def test_clipping_uses_fixed_weights_for_actor_and_keeps_unweighted_critic():
    mean = torch.zeros(3, 1)
    log_std = torch.zeros(1)
    raw = torch.zeros_like(mean)
    ratios = torch.tensor([1.5, 0.5, 1.5])
    old = normal_logprob(mean, log_std, raw) - ratios.log()
    advantages = torch.tensor([1.0, -1.0, 1.0])
    weights = torch.tensor([1.0, 0.5, 0.0], requires_grad=True)
    values = torch.zeros(3, requires_grad=True)
    returns = torch.tensor([0.0, 0.0, 3.0])
    loss = ppo_loss(
        mean,
        log_std,
        raw,
        old,
        advantages,
        values,
        returns,
        clip_range=0.2,
        value_coef=0.5,
        entropy_coef=0.0,
        weights=weights,
    )
    assert_close(loss["ratio"], ratios)
    assert_close(loss["policy_loss"], torch.tensor(-(1.2 - 0.5 * 0.8) / 3))
    assert_close(loss["value_loss"], torch.tensor(3.0))
    assert_close(loss["clip_fraction"], torch.tensor(0.5))
    loss["loss"].backward()
    assert weights.grad is None
    assert values.grad[-1] != 0


def test_advantage_normalization_uses_rollout_wide_moments():
    advantages = torch.tensor([1.0, 3.0, 2.0], requires_grad=True)
    weights = torch.tensor([0.5, 0.5, 0.0])
    weighted = normalize_advantages(advantages, weights)
    assert_close(weighted, torch.tensor([-1.0, 1.0, 0.0]))
    assert not weighted.requires_grad
    unweighted = normalize_advantages(advantages)
    assert_close(unweighted.mean(), torch.zeros(()))
    assert_close(unweighted.square().mean(), torch.ones(()))
