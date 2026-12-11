import torch
from tensordict import TensorDict
from torch import nn

from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg

from comparison.src.ppo_wm import PpoWorldModelCfg, PpoWorldModelLearner


class ToyActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(nn.Linear(2, 1))

    def forward(self, obs):
        return self.decoder(obs["history"])


class ToyWorldModel:
    max_step_reward = 0.1

    def __init__(self):
        self.dynamics = nn.Linear(3, 2)
        self.representation = nn.Identity()
        self.representation.dt = 0.02

    def reset(self, start):
        self.state = start["state"]
        return self.observations()

    def observations(self):
        return TensorDict(
            {"critic": self.state, "history": self.state, "goal_motion": self.state},
            device=self.state.device, batch_size=[len(self.state)],
        )

    def step(self, action):
        self.state = self.dynamics(torch.cat((self.state, action), dim=-1))
        return self.observations(), 0.1 * (-self.state.square().sum(-1)).exp(), self.state[:, 0].sigmoid()


def test_fixed_model_ppo_updates_only_policy_and_critic():
    torch.manual_seed(0)
    actor = ToyActor()
    critic = nn.Linear(2, 1)
    wm = ToyWorldModel()
    learner = PpoWorldModelLearner(
        actor, critic, wm, ActorCriticPolicyLearnerCfg(batch_size=4, horizon=3),
        ppo=PpoWorldModelCfg(epochs=2, minibatches=2),
    )
    start = TensorDict({"state": torch.randn(4, 2, requires_grad=True)}, batch_size=[4])
    rollout = learner.collect_rollout(start)
    assert all(not tensor.requires_grad for tensor in rollout.values())
    orig_actor = actor.decoder[-1].weight.detach().clone()
    orig_critic = critic.weight.detach().clone()
    orig_wm = wm.dynamics.weight.detach().clone()
    original_log_std = learner.log_std.detach().clone()
    metrics = learner.update([start])
    assert all(torch.isfinite(metric) for metric in metrics.values())
    assert metrics["Policy/old_ratio_max_error"].item() == 0.0
    assert not torch.equal(actor.decoder[-1].weight, orig_actor)
    assert not torch.equal(critic.weight, orig_critic)
    assert not torch.equal(learner.log_std, original_log_std)
    assert torch.equal(wm.dynamics.weight, orig_wm)
    assert wm.dynamics.weight.grad is None
    assert start["state"].grad is None
    assert (learner.updates, learner.imagined_steps, learner.optimizer_steps) == (1, 12, 4)
