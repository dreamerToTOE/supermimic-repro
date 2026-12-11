from dataclasses import asdict
import json
import os
from pathlib import Path

import pytest
import torch

from comparison.src.frozen_wm import _load_pool, _sha256, _start_indices, runner_class
from comparison.src.ppo_wm import PpoWorldModelCfg


def test_start_indices_use_shared_seed_independent_of_training_random_draws():
    ppo = torch.Generator(device="cpu").manual_seed(7)
    bptt = torch.Generator(device="cpu").manual_seed(7)
    for _ in range(2):
        ppo_indices = _start_indices(ppo, 12, 1, 8)
        torch.randn(20)
        bptt_indices = _start_indices(bptt, 12, 1, 8)
        assert torch.equal(ppo_indices, bptt_indices)


def test_pool_loader_rejects_modified_source_motion_or_payload(tmp_path):
    pool = tmp_path / "starts.pt"
    torch.save(
        {"state": torch.zeros(2, 71), "sim_ctx": torch.zeros(2, 33),
         "motion_time": torch.arange(2), "prev_action": torch.zeros(2, 29)},
        pool,
    )
    expected_source = {"actor.pt": "actor hash"}
    motions = [{"file": "walk1_subject1.npz", "sha256": "motion hash"}]
    metadata = {
        "source_sha256": expected_source,
        "motions": motions,
        "pool_sha256": _sha256(pool),
        "rows": 2,
    }
    pool.with_suffix(".pt.json").write_text(json.dumps(metadata))
    assert len(_load_pool(pool, expected_source, motions, "cpu")[0]) == 2
    with pytest.raises(ValueError, match="different source_sha256"):
        _load_pool(pool, {"actor.pt": "other checkpoint"}, motions, "cpu")
    with pytest.raises(ValueError, match="different motions"):
        _load_pool(pool, expected_source, [], "cpu")
    with pool.open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(ValueError, match="different pool_sha256"):
        _load_pool(pool, expected_source, motions, "cpu")


def test_frozen_branches_on_locked_g1_cpu(tmp_path, monkeypatch):
    from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
    from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
    from supermimic.scripts.train import TrainConfig
    from supermimic.scripts.train_utils import create_env, setup_device

    default_motion = "data/npz/walk1_subject1.npz"
    motion = Path(os.environ.get("R1_TEST_MOTION", default_motion)).resolve()
    if not motion.is_file():
        pytest.skip("Provide the verified walk1_subject1.npz path in R1_TEST_MOTION")
    if _sha256(motion) != "45585f94e0a47bc8ccb996c3a2fa0b6cbed8c4c503d023cb6247b10107aea242":
        pytest.fail("CPU fixture motion differs from the R1 archive hash")
    task = "SuperMimic-GenCoord-G1"
    setup_device("cpu")

    def make_env(sampling):
        env = TrainConfig.from_task(task).env
        env.seed = 0
        env.commands["motion"].motion_file = str(motion)
        env.commands["motion"].sampling_mode = "external" if sampling == "return" else sampling
        return create_env(env, 2, "cpu")

    def config(sampling):
        return SuperMimicRunnerCfg(
            dynamics_hidden_dims=(8, 8), actor_hidden_dims=(8, 8),
            critic_hidden_dims=(8, 8), latent_dim=4,
            max_iterations=2, save_interval=2, buffer_size=8, sampling_mode=sampling,
            policy=ActorCriticPolicyLearnerCfg(horizon=2, batch_size=4),
        )

    source = tmp_path / "original-c-fixture"
    source.mkdir()
    env, cfg = make_env("return"), config("return")
    try:
        fixture = SuperMimicRunner(env, cfg, task, device="cpu")
        torch.save(fixture._wm.bundle(), source / "world_model.pt")
        torch.save(fixture.policy_learner.actor.state_dict(), source / "actor.pt")
        torch.save(fixture.policy_learner.critic.state_dict(), source / "critic.pt")
        (source / "effective-config.json").write_text(json.dumps(
            {"task": task, "runner_cfg": asdict(cfg), "env_cfg": asdict(env.cfg)}, default=repr,
        ))
    finally:
        env.close()

    pool = tmp_path / "starts.pt"
    branch_proofs = {}
    for mode in ("capture", "ppo", "bptt"):
        work = tmp_path / mode
        work.mkdir()
        monkeypatch.chdir(work)
        sampling = "uniform" if mode == "capture" else "return"
        factory = runner_class(
            mode, checkpoint=source, pool=pool, pool_steps=35, sample_seed=3,
            ppo=PpoWorldModelCfg(epochs=1, minibatches=1),
        )
        branch_env = make_env(sampling)
        if mode != "capture":
            def reject_physical_step(*args, **kwargs):
                pytest.fail("A frozen branch attempted a physical training step")

            monkeypatch.setattr(branch_env, "step", reject_physical_step)
        factory(branch_env, config(sampling), task, device="cpu").run()
        if mode == "capture":
            metadata = json.loads(pool.with_suffix(".pt.json").read_text())
            assert metadata["real_control_steps"] == 70
            diagnostic = metadata["prediction_diagnostic"]
            assert diagnostic["test_depths"] == [1, 7, 32]
            first_motion = next(iter(diagnostic["motion_results"].values()))
            assert first_motion["1"]["uninterrupted_windows"] > 0
            assert first_motion["1"]["normalized_mse"] >= 0
            continue

        rows = [json.loads(line) for line in Path("frozen-wm.jsonl").read_text().splitlines()]
        initial = rows[1]
        updates = [row for row in rows if row["event"] == "policy_update"]
        assert len(updates) == 2
        assert all(row["training_physical_steps"] == 0 for row in updates)
        assert updates[-1]["imagined_control_steps"] == 16
        assert rows[-1]["wm_before_sha256"] == rows[-1]["wm_after_sha256"]
        assert rows[0]["actor_sha256"] != rows[-1]["actor_after_sha256"]
        assert rows[0]["critic_sha256"] != rows[-1]["critic_after_sha256"]
        final_actor = work / "checkpoints/step-000002/actor.pt"
        actor_state = torch.load(final_actor, weights_only=True, map_location="cpu")
        assert all(torch.isfinite(value).all() for value in actor_state.values())
        branch_proofs[mode] = (
            initial["fixed_input_actor_sha256"], initial["fixed_input_critic_sha256"],
            [row["start_indices_sha256"] for row in updates],
        )
    assert branch_proofs["ppo"] == branch_proofs["bptt"]
