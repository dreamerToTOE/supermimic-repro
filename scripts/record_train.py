"""Run SuperMimic's train.main with local R0 evidence around the official calls."""

from __future__ import annotations

import functools
import json
import math
import os
import shutil
import sys
import time
from contextlib import contextmanager
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

started = time.perf_counter()
out = Path(os.environ["R0_RUN"]).resolve()
records = (out / "phases.jsonl").open("a", buffering=1)
counts: Counter[str] = Counter()
phase_seconds: Counter[str] = Counter()
step = -1
r1_method = os.environ.get("R1_METHOD")
r1_limit_s = float(os.environ.get("R1_LIMIT_SECONDS", "0"))
r1_wall_option = os.environ.get("R1_SAVE_WALL_SECONDS")
r1_wall_s = float(r1_wall_option) if r1_wall_option is not None else None
if r1_wall_s is not None and (not math.isfinite(r1_wall_s) or r1_wall_s <= 0):
    raise ValueError("R1_SAVE_WALL_SECONDS must be positive and finite")
r1_online_wall_saves = r1_wall_s is not None and r1_method in {"A", "B", "C"}


def record(event, **fields):
    row = {
        "event": event,
        "utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": time.perf_counter() - started,
        "iteration": step,
        **fields,
    }
    print(json.dumps(row, allow_nan=False), file=records)


record("python_entry", pid=os.getpid())
import torch  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.tracking.mdp.commands import MotionLoader  # noqa: E402
from supermimic.learners.learner_utils import CapturedUpdate  # noqa: E402
from supermimic.learners import policy_learner as policy_impl  # noqa: E402
from supermimic.learners.policy_learner import BpttPolicyLearner  # noqa: E402
from supermimic.learners.wm_learner import WorldModelLearner  # noqa: E402
from supermimic.replay_buffer import ReplayBuffer  # noqa: E402
from supermimic.runners import supermimic_runner as impl  # noqa: E402
from supermimic.scripts import train  # noqa: E402

record("imports_ready")
device = None
runner = None
checkpoint_dir = None
window = None
boundaries = set()
phase = "import"
diagnostic = os.environ.get("R0_DIAGNOSTIC") == "1"
eager_index = int(os.environ.get("R0_DIAGNOSTIC_EAGER_INDEX", "3"))
assert 1 <= eager_index <= 3
eager_profile = False
profile_events = []
imagination_start = None


def gpu_event():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


@contextmanager
def gpu_span(name, enabled):
    if not enabled:
        yield
        return
    start = gpu_event()
    try:
        yield
    except BaseException:
        profile_events.append((name + "_incomplete", start, gpu_event()))
        raise
    else:
        profile_events.append((name, start, gpu_event()))


def flush_profile():
    if not profile_events:
        return
    torch.cuda.synchronize(device)
    for label, first, last in profile_events:
        record("cuda_diagnostic", phase=label, duration_ms=first.elapsed_time(last))
    profile_events.clear()


def memory():
    if device is None or not str(device).startswith("cuda"):
        return {}
    free, _ = torch.cuda.mem_get_info(device)
    return {
        "device_free_bytes": free,
        "torch_allocated_bytes": torch.cuda.memory_allocated(device),
        "torch_reserved_bytes": torch.cuda.memory_reserved(device),
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def observe(owner, name, label, *, mark=False, profile=None):
    original = getattr(owner, name)

    @functools.wraps(original)
    def measured(*args, **kwargs):
        global phase
        before = time.perf_counter()
        previous = phase
        phase = label
        if mark:
            record(label + "_begin", **memory())
        try:
            profiling = diagnostic and profile is not None and profile()
            if profiling and label == "physical_env_step":
                torch.cuda.synchronize(device)
            with gpu_span(label, profiling):
                result = original(*args, **kwargs)
                if profiling and label == "physical_env_step":
                    torch.cuda.synchronize(device)
        except BaseException as error:
            record(
                "phase_error", phase=label, type=type(error).__name__, error=str(error)
            )
            raise
        wall = time.perf_counter() - before
        counts[label] += 1
        phase_seconds[label] += wall
        if mark:
            record(label + "_end", wall_s=wall, **memory())
        phase = previous
        return result

    setattr(owner, name, measured)


observe(train, "create_env", "assets_and_env", mark=True)
observe(MotionLoader, "__init__", "motion_asset_load", mark=True)
observe(impl.SuperMimicRunner, "_init_common", "runner_reset_replay_wm", mark=True)
observe(impl.SuperMimicRunner, "_init_policy", "policy_construction", mark=True)
observe(impl.SuperMimicRunner, "_init_wandb", "wandb_init", mark=True)
observe(impl.SuperMimicRunner, "_cleanup", "cleanup", mark=True)
observe(ReplayBuffer, "__init__", "replay_allocation", mark=True)
observe(
    ReplayBuffer,
    "sample",
    "replay_sample",
    profile=lambda: counts["wm_updates"] < 6,
)
observe(
    ReplayBuffer,
    "sample_causal",
    "replay_causal_sample",
    profile=lambda: counts["wm_updates"] < 6,
)
observe(
    RslRlVecEnvWrapper, "step", "physical_env_step", profile=lambda: 12 <= step < 22
)
observe(
    policy_impl.ActorCriticPolicyLearner,
    "_fit_critic",
    "critic_eager",
    profile=lambda: eager_profile,
)
observe(impl.Logger, "log", "logger_blocking")


class MeasuredUploader(impl.ThreadPoolExecutor):
    def submit(self, fn, /, *args, **kwargs):
        future = super().submit(fn, *args, **kwargs)
        observe(future, "result", "checkpoint_upload_wait", mark=True)
        return future


observe(MeasuredUploader, "shutdown", "checkpoint_uploader_shutdown", mark=True)
impl.ThreadPoolExecutor = MeasuredUploader


def boundary(index):
    global window
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    now = time.perf_counter()
    if window:
        first, before, saved_counts, saved_seconds = window
        record(
            "steady_window",
            start_iter=first,
            end_iter_exclusive=index,
            wall_s=now - before,
            real_control_steps=(index - first) * runner.env.num_envs,
            counts=dict(counts - saved_counts),
            phase_host_seconds=dict(phase_seconds - saved_seconds),
            **memory(),
        )
    window = index, now, counts.copy(), phase_seconds.copy()


original_cli = train.tyro.cli


def cli(*args, **kwargs):
    parsed = original_cli(*args, **kwargs)
    if isinstance(parsed, train.TrainConfig):
        (out / "parsed-config.json").write_text(
            json.dumps(asdict(parsed), indent=2, default=repr) + "\n"
        )
    return parsed


train.tyro.cli = cli
original_create_log_dir = impl.SuperMimicRunner._create_log_dir


def create_log_dir(self):
    global runner, checkpoint_dir, boundaries
    runner = self
    log_dir = original_create_log_dir(self)
    checkpoint_dir = log_dir.resolve()
    config = {
        "task": self.task_id,
        "device": self.device,
        "env_cfg": asdict(self.env.cfg),
        "runner_cfg": asdict(self.cfg),
    }
    if r1_method:
        config["comparison_method"] = r1_method
        if r1_online_wall_saves:
            config["checkpoint_schedule"] = {
                "wall_interval_s": r1_wall_s,
                "wall_limit_s": r1_limit_s or None,
                "step_interval": self.cfg.save_interval,
                "step_label": "completed_outer_steps",
                "physical_interval_boundary": "native_post_learner_plus_one_step",
            }
        if hasattr(self.policy_learner, "ppo"):
            config["ppo_cfg"] = asdict(self.policy_learner.ppo)
            config["ppo_actor_critic_dtype"] = "float32"
            config["ppo_actor_matmul_precision"] = "ieee"
            config["ppo_log_std_bounds"] = [-5.0, 2.0]
    (out / "effective-config.json").write_text(
        json.dumps(config, indent=2, default=repr) + "\n"
    )
    if os.environ.get("R0_STEADY_WINDOW"):
        width = int(os.environ["R0_STEADY_WINDOW"])
        first = int(os.environ.get("R0_STEADY_START", self.cfg.buffer_size))
        assert self.cfg.buffer_size <= first < self.cfg.max_iterations - 2 * width
        boundaries = {first + n * width for n in range(3)}
    record(
        "run_config",
        checkpoint_dir=str(checkpoint_dir),
        envs=self.env.num_envs,
        motion_clips=len(self.motion.motion_names),
        motion_frames=self.motion.time_step_total,
        diagnostic=diagnostic,
        diagnostic_eager_index=eager_index if diagnostic else None,
        seed=self.env.cfg.seed,
        max_iterations=self.cfg.max_iterations,
        steady_boundaries=sorted(boundaries),
        **memory(),
    )
    return log_dir


impl.SuperMimicRunner._create_log_dir = create_log_dir
original_setup_device = train.setup_device


def setup_device(request):
    global device
    device = str(original_setup_device(request))
    record("device", device=device, **memory())
    return device


train.setup_device = setup_device
original_step = impl.SuperMimicRunner.step
original_ratio = impl.Ratio.__call__


def collect(self):
    global step, phase
    step += 1
    if step in boundaries:
        boundary(step)
    phase = "collection"
    before = time.perf_counter()
    result = original_step(self)
    if diagnostic:
        flush_profile()
    counts["real_control_steps"] += result
    phase_seconds["collection"] += time.perf_counter() - before
    if (
        step == 0
        or self.replay_buffer.num_transitions == self.cfg.buffer_size == step + 1
    ):
        record(
            "collection_milestone",
            real_control_steps=counts["real_control_steps"],
            replay_filled_rows=self.replay_buffer.num_transitions,
            **memory(),
        )
    return result


def ratio(self, index):
    repeats = original_ratio(self, index)
    counts["scheduled_pairs"] += repeats
    return repeats


impl.SuperMimicRunner.step = collect
impl.Ratio.__call__ = ratio
original_call = CapturedUpdate.__call__


def capture(self, inputs):
    global eager_profile, imagination_start
    label = type(getattr(self._fn, "__self__", None)).__name__
    entering = self._graph is None and self._warmup == 0 and device.startswith("cuda")
    if entering:
        record("capture_begin", learner=label, **memory())
    eager_profile = (
        diagnostic and self._warmup == 4 - eager_index and device.startswith("cuda")
    )
    try:
        with gpu_span(label + "_eager_update", eager_profile):
            result = original_call(self, inputs)
    except torch.OutOfMemoryError:
        if imagination_start is not None:
            profile_events.append(
                ("imagination_forward_incomplete", imagination_start, gpu_event())
            )
            imagination_start = None
        raise
    finally:
        eager_profile = False
        if diagnostic:
            flush_profile()
    if self._graph is not None:
        counts[label + "_graph_replays"] += 1
        if entering:
            record("capture_and_first_replay_complete", learner=label, **memory())
    return result


CapturedUpdate.__call__ = capture

if diagnostic:
    original_train_batch = BpttPolicyLearner._train_batch
    original_optimize = policy_impl._optimize_step

    def train_batch(self, batch):
        global imagination_start
        if eager_profile:
            imagination_start = gpu_event()
        return original_train_batch(self, batch)

    def optimize(optimizers, *args, **kwargs):
        global imagination_start
        actor = imagination_start is not None
        if actor:
            profile_events.append(
                ("imagination_forward", imagination_start, gpu_event())
            )
            imagination_start = None
        with gpu_span("actor_bptt_optimizer", actor):
            return original_optimize(optimizers, *args, **kwargs)

    BpttPolicyLearner._train_batch = train_batch
    policy_impl._optimize_step = optimize


def learner(owner, kind):
    original = owner.update

    @functools.wraps(original)
    def update(self, *args):
        global phase
        phase = kind
        start = time.perf_counter()
        record(kind + "_begin", **memory())
        result = original(self, *args)
        wall = time.perf_counter() - start
        values = torch.stack([value.detach() for value in result.values()]).tolist()
        metrics = dict(zip(result, values, strict=True))
        if not all(math.isfinite(value) for value in metrics.values()):
            record(
                "nonfinite",
                learner=kind,
                metrics={name: str(value) for name, value in metrics.items()},
            )
            raise FloatingPointError(f"{kind} produced a non-finite metric")
        counts[kind + "_updates"] += 1
        counts[kind + "_minibatches"] += self.cfg.num_batches
        phase_seconds[kind] += wall
        if kind == "actor_bptt" and hasattr(self, "critic"):
            counts["critic_minibatches"] += 20 * self.cfg.num_batches
        if r1_method and kind == "actor_bptt":
            counts["imagined_control_steps"] += (
                self.cfg.batch_size * self.cfg.horizon * self.cfg.num_batches
            )
        if kind == "ppo_wm":
            counts["imagined_control_steps"] = self.imagined_steps
            counts["ppo_actor_minibatches"] = self.optimizer_steps
            counts["critic_minibatches"] = self.optimizer_steps
            if metrics["Policy/old_ratio_max_error"] > 0.001:
                raise RuntimeError("PPO old log probability changed before optimization")
        record(kind + "_end", wall_s=wall, metrics=metrics, **memory())
        return result

    owner.update = update


learner(WorldModelLearner, "wm")
learner(BpttPolicyLearner, "actor_bptt")
original_save = torch.save


def save(state, destination, *args, **kwargs):
    global phase
    path = Path(destination) if isinstance(destination, (str, Path)) else None
    if path is None or path.resolve().parent != checkpoint_dir:
        return original_save(state, destination, *args, **kwargs)
    phase = "checkpoint"
    start = time.perf_counter()
    result = original_save(state, destination, *args, **kwargs)
    wall = time.perf_counter() - start
    phase_seconds["checkpoint_serialization"] += wall
    record("checkpoint_file", filename=path.name, wall_s=wall, **memory())
    # At formal step zero the genuine pre-collection state is already archived.
    if path.name == "critic.pt" and not (r1_online_wall_saves and step == 0):
        start = time.perf_counter()
        label = step + 1 if r1_online_wall_saves else step
        target = out / "checkpoints" / f"step-{label:06d}"
        snapshot = target.with_name(target.name + ".partial") if r1_method else target
        snapshot.mkdir(parents=True)
        for file in ("world_model.pt", "actor.pt", "critic.pt"):
            shutil.copyfile(checkpoint_dir / file, snapshot / file)
        shutil.copyfile(out / "effective-config.json", snapshot / "effective-config.json")
        if r1_method == "B":
            save_r1_ppo_policy(snapshot)
        if r1_online_wall_saves:
            save_r1_sampler(snapshot)
        if snapshot != target:
            snapshot.rename(target)
        wall = time.perf_counter() - start
        phase_seconds["local_archive_copy"] += wall
        record("checkpoint_archived", path=str(target), wall_s=wall, **memory())
    return result


torch.save = save


def save_r1_ppo_policy(target):
    original_save({"log_std": runner.policy_learner.log_std.detach()}, target / "ppo-policy.pt")


def save_r1_sampler(target):
    sampler = runner._sampler
    if sampler is not None:
        original_save(
            {
                "probabilities": runner.motion_cmd._external_probs,
                "value": sampler.value,
                "count": sampler.count,
            },
            target / "sampling-distribution.pt",
        )


def archive_r1_checkpoint(label, *, endpoint=False):
    target = out / "checkpoints" / f"step-{label:06d}"
    if not target.exists():
        began = time.perf_counter()
        stage = target.with_name(target.name + ".partial")
        stage.mkdir(parents=True)
        original_save(runner._wm.bundle(), stage / "world_model.pt")
        original_save(runner.policy_learner.actor.state_dict(), stage / "actor.pt")
        original_save(runner.policy_learner.critic.state_dict(), stage / "critic.pt")
        shutil.copyfile(out / "effective-config.json", stage / "effective-config.json")
        if r1_method == "B":
            save_r1_ppo_policy(stage)
        if r1_online_wall_saves:
            save_r1_sampler(stage)
        stage.rename(target)
        wall = time.perf_counter() - began
        phase_seconds["checkpoint_serialization"] += wall
        record("checkpoint_archived", path=str(target), endpoint=endpoint, wall_s=wall, **memory())
    return target


def archive_r1_endpoint():
    if runner is not None and r1_method in {"B", "C"} and not r1_online_wall_saves:
        archive_r1_checkpoint(step, endpoint=True)


def formal_r1_iterations(count):
    """Observe completed boundaries of the pinned native B/C loop."""
    next_wall = r1_wall_s
    policy = "ppo_wm" if r1_method == "B" else "actor_bptt"

    def checkpoint(label, triggers, boundary_s, step_target=None):
        nonlocal next_wall
        target = archive_r1_checkpoint(label)
        elapsed = time.perf_counter() - started
        wall_targets = []
        while elapsed >= next_wall:
            wall_targets.append(next_wall)
            next_wall += r1_wall_s
        if wall_targets:
            triggers.append("wall_interval")
        stopped = bool(r1_limit_s and elapsed >= r1_limit_s)
        if stopped:
            triggers.append("wall_limit")
        record(
            "checkpoint_boundary",
            path=str(target),
            outer_steps=label,
            physical_steps=counts["real_control_steps"],
            boundary_elapsed_s=boundary_s,
            triggers=triggers,
            step_target_physical_steps=step_target,
            wall_targets_s=wall_targets,
            policy_updates=counts[policy + "_updates"],
            wm_updates=counts["wm_updates"],
            imagined_steps=counts["imagined_control_steps"],
        )
        if stopped:
            record("wall_budget_reached", real_control_steps=counts["real_control_steps"])
        return stopped

    if checkpoint(0, ["initial"], time.perf_counter() - started, step_target=0):
        return
    for iteration in range(count):
        yield iteration
        elapsed = time.perf_counter() - started
        step_due = iteration > 0 and iteration % runner.cfg.save_interval == 0
        final = iteration + 1 == count
        wall_stop = r1_limit_s and elapsed >= r1_limit_s
        if step_due or final or wall_stop or elapsed >= next_wall:
            triggers = ["step_interval"] if step_due else []
            if final:
                triggers.append("iteration_limit")
            step_target = iteration * runner.env.num_envs if step_due else None
            if checkpoint(iteration + 1, triggers, elapsed, step_target=step_target):
                break


if r1_method:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    record("comparison_method", method=r1_method, wall_limit_s=r1_limit_s or None)
    if r1_method == "A":
        from comparison.src.ppo_sim import PpoSimCfg, PpoSimRunner

        train.SuperMimicRunner = functools.partial(
            PpoSimRunner, emit=record, out=out, max_train_seconds=r1_limit_s or None,
            started_at=started,
        )
        if r1_online_wall_saves:
            train.SuperMimicRunner = functools.partial(
                train.SuperMimicRunner, ppo_cfg=PpoSimCfg(save_wall_interval_s=r1_wall_s),
                record_checkpoint_boundaries=True,
            )
    elif r1_method == "B":
        from comparison.src.ppo_wm import PpoWorldModelLearner

        learner(PpoWorldModelLearner, "ppo_wm")
        impl.ActorCriticPolicyLearner = PpoWorldModelLearner
    elif r1_method in {"D-pool", "D-PPO", "D-BPTT"}:
        from comparison.src.frozen_wm import runner_class

        train.SuperMimicRunner = runner_class(
            {"D-pool": "capture", "D-PPO": "ppo", "D-BPTT": "bptt"}[r1_method],
            checkpoint=Path(os.environ["R1_WM_CHECKPOINT"]).resolve(),
            pool=Path(os.environ["R1_START_POOL"]).resolve(),
            sample_seed=int(os.environ.get("R1_POOL_SEED", "0")),
            pool_steps=int(os.environ.get("R1_POOL_STEPS", "16")),
            max_seconds=r1_limit_s or None,
        )
    elif r1_method != "C":
        raise ValueError(f"Unknown comparison method {r1_method!r}")

    if r1_method in {"B", "C"} and (r1_limit_s or r1_online_wall_saves):
        # Stop only between complete iterations, including the last optimizer and save.
        def bounded_range(count):
            for iteration in range(count):
                if iteration and time.perf_counter() - started >= r1_limit_s:
                    record("wall_budget_reached", real_control_steps=counts["real_control_steps"])
                    break
                yield iteration

        def capped_range(count):
            if runner is not None and step == -1 and count == runner.cfg.max_iterations:
                if r1_online_wall_saves:
                    return formal_r1_iterations(count)
                return bounded_range(count)
            return range(count)

        impl.range = capped_range

try:
    train.main()
    archive_r1_endpoint()
except BaseException as error:
    record(
        "failed",
        phase=phase,
        type=type(error).__name__,
        error=str(error),
        counts=dict(counts),
    )
    raise
else:
    record(
        "complete",
        counts=dict(counts),
        phase_host_seconds=dict(phase_seconds),
        **memory(),
    )
