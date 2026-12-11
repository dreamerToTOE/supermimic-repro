"""Measure six locked SuperMimic forward paths in fresh processes.

Each repeat sums completed synchronized short blocks at the same control rate.
The block's reset and validation run outside timing. A physical block starts in
the native training environment with the uniform motion sampler. A WM block
starts from valid simulator states and tiles the seed rows at large batches.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
from time import perf_counter


BATCHES = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
MODES = ("physics", "sim", "dynamics", "wm", "actor_sim", "actor_wm")
PHYSICAL = {"physics", "sim", "actor_sim"}
ACTOR = {"actor_sim", "actor_wm"}
TASK = "SuperMimic-GenCoord-G1"
OOM = re.compile(
    r"out of memory|CUDA_ERROR_OUT_OF_MEMORY|CUDA_ERROR_MEMORY_ALLOCATION|"
    r"Warp CUDA error 2\b|std::bad_alloc",
    re.IGNORECASE,
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="C endpoint directory")
    parser.add_argument("--motion-file", required=True, help="Comma-separated absolute NPZ files")
    parser.add_argument("--out-dir", required=True, type=Path, help="New evidence directory")
    parser.add_argument("--batches", nargs="+", type=int, default=BATCHES)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--seconds", type=float, default=1.0, help="Minimum measured seconds per repeat")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=32, help="Matched short rollout before unmeasured reset")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--point-timeout", type=float, default=600)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--point", nargs=2, metavar=("BATCH", "MODE"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        min(args.batches) < 1 or args.repeats < 1 or args.horizon < 1
        or not math.isfinite(args.seconds) or args.seconds <= 0
        or not math.isfinite(args.point_timeout) or args.point_timeout <= 0
    ):
        parser.error("Batches, repeats, horizon, seconds, and timeout must be positive")
    if args.device == "cuda:0" and (args.seconds < 1 or args.repeats < 3):
        parser.error("GPU points require at least three repeats of at least one second")
    if len(set(args.batches)) != len(args.batches) or len(set(args.modes)) != len(args.modes):
        parser.error("Benchmark batch and mode selections must be unique")
    motions = [Path(name) for name in args.motion_file.split(",")]
    if any(not path.is_absolute() or not path.is_file() or path.suffix != ".npz" for path in motions):
        parser.error("Specify existing absolute NPZ files without wildcards")
    args.motions = motions
    args.checkpoint = args.checkpoint.resolve()
    expected = ("actor.pt", "world_model.pt", "effective-config.json")
    if any(not (args.checkpoint / filename).is_file() for filename in expected):
        parser.error("Checkpoint needs actor.pt, world_model.pt and effective-config.json")
    return args


def build_point(args, batch, mode):
    """Construct only the model and physics state required for the active scope."""
    import torch
    from tensordict import TensorDict

    import supermimic.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from supermimic.envs.world_model_env import WorldModelEnv
    from supermimic.representations import extract_actor_goal
    from supermimic.runners.run_config import load_runner_cfg
    from supermimic.runners.supermimic_runner import build_actor, build_world_model
    from supermimic.scripts.train_utils import create_env
    from supermimic.tasks.task_spec import build_actor_obs_td, resolve_task_specs

    native = mode in PHYSICAL
    cuda = args.device.startswith("cuda")
    start_rows = batch if native else min(batch, 64)
    cfg = load_runner_cfg(json.loads((args.checkpoint / "effective-config.json").read_text()))
    if (cfg.representation, cfg.actor_obs, cfg.history_length) != ("gencoord", "rep_state", 1):
        raise ValueError("Expected the frozen GenCoord rep_state, history 1 runner")

    env_cfg = load_env_cfg(TASK, play=False)
    env_cfg.seed = args.seed
    env_cfg.commands["motion"].motion_file = [str(path) for path in args.motions]
    # A fresh benchmark has no reward-adaptive training state.
    env_cfg.commands["motion"].sampling_mode = "uniform"
    env = create_env(env_cfg, start_rows, args.device)
    raw = env.unwrapped
    command = raw.command_manager.get_term("motion")
    action = torch.zeros((batch, env.num_actions), device=args.device, dtype=torch.float32)
    info = {
        "control_dt": raw.step_dt,
        "physics_dt": raw.physics_dt,
        "physics_substeps": raw.cfg.decimation,
        "motion_sampling": "uniform",
        "physical_start_rows": start_rows,
        "motion_clips": len(command.motion.motion_names),
        "action_dtype": str(action.dtype),
        "state_dtype": "torch.float32",
        "actor_matmul": "BF16 autocast" if cuda and mode in ACTOR else ("FP32" if mode in ACTOR else None),
        "dynamics_matmul": "BF16 internal autocast" if cuda and not native else ("FP32" if not native else None),
        "torch_fp32_matmul_precision": torch.backends.cuda.matmul.fp32_precision if cuda else None,
        "warp_step_graph": bool(raw.sim.use_cuda_graph and raw.sim.step_graph is not None) if native else None,
        "torch_compile_actor": cuda and mode in ACTOR,
        "torch_compile_dynamics": cuda and mode == "dynamics",
        "torch_compile_wm_step": cuda and mode in {"wm", "actor_wm"},
        "fixed_action": "zero raw joint target residual" if mode not in ACTOR else None,
    }
    if not math.isclose(raw.step_dt, 0.02) or not math.isclose(raw.physics_dt, 0.005):
        raise ValueError("Benchmark requires the locked 50 Hz control and 200 Hz physics")

    if mode not in {"physics", "sim"}:
        wm = build_world_model(cfg, env, args.device)
        if not native:
            wm.load_bundle(torch.load(args.checkpoint / "world_model.pt", map_location="cpu", weights_only=True))
            wm.dynamics.eval()
            wm.representation.eval()
    if mode in ACTOR:
        actor = build_actor(cfg, wm, args.device)
        actor.load_state_dict(torch.load(args.checkpoint / "actor.pt", map_location="cpu", weights_only=True))
        actor.set_slot_mix({"motion": 1.0})
        actor.eval()
        if cuda:
            actor = torch.compile(actor)

        def mean(inputs):
            with torch.autocast("cuda", torch.bfloat16, enabled=cuda):
                return actor(inputs.select("history", "goal_motion")).float()

    if native:
        obs = None
        sim = raw.sim
        decimation = raw.cfg.decimation
        if mode == "actor_sim":
            representation = wm.representation
            context = wm.sim_context.read(raw)
            # The representation, not the unused dynamics weights, participates.
            del wm

        def reset():
            nonlocal obs
            obs, _ = env.reset()
            if mode == "physics":
                raw.action_manager.process_action(action)
                raw.action_manager.apply_action()
                raw.scene.write_data_to_sim()

        def step():
            nonlocal obs
            if mode == "physics":
                for _ in range(decimation):
                    sim.step()
            elif mode == "sim":
                obs, _, _, _ = env.step(action)
            else:
                state = representation.represent(obs["full_state"])
                sensor = representation.compute_actor_sensor(state, context, noisy=False)
                inputs = build_actor_obs_td(
                    {"motion": extract_actor_goal(obs["goal"])}, sensor.unsqueeze(1),
                )
                obs, _, _, _ = env.step(mean(inputs))

        def finite_fields():
            return (sim.data.qpos, sim.data.qvel)

        return reset, step, finite_fields, env.close, info

    observation, _ = env.reset()
    indices = torch.arange(batch, device=args.device) % start_rows
    start = TensorDict({
        "state": observation["full_state"][indices],
        "motion_time": command.time_steps[indices],
        "prev_action": raw.action_manager.action[indices],
        "sim_ctx": wm.sim_context.read(raw)[indices],
    }, batch_size=[batch])
    if mode == "dynamics":
        state0 = wm.representation.represent(start["state"])
        aux0 = wm.representation.extract_aux_state(start["state"])
        context = start["sim_ctx"]
        state = aux = None
        dynamics = torch.compile(wm.dynamics) if cuda else wm.dynamics

        def reset():
            nonlocal state, aux
            state, aux = state0, aux0

        def step():
            nonlocal state, aux
            aux, state = dynamics(state, action, aux, context)

        def finite_fields():
            return (state, aux)
    else:
        specs = resolve_task_specs(cfg.tasks, wm.representation, wm.num_goals, args.device)
        wm_env = WorldModelEnv(
            wm.dynamics, wm.representation, env, [ts for ts in specs if ts.name == "motion"],
            cfg.history_length, cfg.termination_softness,
        )
        wm_step = torch.compile(wm_env.step) if cuda else wm_env.step
        obs = reward = term_prob = None

        def reset():
            nonlocal obs
            obs = wm_env.reset(start)

        def step():
            nonlocal obs, reward, term_prob
            obs, reward, term_prob = wm_step(mean(obs) if mode == "actor_wm" else action)

        def finite_fields():
            return (wm_env.rep_state, wm_env.aux_state, reward, term_prob)

    env.close()
    return reset, step, finite_fields, lambda: None, info


def nvidia_memory(device_uuid: str | None) -> dict:
    if device_uuid is None:
        return {}
    device = subprocess.check_output(
        ["nvidia-smi", "-i", device_uuid, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    processes = subprocess.check_output(
        ["nvidia-smi", "-i", device_uuid, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    rows = csv.reader(processes.splitlines(), skipinitialspace=True)
    return {
        "device_sampled_mib": int(device.strip()),
        "process_sampled_mib": next((int(memory) for pid, memory in rows if int(pid) == os.getpid()), None),
    }


def measure(args, batch: int, mode: str) -> dict:
    import torch
    from mjlab.utils.torch import configure_torch_backends

    started = perf_counter()
    configure_torch_backends()
    cuda = args.device.startswith("cuda")
    device = torch.device(args.device)
    uuid = None
    if cuda:
        torch.cuda.set_device(device)
        assert torch.cuda.get_device_properties(device).name == "NVIDIA GeForce RTX 4090"
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        if not uuid.startswith("GPU-"):
            uuid = "GPU-" + uuid
    sync = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)
    result = {"batch": batch, "mode": mode, "device": args.device}
    with torch.inference_mode():
        reset, step, finite_fields, close, info = build_point(args, batch, mode)
        try:
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
            sync()
            built = perf_counter()
            reset()
            for _ in range(args.horizon):
                step()
            sync()
            warm_wall = perf_counter() - built

            def require_finite():
                if not all(torch.isfinite(values).all().item() for values in finite_fields()):
                    raise FloatingPointError(f"Nonfinite forward state in {mode} / {batch}")

            require_finite()
            samples = [nvidia_memory(uuid)]
            baseline = torch.cuda.memory_allocated(device) if cuda else None
            setup_peak = torch.cuda.max_memory_allocated(device) if cuda else None
            setup_reserved = torch.cuda.max_memory_reserved(device) if cuda else None
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            repeats = []
            for _ in range(args.repeats):
                elapsed = 0.0
                blocks = 0
                while elapsed < args.seconds:
                    reset()
                    sync()
                    start = perf_counter()
                    for _ in range(args.horizon):
                        step()
                    sync()
                    elapsed += perf_counter() - start
                    blocks += 1
                require_finite()
                samples.append(nvidia_memory(uuid))
                steps = args.horizon * blocks * batch
                repeats.append({
                    "blocks": blocks,
                    "control_steps": steps,
                    "active_seconds": elapsed,
                    "control_steps_per_s": steps / elapsed,
                })
            throughput = [row["control_steps_per_s"] for row in repeats]
            result.update(
                info,
                status="PASS",
                setup_seconds=built - started,
                warmup_seconds=warm_wall,
                total_point_seconds=perf_counter() - started,
                timed_horizon=args.horizon,
                repeats=repeats,
                median_control_steps_per_s=statistics.median(throughput),
                min_control_steps_per_s=min(throughput),
                max_control_steps_per_s=max(throughput),
                boundary_memory_samples=samples,
                torch_setup_peak_allocated_bytes=setup_peak,
                torch_setup_peak_reserved_bytes=setup_reserved,
                torch_allocated_baseline_bytes=baseline,
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
            )
            for field in ("device_sampled_mib", "process_sampled_mib"):
                values = [row[field] for row in samples if row.get(field) is not None]
                result["peak_" + field] = max(values) if values else None
        finally:
            close()
    return result


def write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


def run_worker(argv: list[str], log: Path, timeout: float) -> int:
    with log.open("wb") as output, subprocess.Popen(
        argv, stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
    ) as process:
        try:
            return process.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise


def run_sweep(args) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=False)
    logs = args.out_dir / "logs"
    logs.mkdir()
    write_json(args.out_dir / "config.json", {
        "task": TASK,
        "batches": args.batches,
        "modes": args.modes,
        "seed": args.seed,
        "device": args.device,
        "minimum_repeat_seconds": args.seconds,
        "repeats": args.repeats,
        "horizon": args.horizon,
        "point_timeout": args.point_timeout,
        "checkpoint_sha256": {
            name: sha256(args.checkpoint / name)
            for name in ("world_model.pt", "actor.pt", "effective-config.json")
        },
        "motions": [{"file": path.name, "sha256": sha256(path)} for path in args.motions],
    })
    rows = []
    with (args.out_dir / "points.jsonl").open("x", buffering=1) as all_points:
        for batch in args.batches:
            for mode in args.modes:
                name = f"{batch:05d}-{mode}"
                result = args.out_dir / f"{name}.json"
                log = logs / f"{name}.log"
                argv = [
                    sys.executable, str(Path(__file__).resolve()), "--point", str(batch), mode,
                    "--checkpoint", str(args.checkpoint), "--motion-file", args.motion_file,
                    "--out-dir", str(result), "--device", args.device, "--seconds", str(args.seconds),
                    "--repeats", str(args.repeats), "--horizon", str(args.horizon), "--seed", str(args.seed),
                ]
                before = perf_counter()
                print(f"BEGIN {name}", flush=True)
                try:
                    returncode = run_worker(argv, log, args.point_timeout)
                except subprocess.TimeoutExpired:
                    entry = {"status": "ERROR", "detail": f"point exceeded {args.point_timeout:g} seconds"}
                else:
                    if returncode == 0 and result.is_file():
                        entry = json.loads(result.read_text())
                    else:
                        with log.open("rb") as stream:
                            stream.seek(max(0, log.stat().st_size - 16000))
                            tail = stream.read().decode(errors="replace")
                        entry = {
                            "status": "NA_OOM" if OOM.search(tail) else "ERROR",
                            "returncode": returncode,
                            "detail": next((line for line in reversed(tail.splitlines()) if line.strip()), ""),
                        }
                entry.update(batch=batch, mode=mode, process_wall_seconds=perf_counter() - before, log=f"logs/{name}.log")
                print(json.dumps(entry, allow_nan=False), file=all_points)
                rows.append(entry)
                print(f"{entry['status']} {name}", flush=True)

    columns = (
        "batch", "mode", "status", "process_wall_seconds", "setup_seconds", "warmup_seconds",
        "median_control_steps_per_s", "min_control_steps_per_s", "max_control_steps_per_s",
        "physics_substeps", "actor_matmul", "dynamics_matmul", "warp_step_graph",
        "torch_compile_actor", "torch_compile_dynamics", "torch_compile_wm_step",
        "peak_device_sampled_mib", "peak_process_sampled_mib", "torch_allocated_baseline_bytes",
        "torch_setup_peak_allocated_bytes", "torch_setup_peak_reserved_bytes",
        "torch_peak_allocated_bytes", "torch_peak_reserved_bytes", "detail", "log",
    )
    with (args.out_dir / "summary.csv").open("x", newline="") as output:
        writer = csv.DictWriter(output, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return int(any(row["status"] == "ERROR" for row in rows))


if __name__ == "__main__":
    config = arguments()
    if config.point:
        n, scope = config.point
        write_json(config.out_dir, measure(config, int(n), scope))
    else:
        raise SystemExit(run_sweep(config))
