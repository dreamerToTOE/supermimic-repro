"""Isolate package import, GPU execution and initial G1 reset/step failures."""

import argparse
import importlib
import importlib.metadata as metadata
import sys
from pathlib import Path

PARSER = argparse.ArgumentParser(description=__doc__)
PARSER.add_argument(
    "stage", choices=("imports", "torch", "warp", "inductor", "graph", "g1")
)
PARSER.add_argument("motion", nargs="?", type=Path)
ARGS = PARSER.parse_args()
print(
    f"stage={ARGS.stage} python={sys.version} executable={sys.executable}", flush=True
)

if ARGS.stage == "imports":
    for package, module in [
        ("supermimic", "supermimic"),
        ("mjlab", "mjlab"),
        ("torch", "torch"),
        ("mujoco-core", "mujoco"),
        ("mujoco-warp", "mujoco_warp"),
        ("warp-lang", "warp"),
        ("wandb", "wandb"),
        ("triton", "triton"),
    ]:
        loaded = importlib.import_module(module)
        print(f"{package}=={metadata.version(package)} {loaded.__file__}", flush=True)
    for distribution in sorted(metadata.distributions(), key=lambda item: item.name):
        if distribution.name.startswith(("nvidia-", "cuda-")):
            print(f"{distribution.name}=={distribution.version}")
    sys.exit()

if ARGS.stage == "warp":
    import warp as wp

    @wp.kernel
    def square(data: wp.array(dtype=float)):
        i = wp.tid()
        data[i] = data[i] * data[i]

    wp.init()
    data = wp.full(64, value=3.0, dtype=float, device="cuda:0")
    wp.launch(square, dim=64, inputs=[data], device="cuda:0")
    wp.synchronize_device("cuda:0")
    assert (data.numpy() == 9).all()
    print("Warp GPU kernel passed")
    sys.exit()

import torch  # noqa: E402

print(f"torch={torch.__version__} runtime={torch.version.cuda}", flush=True)
if not torch.cuda.is_available():
    raise RuntimeError("torch.cuda.is_available() is false")
print(
    f"gpu={torch.cuda.get_device_name(0)} capability={torch.cuda.get_device_capability(0)} free,total={torch.cuda.mem_get_info()}",
    flush=True,
)
if ARGS.stage == "torch":
    x = torch.ones((128, 128), device="cuda:0")
    assert (x @ x).median().item() == 128
    torch.cuda.synchronize()
elif ARGS.stage == "inductor":
    compiled = torch.compile(lambda a: (a * 2 + 1).relu())
    x = torch.ones(4096, device="cuda:0")
    for _ in range(4):
        assert (compiled(x) == 3).all().item()
elif ARGS.stage == "graph":
    side = torch.cuda.Stream()
    x = torch.ones(4096, device="cuda:0")
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        x.add_(1)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        x.add_(1)
    graph.replay()
    graph.replay()
    assert (x == 4).all().item()
else:
    import supermimic.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from supermimic.scripts.train_utils import create_env, setup_device

    if ARGS.motion is None or not ARGS.motion.is_file():
        PARSER.error("g1 requires a local NPZ")
    cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=False)
    cfg.seed = 0
    cfg.commands["motion"].motion_file = str(ARGS.motion.resolve())
    cfg.commands["motion"].sampling_mode = "external"
    env = create_env(cfg, 64, setup_device("cuda:0"))
    try:
        obs, _ = env.reset()
        assert torch.isfinite(obs["full_state"]).all().item()
        for _ in range(3):
            obs, reward, _, _ = env.step(
                torch.zeros((env.num_envs, env.num_actions), device="cuda:0")
            )
            assert torch.isfinite(obs["full_state"]).all().item()
            assert torch.isfinite(reward).all().item()
        print(
            f"G1 dofs={env.num_actions} envs={env.num_envs} dt={env.unwrapped.step_dt} state={tuple(obs['full_state'].shape)}"
        )
    finally:
        env.close()
print(f"{ARGS.stage} GPU probe passed")
