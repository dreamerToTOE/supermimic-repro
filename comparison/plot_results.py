"""Plot archived R1 measurements from score_saved.py and benchmark_forward.py."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


METHODS = {
    "A": ("A  PPO-Sim", "#0072B2"),
    "B": ("B  PPO-WM-online", "#D55E00"),
    "C": ("C  SuperMimic-online", "#009E73"),
    "D-PPO": ("D  PPO", "#0072B2"),
    "D-BPTT": ("D  BPTT", "#009E73"),
}
MARKERS = {0: "o", 1: "^", 2: "s"}
MARKER_SIZES = {"A": 53, "B": 39, "C": 26, "D-PPO": 53, "D-BPTT": 26}
BENCHMARK_PAIRS = (
    (("physics", "MuJoCo Warp solver"), ("dynamics", "WM dynamics")),
    (("sim", "Full simulation"), ("wm", "Full WM step")),
    (("actor_sim", "Actor + simulation"), ("actor_wm", "Actor + WM")),
)
BENCHMARK_COLORS = ("#0072B2", "#D55E00")
STEP_AXES = {
    "train_physical_steps": ("Training physical control steps (million)", 1e6),
    "training_wall_s": ("Training wall time (min)", 60),
    "train_imagined_steps": ("Training imagined control steps (million)", 1e6),
    "policy_learner_wall_s": ("Cumulative learner time (min)", 60),
}
FROZEN_METRICS = (
    ("wm_eval_reward", "Discounted survival-weighted reward"),
    ("wm_eval_objective", "Reward plus critic bootstrap"),
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite, got {row[key]}")
    return value


def nonnegative(row, key):
    value = number(row, key)
    if value < 0:
        raise ValueError(f"{key} must be nonnegative, got {row[key]}")
    return value


def load_scores(paths, clips):
    physics, frozen, seeds = {}, {}, {}
    for path in paths:
        for row in read_csv(path):
            run, checkpoint, method = (row[key] for key in ("run", "checkpoint", "method"))
            key = run, checkpoint
            if method not in METHODS:
                raise ValueError(f"Unknown method {method!r} in {path}")
            if row.get("train_seed") not in (None, ""):
                seed = int(row["train_seed"])
                if run in seeds and seeds[run] != seed:
                    raise ValueError(f"Inconsistent seed for {run}")
                seeds[run] = seed
            if row["status"] == "PASS":
                expected_clips = 3 if method.startswith("D-") else clips
                if int(row["eval_clips"]) != expected_clips:
                    raise ValueError(f"{run}/{checkpoint} used a different evaluation clip count")
                if key in physics and physics[key] != row:
                    raise ValueError(f"Conflicting independent results for {run}/{checkpoint}")
                physics[key] = row
            if method.startswith("D-") and row.get("wm_eval_reward") not in (None, ""):
                retain_frozen(frozen, key, row)
    return physics, frozen, seeds


def retain_frozen(frozen, key, row):
    fields = ("train_imagined_steps", "policy_learner_wall_s", *(key for key, _ in FROZEN_METRICS))
    if key in frozen:
        previous = frozen[key]
        if row["method"] != previous["method"] or any(
            not math.isclose(number(row, field), number(previous, field), abs_tol=1e-9)
            for field in fields
        ):
            raise ValueError(f"Conflicting frozen checkpoints for {key[0]}/{key[1]}")
    frozen[key] = row


def load_frozen_logs(paths, frozen):
    for path in paths:
        seconds = 0.0
        names = {"ppo": "D-PPO", "bptt": "D-BPTT"}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event["event"] == "policy_update":
                    seconds += nonnegative(event, "learner_seconds")
                elif event["event"] == "checkpoint":
                    retain_frozen(frozen, (path.parent.name, f"step-{event['policy_updates']:06d}"), {
                        "method": names[event["mode"]],
                        "train_imagined_steps": event["imagined_control_steps"],
                        "policy_learner_wall_s": seconds,
                        **{key: event[key] for key, _ in FROZEN_METRICS},
                    })


def group_runs(points):
    runs = defaultdict(list)
    for (run, _checkpoint), row in points.items():
        runs[(row["method"], run)].append(row)
    return sorted(runs.items())


def seed_label(method, run, seeds, count):
    name, _ = METHODS[method]
    seed = seeds.get(run)
    if seed is None:
        return name if count == 1 else f"{name}  {run}"
    return f"{name}  seed {seed}"


def finish(fig, target):
    fig.savefig(target, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(target)


def plot_checkpoints(points, metrics, axes, seeds, title, target, thresholds=()):
    runs = group_runs(points)
    if not runs:
        return
    counts = {method: sum(group[0] == method for group, _ in runs) for method in METHODS}
    seed_attempts = defaultdict(int)
    for (method, run), _ in runs:
        seed_attempts[(method, seeds.get(run))] += 1
    fig, grid = plt.subplots(len(metrics), 2, figsize=(11.4, 3.8 * len(metrics)), squeeze=False)
    for row_index, (metric, ylabel) in enumerate(metrics):
        for col_index, xkey in enumerate(axes):
            ax = grid[row_index][col_index]
            xlabel, scale = STEP_AXES[xkey]
            for (method, run), rows in sorted(runs, key=lambda entry: -MARKER_SIZES[entry[0][0]]):
                seed = seeds.get(run)
                label = seed_label(method, run, seeds, counts[method])
                if seed is not None and seed_attempts[(method, seed)] > 1:
                    label += f"  ({run})"
                x = [nonnegative(point, xkey) / scale for point in rows]
                y = [number(point, metric) for point in rows]
                ax.scatter(
                    x, y, edgecolors=METHODS[method][1], marker=MARKERS.get(seed, "o"),
                    label=label, s=MARKER_SIZES[method], facecolors="none", linewidths=1.0,
                )
            for threshold in thresholds:
                ax.axhline(threshold, color="#637086", linewidth=0.8, linestyle="--", alpha=0.45)
            ax.set_xlabel(xlabel)
            if col_index == 0:
                ax.set_ylabel(ylabel)
            ax.grid(alpha=0.2)
            ax.margins(x=0.04, y=0.14)
    handles, labels = grid[0][0].get_legend_handles_labels()
    known_seeds = {seeds[run] for (_, run), _ in runs if run in seeds}
    fig.suptitle(title, fontsize=14, fontweight="bold", x=0.07, ha="left")
    fig.text(
        0.07, 0.895,
        f"Recorded checkpoint markers  •  {len(runs)} run(s)  •  "
        f"{len(known_seeds)} identified seed(s)",
        fontsize=9, color="#4F5B6D",
    )
    fig.legend(handles, labels, loc="lower center", ncol=min(3, len(labels)), frameon=False)
    legend_rows = (len(labels) + 2) // 3
    fig.tight_layout(rect=(0.015, (0.18 + 0.035 * legend_rows) / len(metrics), 1, 0.88))
    finish(fig, target)


def plot_benchmark(path, target, stage):
    rows = read_csv(path)
    if not rows:
        raise ValueError("Benchmark CSV has no recorded points")
    batches = sorted({int(row["batch"]) for row in rows})
    fields = {(int(row["batch"]), row["mode"]): row for row in rows}
    scopes = {mode for pair in BENCHMARK_PAIRS for mode, _ in pair}
    if len(fields) != len(rows) or min(batches) < 1 or any(mode not in scopes for _, mode in fields):
        raise ValueError("Benchmark CSV needs distinct positive batch and known mode pairs")
    fig, grid = plt.subplots(len(BENCHMARK_PAIRS), 2, figsize=(11.4, 10.1))
    for index, pair in enumerate(BENCHMARK_PAIRS):
        throughput_ax, memory_ax = grid[index]
        for method, ((mode, label), color) in enumerate(zip(pair, BENCHMARK_COLORS, strict=True)):
            marker = ("o", "s")[method]
            group = [(batch, fields[batch, mode]) for batch in batches if (batch, mode) in fields]
            if not group:
                continue
            measured = [(batch, row) for batch, row in group if row["status"] == "PASS"]
            if measured:
                x = [batch for batch, _ in measured]
                medians, lows, highs = (
                    [nonnegative(row, column) for _, row in measured]
                    for column in ("median_control_steps_per_s", "min_control_steps_per_s", "max_control_steps_per_s")
                )
                if any(not 0 < low <= mid <= high for low, mid, high in zip(lows, medians, highs, strict=True)):
                    raise ValueError(f"Invalid throughput repeat range for {mode}")
                low_errors = [mid - low for low, mid in zip(lows, medians, strict=True)]
                high_errors = [high - mid for high, mid in zip(highs, medians, strict=True)]
                throughput_ax.errorbar(
                    x, medians, yerr=[low_errors, high_errors],
                    linestyle="none", marker=marker, color=color, capsize=3, label=label,
                )
                mem = [
                    (batch, nonnegative(row, "peak_process_sampled_mib") / 1024)
                    for batch, row in measured if row.get("peak_process_sampled_mib") not in (None, "")
                ]
                if mem:
                    mem_x, mem_y = zip(*mem, strict=True)
                    memory_ax.scatter(mem_x, mem_y, marker=marker, color=color, label=label)
            else:
                throughput_ax.scatter([], [], marker=marker, color=color, label=label)
            for batch, row in group:
                if row["status"] != "PASS":
                    tag = "OOM" if row["status"] == "NA_OOM" else row["status"]
                    for ax in (throughput_ax, memory_ax):
                        ax.annotate(
                            tag, (batch, 0.037 + 0.075 * method),
                            xycoords=ax.get_xaxis_transform(),
                            fontsize=7, ha="center", color=color, fontweight="bold",
                        )
        throughput_ax.set_yscale("log")
        throughput_ax.set_ylabel("Control steps/s")
        memory_ax.set_ylabel("Peak process VRAM sample (GiB)")
        if throughput_ax.get_legend_handles_labels()[0]:
            throughput_ax.legend(loc="upper left", frameon=False, fontsize=8)
        for ax in grid[index]:
            ax.set_xscale("log", base=2)
            ax.set_xticks(batches, labels=[str(batch) for batch in batches])
            ax.set_xlim(batches[0] / 1.3, batches[-1] * 1.3)
            ax.grid(alpha=0.2)
        memory_ax.yaxis.set_major_formatter(ScalarFormatter())
    for ax in grid[-1]:
        ax.set_xlabel("Policy or simulator batch")
    fig.suptitle(f"R1 {stage}  |  Forward throughput and memory", fontsize=14, fontweight="bold",
                 x=0.07, ha="left")
    fig.text(
        0.07, 0.935,
        "Whiskers span repeat throughput. VRAM comes from NVIDIA process samples.",
        fontsize=9, color="#4F5B6D",
    )
    fig.tight_layout(rect=(0.02, 0.015, 1, 0.92))
    finish(fig, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=str.upper, choices=("S2", "S3", "S4"), required=True)
    parser.add_argument("--scores", type=Path, nargs="+", default=[], metavar="EVAL_CHECKPOINTS_CSV")
    parser.add_argument("--frozen-logs", type=Path, nargs="+", default=[], metavar="FROZEN_WM_JSONL")
    parser.add_argument("--benchmark", type=Path, metavar="M_SUMMARY_CSV")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not (args.scores or args.frozen_logs or args.benchmark):
        parser.error("Supply independent scores, frozen model logs, or a benchmark summary")

    clips = 3 if args.stage == "S2" else 40
    physical, frozen, seeds = load_scores(args.scores, clips)
    load_frozen_logs(args.frozen_logs, frozen)
    online = {key: row for key, row in physical.items() if row["method"] in {"A", "B", "C"}}
    frozen_physical = {key: row for key, row in physical.items() if row["method"].startswith("D-")}
    if not (online or frozen_physical or frozen or args.benchmark):
        parser.error("No measured points in the selected inputs")
    args.out_dir.mkdir(parents=True, exist_ok=False)

    score_metric = [("normalized_return", "Mean normalized return")]
    time_axes = ("train_imagined_steps", "policy_learner_wall_s")
    titles = f"R1 {args.stage}  |  "
    plot_checkpoints(
        online, score_metric, ("train_physical_steps", "training_wall_s"), seeds,
        titles + f"Independent CPU score ({clips} clips)",
        args.out_dir / "online-independent-score.png",
        thresholds=(0.75, 0.78, 0.80) if clips == 40 else (),
    )
    plot_checkpoints(
        frozen_physical, score_metric, time_axes, seeds,
        titles + "Frozen WM policies in independent CPU physics (3 clips)",
        args.out_dir / "frozen-independent-score.png",
    )
    plot_checkpoints(
        frozen, FROZEN_METRICS, time_axes, seeds,
        titles + "Policy scores inside the frozen world model",
        args.out_dir / "frozen-imagined-objective.png",
    )
    if args.benchmark:
        plot_benchmark(args.benchmark, args.out_dir / "benchmark-forward.png", args.stage)


if __name__ == "__main__":
    main()
