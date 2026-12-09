"""Export aligned wall time, learner counts, and memory for measured R0 windows."""

import argparse
import csv
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("runs", type=Path, nargs="+")
args = parser.parse_args()
fields = [
    "run",
    "num_envs",
    "start_iter",
    "end_iter_exclusive",
    "wall_s",
    "real_control_steps",
    "control_steps_per_s",
    "scheduled_pairs",
    "wm_updates",
    "wm_minibatches",
    "wm_updates_per_s",
    "actor_bptt_updates",
    "actor_bptt_minibatches",
    "actor_bptt_updates_per_s",
    "critic_minibatches",
    "critic_minibatches_per_s",
    "physical_step_host_s",
    "logger_host_s",
    "device_free_bytes",
    "torch_peak_allocated_bytes",
    "torch_peak_reserved_bytes",
]
writer = csv.DictWriter(sys.stdout, fieldnames=fields)
writer.writeheader()
for run in args.runs:
    events = [
        json.loads(line) for line in (run / "phases.jsonl").read_text().splitlines()
    ]
    config = next((event for event in events if event["event"] == "run_config"), None)
    if config is None:
        continue
    for event in events:
        if event["event"] != "steady_window":
            continue
        seconds = event["wall_s"]
        counts = event["counts"]
        phase_times = event["phase_host_seconds"]
        data = (
            event
            | counts
            | {
                "run": run.name,
                "num_envs": config["envs"],
                "control_steps_per_s": event["real_control_steps"] / seconds,
                "physical_step_host_s": phase_times.get("physical_env_step", 0),
                "logger_host_s": phase_times.get("logger_blocking", 0),
            }
        )
        for label in ("wm_updates", "actor_bptt_updates", "critic_minibatches"):
            data[label + "_per_s"] = counts.get(label, 0) / seconds
        writer.writerow({name: data.get(name, 0) for name in fields})
