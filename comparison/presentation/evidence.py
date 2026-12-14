"""Rebuild the PowerPoint data model directly from the locked R0/R1 evidence."""
import csv
import io
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
REV = "d197204cf3a09620a0fc2f587b8ad321ddc10f24"


def source(name):
    return subprocess.check_output(["git", "show", f"{REV}:{name}"], cwd=ROOT).decode("utf-8-sig")


def rows(name):
    return list(csv.DictReader(io.StringIO(source("comparison/results/" + name + ".csv"))))


def close(x, y):
    assert math.isclose(float(x), float(y), abs_tol=1e-10), (x, y)


def data():
    # Retain the full reference denominator for early failures. Each clip has equal weight.
    grouped = defaultdict(list)
    for stage in ["S3", "S4/seed1", "S4/seed2"]:
        for r in rows(stage + "/evidence/verified-scores/eval-per-clip"):
            close(float(r["cumulative_reward"]) / (0.1 * int(r["expected_control_steps"])), r["normalized_return"])
            grouped[r["run"], r["checkpoint"]].append(r)
    assert len(grouped) == 103 and sum(map(len, grouped.values())) == 4120
    scores = {}
    for key, records in grouped.items():
        assert len({r["clip"] for r in records}) == len(records) == 40
        scores[key] = (mean(float(r["normalized_return"]) for r in records),
                       sum(r["outcome"] == "complete" for r in records))
    observations = rows("S4/seed2/matched/matched-grid-observations")
    published = rows("S4/seed2/matched/matched-method-summary")
    endpoints = rows("S5/online/endpoints")

    def compare(axis, target, method):
        def match(r):
            return r["axis"] == axis and int(r["target"]) == target and r["method"] == method
        grid = [r for r in observations if match(r) and r["status"] == "OBSERVED"]
        assert sorted(r["seed"] for r in grid) == list("012")
        values = [scores[r["run"], r["checkpoint"]] for r in grid]
        for r, (nr, done) in zip(grid, values):
            close(nr, r["normalized_return"])
            assert done == int(r["complete_clips"])
        avg = mean(nr for nr, _ in values)
        check, = [r for r in published if match(r) and r["metric"] == "normalized_return"
                  and r["cohort"] == "all_methods_observed_on_grid"]
        close(avg, check["mean"])
        return avg, sum(done for _, done in values)

    online = []
    for method in "ABC":
        wall = [compare("wall", t, method)[0] for t in range(1200, 7201, 1200)]
        physical = compare("physical", 30720000, method)[0]
        complete = compare("wall", 7200, method)[1]
        ends = [r for r in endpoints if r["method"] == method]
        close(wall[-1], mean(float(r["normalized_return"]) for r in ends))
        assert complete == sum(int(r["complete"]) for r in ends)
        online.append(dict(wall=wall, physical=physical, complete=complete))
    best = max(scores, key=scores.get)
    assert best == ("r1-s3-c-seed0", "step-200001")
    peak, final = json.loads(source("comparison/results/S3/c-training/late-checkpoint-scores.json"))
    close(peak["normalized_return"], scores[best][0])
    assert peak["physical_train_steps"] == 51200256 and scores[best][1] == 40
    speeds = {(int(r["batch"]), r["mode"]): float(r["median_control_steps_per_s"])
              for r in rows("S2/M/summary") if r["status"] == "PASS"}
    ratio = [speeds[n, "actor_wm"] / speeds[n, "actor_sim"] for n in [256, 4096]]

    frozen = {(int(r["policy_updates"]), r["metric"]): [float(r["ppo"]), float(r["bptt"])]
              for r in rows("S5/frozen/within-seed") if r["train_seed"] == "0"}
    def triplet(metric):
        first, second = frozen[0, metric]
        close(first, second)
        return [first, *frozen[1000, metric]]

    for seed in range(3):
        for r in rows(f"S4/d-seed{seed}/paired-observations"):
            step = int(r["policy_updates"])
            if step:
                assert int(r["complete"]) == 0
            if seed == 0 and step in (0, 1000):
                for metric in ("wm_eval_reward", "normalized_return"):
                    close(r[metric], frozen[step, metric][int(r["method"] == "D-BPTT")])
    timing = rows("S5/frozen/frozen-timing")[0]
    assert timing["train_seed"] == "0"
    steady = [float(timing[m + "_steady_s"]) for m in ("ppo", "bptt")]
    close(steady[0] / steady[1], timing["steady_ratio"])
    mse = rows("S4/d-seed2/wm-prediction-error")
    assert len(mse) == 9
    errors = []
    for h in (1, 7, 32):
        part = [r for r in mse if int(r["depth_control_steps"]) == h]
        assert len({r["clip"] for r in part}) == 3
        errors.append(mean(float(r["normalized_mse"]) for r in part))
    r0 = source("archive/training/README.md")
    assert "0.797678" in r0 and "37/40" in r0
    return dict(rev=REV, online=online, ratio=ratio, best=scores[best][0],
                after=final["normalized_return"], wm=triplet("wm_eval_reward"),
                phys=triplet("normalized_return"), steady=steady, errors=errors)


if __name__ == "__main__":
    print(json.dumps(data(), ensure_ascii=False, indent=2))
