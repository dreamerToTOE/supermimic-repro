"""Rehash the selected primary CPU score proofs and separate active intervals from process sums."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

from matched_stats import read_csv, write_csv
from verify_originals import EVIDENCE, RESULTS, read, sha


def summarize(records):
    windows = []
    for r in records:
        begin = datetime.strptime(r["attempt_utc"], "%Y%m%dT%H%M%S%fZ").replace(tzinfo=timezone.utc)
        windows.append((begin, begin + timedelta(seconds=r["wall_s"])))
    merged = []
    for start, end in sorted(windows):
        if not merged or merged[-1][1] < start:
            merged.append([start, end])
        else:
            merged[-1][1] = max(end, merged[-1][1])
    return dict(checkpoints=len(records), clips=sum(r["clips"] for r in records),
                actual_steps=sum(r["steps"] for r in records), external_sum_s=math.fsum(r["wall_s"] for r in records),
                active_union_s=sum((b-a).total_seconds() for a,b in merged),
                overall_span_s=(merged[-1][1]-merged[0][0]).total_seconds(),
                first_utc=merged[0][0].isoformat(), last_utc=merged[-1][1].isoformat())


def check(seed, online):
    if online:
        base = f"r1-s4/seed{seed}" if seed else "r1-s3"
        sources = list((EVIDENCE / base / "cpu-scores").glob("local-*"))
        published = RESULTS / (f"S4/seed{seed}" if seed else "S3") / "evidence/verified-scores"
    else:
        base = EVIDENCE / f"r1-s4/d-seed{seed}"
        sources = [base / "local-primary"] if seed else [base / "local-bptt-zero", *(EVIDENCE / "r1-s2/cpu-scores").glob("*")]
        published = RESULTS / f"S4/d-seed{seed}"
    entries = read_csv(published / "eval-checkpoints.csv")
    assert entries and len({(e["run"],e["checkpoint"]) for e in entries}) == len(entries)
    records = []
    for row in entries:
        run, step = row["run"], row["checkpoint"]
        valid = []
        for folder in sources:
            path = folder / run / step / "evaluation-run.json"
            if not path.is_file():
                continue
            proof = read(path)
            if proof["external_wall_s"] != float(row["eval_process_wall_s"]):
                continue
            if row.get("score_attempt_utc", proof["attempt_utc"]) != proof["attempt_utc"]:
                continue
            # S3 A step-120000 also appears under a second name for the same inode.
            if not any(path.samefile(other) for other, _ in valid):
                valid.append((path,proof))
        assert len(valid) == 1, (run,step)
        path, proof = valid[0]
        assert row["status"] == "PASS" and int(row["train_seed"]) == seed
        assert proof["identity"]["actor_sha256"] == row["actor_sha256"]
        assert proof["identity"]["config_sha256"] == row["runner_config_sha256"]
        assert set(proof["score_sha256"]) == {"eval.csv","eval-summary.json","eval.log"}
        for name, digest in proof["score_sha256"].items():
            assert sha(path.parent / name) == digest
            assert row.get(name, digest) == digest
        assert row.get("evaluation_run_sha256", sha(path)) == sha(path)
        clips = read_csv(path.parent / "eval.csv")
        assert len(clips) == int(row["eval_clips"]) == (40 if online else 3)
        assert sum(int(c["actual_control_steps"]) for c in clips) == int(row["actual_control_steps"])
        assert math.isclose(math.fsum(float(c["normalized_return"]) for c in clips) / len(clips),
                            float(row["normalized_return"]), abs_tol=1e-12, rel_tol=1e-12)
        records.append(dict(group="online" if online else "frozen", train_seed=seed, run=run, checkpoint=step,
                            clips=len(clips), steps=int(row["actual_control_steps"]), attempt_utc=proof["attempt_utc"],
                            wall_s=proof["external_wall_s"], proof_sha256=sha(path), **proof["score_sha256"]))
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    assert __debug__ and not args.out_dir.exists()
    records = []
    times = {}
    for online, group in ((True,"online"), (False,"frozen")):
        combined = []
        for seed in range(3):
            part = check(seed, online)
            times[f"{group}-{seed}"] = summarize(part)
            combined.extend(part)
        times[group] = summarize(combined)
        records.extend(combined)
    assert len({r["proof_sha256"] for r in records}) == len(records)
    times["all"] = summarize(records)
    args.out_dir.mkdir()
    write_csv(args.out_dir / "primary-proofs.csv", records, list(records[0]))
    (args.out_dir / "cpu-time.json").write_text(json.dumps(times, indent=2) + "\n")
    print("PASS", times["all"])


if __name__ == "__main__":
    main()
