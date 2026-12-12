"""Re-read each original R1 training artifact on the local backup disk, including offline logger output.

Run from the reproduction repository root with Python 3.13. No SSH access or training environment is needed.
Only grouped counts and digests leave the private evidence directory.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

EVIDENCE = Path("evidence")
EXTRA = EVIDENCE / "r1-additional-originals"
RESULTS = Path("comparison/results")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Originals:
    def __init__(self):
        self.paths = set()
        self.digests = {}
        self.groups = {}

    def add(self, name, inventory, expected, files):
        assert sha(inventory) == expected, inventory
        assert name not in self.groups and files
        size = 0
        for remote, local, n, digest in files:
            assert remote not in self.paths and ".." not in Path(remote).parts, remote
            assert re.fullmatch("[0-9a-f]{64}", digest) and n >= 0
            assert local.resolve().is_relative_to(EVIDENCE.resolve()) and not local.is_symlink(), local
            assert local.is_file() and local.stat().st_size == n and sha(local) == digest, local
            self.paths.add(remote)
            assert self.digests.setdefault(digest, n) == n
            size += n
        self.groups[name] = dict(files=len(files), logical_bytes=size, inventory_sha256=expected)
        print(name, len(files), size, flush=True)

    def early(self):
        base = EXTRA / "early"
        receipt = read(RESULTS / "S4/backup/early-receipt.json")
        inv = base / "matched.json"
        remote = base / "native-remote.json"
        assert sha(remote) == receipt["remote_inventory_sha256"]
        items = [(p, Path(local), n, digest) for p, local, n, digest in read(inv)]
        assert sorted([p,n,h] for p,_,n,h in items) == sorted(read(remote))
        assert len(items) == receipt["files"] and sum(i[2] for i in items) == receipt["apparent_bytes"]
        self.add("S1-S2", inv, receipt["manifest_sha256"], items)

    def online(self, seed, method):
        stage = "r1-s4" if seed else "r1-s3"
        base = EVIDENCE / stage
        published = RESULTS / stage[3:].upper()
        if seed:
            base /= f"seed{seed}"
            published /= f"seed{seed}"
        run = f"{stage}-{method}-seed{seed}"
        raw = base / "remote-runs" / run
        inv = base / "native-inventory" / (run + ".json")
        receipt = read(published / f"{method}-training/mirror-verified.json")
        assert receipt == read(raw / "mirror-verified.json")
        assert receipt["status"] == "PASS" and receipt["run"] == run == read(inv)["run"]
        assert receipt["checkpoint_manifest_sha256"] == sha(raw / "checkpoint-sha256.txt")
        items = [(run + "/" + r["path"], raw / r["path"], r["bytes"], r["sha256"]) for r in read(inv)["files"]]
        assert len(items) == receipt["verified_files"] and sum(i[2] for i in items) == receipt["verified_bytes"]
        self.add(run, inv, receipt["inventory_sha256"], items)

    def frozen(self, seed, role):
        base = EVIDENCE / f"r1-s4/d-seed{seed}"
        run = f"r1-s4-d{seed}-{role}-seed{seed}"
        inv = base / (run + ".inventory.json")
        receipt = read(base / (run + ".verified.json"))
        assert receipt["status"] == "PASS" and receipt["run"] == run == read(inv)["run"]
        assert receipt["seed"] == seed and receipt["role"] == role
        items = [(r["path"], base / "remote-runs" / r["path"], r["bytes"], r["sha256"]) for r in read(inv)["files"]]
        assert len(items) == receipt["verified_files"] and sum(i[2] for i in items) == receipt["verified_bytes"]
        self.add(run, inv, receipt["inventory_sha256"], items)

    def logger(self, batch):
        base = EXTRA / batch
        receipt = read(RESULTS / f"S4/backup/{batch}-receipt.json")
        assert receipt == read(base / "receipt.json") and receipt["status"] == "PASS"
        inv = base / "extra.json"
        items = [(r["path"], base / "runs" / r["path"], r["bytes"], r["sha256"]) for r in read(inv)]
        assert len(items) == receipt["verified_files"] and sum(i[2] for i in items) == receipt["all_bytes"]
        self.add(batch + "-logger", inv, receipt["remote_inventory_sha256"], items)

    def report(self):
        return dict(status="PASS", paths=len(self.paths), logical_bytes=sum(g["logical_bytes"] for g in self.groups.values()),
                    distinct_sha256=len(self.digests), distinct_content_bytes=sum(self.digests.values()), groups=self.groups)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    assert __debug__ and not args.output.exists()
    originals = Originals()
    originals.early()
    for seed in range(3):
        for method in "abc":
            originals.online(seed, method)
    for seed in (1, 2):
        for role in ("c-source", "d-pool", "d-ppo", "d-bptt"):
            originals.frozen(seed, role)
    for batch in ("prior", "seed1c", "seed2b", "seed2c", "d1", "d2"):
        originals.logger(batch)
    result = originals.report()
    proof = EVIDENCE / "r1-s2/bundles/s2-cloud-proof.tar.gz"
    digest = (EVIDENCE / "r1-s2/cloud-proof-receipt.txt").read_text().split()[0]
    assert sha(proof) == digest
    result["s2_cloud_scores_separate"] = dict(sha256=digest, bytes=proof.stat().st_size)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print("PASS", result["paths"], result["logical_bytes"])


if __name__ == "__main__":
    main()
