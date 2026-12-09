"""Prove finite, changed model parameters using two official saves."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("before", type=Path)
parser.add_argument("after", type=Path)
args = parser.parse_args()
results = []
for filename in ("world_model.pt", "actor.pt", "critic.pt"):
    baseline, updated = (folder / filename for folder in (args.before, args.after))
    a, b = (
        torch.load(path, map_location="cpu", weights_only=True)
        for path in (baseline, updated)
    )
    if filename == "world_model.pt":
        a, b = a["dynamics"], b["dynamics"]
    assert set(a) == set(b), filename
    assert all(a[key].shape == b[key].shape for key in a), filename
    assert all(torch.isfinite(value).all() for value in (*a.values(), *b.values())), (
        filename
    )
    deltas = {
        name: (b[name].float() - a[name].float()).abs().max().item()
        for name in a
        if name.endswith((".weight", ".bias"))
    }
    assert deltas, filename
    assert max(deltas.values()) > 0, filename
    results.append(
        {
            "filename": filename,
            "checkpoint": str(updated),
            "sha256": hashlib.sha256(updated.read_bytes()).hexdigest(),
            "changed_parameter_tensors": sum(delta > 0 for delta in deltas.values()),
            "max_abs_parameter_delta": max(deltas.values()),
        }
    )
print(json.dumps(results, indent=2))
