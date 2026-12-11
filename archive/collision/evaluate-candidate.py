"""Use the frozen CPU scorer with a separately prepared candidate-only overlay."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--record-dir", type=Path, required=True)
    args, evaluation = parser.parse_known_args()
    params = dict(zip(evaluation[::2], evaluation[1::2]))
    if (params.get("--device"), params.get("--seed"), os.environ.get("CUDA_VISIBLE_DEVICES")) != ("cpu", "0", ""):
        parser.error("use explicit --device cpu --seed 0 and CUDA_VISIBLE_DEVICES=''")
    cap = int(os.environ["R0_CANDIDATE_CAP"])
    if cap not in (35, 502):
        parser.error("R0_CANDIDATE_CAP must be 35 or 502")

    import mujoco_warp
    import numpy as np
    from mujoco_warp._src import collision_driver

    assert version("mujoco-warp") == "4.0.1"
    assert args.overlay.resolve() in Path(mujoco_warp.__file__).resolve().parents
    assert collision_driver.CANDIDATE_CAPACITY == cap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import evaluate

    put_data, score_clip = mujoco_warp.put_data, evaluate.run_clip
    args.record_dir.mkdir(parents=True, exist_ok=True)

    def checked_data(model, host_data, **kwargs):
        assert kwargs == {"nworld": 1, "nconmax": 35, "njmax": 250}
        data = put_data(model, host_data, **kwargs)
        assert data.contact.dist.device.is_cpu
        assert (model.ngeom, data.nworld, data.naconmax, data.naccdmax, data.njmax, data.njmax_nnz,
                data.contact.dist.shape[0]) == (69, 1, 35, 35, 250, 5795, 35)
        limits = {"candidate_slots": cap, "actual_contact_slots": 35, "ccd_slots": 35,
                  "constraint_rows_capacity": 250, "constraint_sparse_capacity": 5795}
        with (args.record_dir / "capacity.json").open("x") as output:
            json.dump(limits, output, indent=2)
            output.write("\n")
        return data

    def observed_clip(env, command, index, policy, max_step_reward):
        sim = env.sim
        data = sim.wp_data
        assert sim.wp_device.is_cpu and data.nworld == 1
        row = {"clip": command.motion.motion_names[index], "physics_substeps": 0}
        readers = []
        for label, array, limit in (
            ("candidate", data.ncollision, cap), ("actual_contact", data.nacon, 35),
            ("constraint_rows", data.nefc, 250),
        ):
            assert array.device.is_cpu and array.shape == (1,)
            view = np.asarray(array)
            view.flags.writeable = False
            keys = tuple(f"{label}_{stat}" for stat in ("max", "at_capacity", "over_capacity"))
            row.update(dict.fromkeys(keys, 0))
            readers.append((view, limit, *keys))
        step = sim.step

        def observed_step():
            step()
            row["physics_substeps"] += 1
            for view, limit, maximum, at_limit, over_limit in readers:
                count = int(view[0])
                row[maximum] = max(row[maximum], count)
                row[at_limit] += count == limit
                row[over_limit] += count > limit

        with patch.object(sim, "step", observed_step):
            result = score_clip(env, command, index, policy, max_step_reward)
        assert row["physics_substeps"] == 4 * result["actual_control_steps"]
        print(json.dumps(row, allow_nan=False), file=peaks, flush=True)
        return result

    sys.argv = [sys.argv[0], *evaluation]
    with (args.record_dir / "peaks.jsonl").open("x") as peaks:
        with patch.object(mujoco_warp, "put_data", checked_data), patch.object(evaluate, "run_clip", observed_clip):
            evaluate.main()


if __name__ == "__main__":
    main()
