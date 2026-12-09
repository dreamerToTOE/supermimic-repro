"""Download the pinned LAFAN1 G1 CSVs and convert via mjlab on CPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen

import numpy as np
import torch
from mjlab.scripts.csv_to_npz import MotionLoader
from mjlab.utils.lab_api.math import quat_slerp

ROOT = Path(__file__).resolve().parents[1]
DATASET = "lvhaidong/LAFAN1_Retargeting_Dataset"
REVISION = "ce1572906efe6157840e8474d5a0d7aa87481e74"
REMOTE = f"https://huggingface.co/datasets/{DATASET}"
TREE = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}/g1"
LICENSE = "LAFAN1 CC BY-NC-ND 4.0 per dataset card; root BSD-3-Clause scope unclear"
INPUT_FPS, OUTPUT_FPS = 30, 50


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def download(item):
    filename = Path(item["path"]).name
    destination = ROOT / "data/csv" / filename
    url = f"{REMOTE}/resolve/{REVISION}/{item['path']}"
    data = destination.read_bytes() if destination.exists() else fetch(url)
    blob = f"blob {len(data)}\0".encode() + data
    if len(data) != item["size"] or hashlib.sha1(blob).hexdigest() != item["oid"]:
        raise ValueError(f"{destination}: does not match pinned Hugging Face blob")
    if not destination.exists():
        temporary = destination.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(destination)
    return destination, url, item["oid"], hashlib.sha256(data).hexdigest()


def convert(job):
    (source, url, oid, source_sha), joint_names = job
    source_pose = np.loadtxt(source, delimiter=",").astype(np.float32)
    input_frames = len(source_pose)
    if source_pose.shape != (input_frames, 7 + len(joint_names)) or input_frames < 3:
        raise ValueError(f"{source}: invalid input motion shape {source_pose.shape}")
    if not np.isfinite(source_pose).all():
        raise ValueError(f"{source}: nonfinite input motion")
    np.testing.assert_allclose(
        np.linalg.norm(source_pose[:, 3:7], axis=1), 1, atol=1e-5
    )

    motion = MotionLoader(str(source), joint_names, INPUT_FPS, OUTPUT_FPS, "cpu")
    arrays = {
        "joint_pos": motion.motion_dof_poss.numpy(),
        "joint_vel": motion.motion_dof_vels.numpy(),
        "root_pos_w": motion.motion_base_poss.numpy(),
        "root_quat_w": motion.motion_base_rots.numpy(),
        "root_lin_vel_w": motion.motion_base_lin_vels.numpy(),
        "root_ang_vel_w": motion.motion_base_ang_vels.numpy(),
    }
    expected = (input_frames - 1) * OUTPUT_FPS // INPUT_FPS + 1
    for name, array in arrays.items():
        width = (
            len(joint_names)
            if name.startswith("joint_")
            else (4 if name == "root_quat_w" else 3)
        )
        if array.shape != (expected, width) or not np.isfinite(array).all():
            raise ValueError(f"{source}: invalid {name} ({array.shape})")
    np.testing.assert_allclose(
        np.linalg.norm(arrays["root_quat_w"], axis=1), 1, atol=1e-5
    )
    # The upstream grid ends at or before the last CSV frame, with no cross-clip padding.
    left, remainder = divmod((expected - 1) * INPUT_FPS, OUTPUT_FPS)
    blend = remainder / OUTPUT_FPS
    right = min(left + 1, input_frames - 1)
    end = (1 - blend) * source_pose[left] + blend * source_pose[right]
    for array, columns in (
        (arrays["root_pos_w"], slice(0, 3)),
        (arrays["joint_pos"], slice(7, None)),
    ):
        np.testing.assert_array_equal(array[0], source_pose[0, columns])
        np.testing.assert_allclose(array[-1], end[columns], rtol=0, atol=0.003)
    np.testing.assert_array_equal(
        arrays["root_quat_w"][0], source_pose[0, [6, 3, 4, 5]]
    )
    end_quat = quat_slerp(
        torch.from_numpy(source_pose[left, [6, 3, 4, 5]]),
        torch.from_numpy(source_pose[right, [6, 3, 4, 5]]),
        blend,
    ).numpy()
    np.testing.assert_allclose(abs(arrays["root_quat_w"][-1] @ end_quat), 1, atol=1e-5)

    destination = ROOT / "data/npz" / source.with_suffix(".npz").name
    temporary = destination.with_suffix(".tmp")
    with temporary.open("wb") as output:
        np.savez(output, fps=[OUTPUT_FPS], joint_names=joint_names, **arrays)
    temporary.replace(destination)
    with destination.open("rb") as output:
        output_sha = hashlib.file_digest(output, "sha256").hexdigest()
    return {
        "clip": source.stem,
        "source": url,
        "source_revision": REVISION,
        "license_note": LICENSE,
        "csv_git_blob_sha1": oid,
        "csv_path": str(source.relative_to(ROOT)),
        "csv_sha256": source_sha,
        "input_frames": input_frames,
        "input_fps": INPUT_FPS,
        "input_duration_s": f"{(input_frames - 1) / INPUT_FPS:.6f}",
        "npz_path": str(destination.relative_to(ROOT)),
        "npz_sha256": output_sha,
        "output_frames": expected,
        "output_fps": OUTPUT_FPS,
        "output_duration_s": f"{(expected - 1) / OUTPUT_FPS:.6f}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "clips", nargs="*", help="Clip names without .csv. Omit for all 40."
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    for folder in ("data/csv", "data/npz", "evidence"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    tree_file = ROOT / "evidence/hf-g1-tree.json"
    if not tree_file.exists():
        tree_file.write_bytes(fetch(TREE))
    items = sorted(json.loads(tree_file.read_bytes()), key=lambda item: item["path"])
    names = {Path(item["path"]).stem for item in items}
    if (
        len(items) != 40
        or len(names) != 40
        or any(not re.fullmatch(r"g1/[\w]+\.csv", item["path"]) for item in items)
    ):
        raise ValueError("Pinned G1 tree needs exactly 40 unique CSV files")
    if set(args.clips) - names:
        parser.error(f"Unknown clips: {sorted(set(args.clips) - names)}")
    if args.clips:
        items = [item for item in items if Path(item["path"]).stem in args.clips]

    card_file = ROOT / "evidence/hf-readme.md"
    if not card_file.exists():
        card_file.write_bytes(fetch(f"{REMOTE}/raw/{REVISION}/README.md"))
    g1_layout = card_file.read_text().split("G1: (30 FPS)", 1)[1].split("H1_2:", 1)[0]
    if "root_joint(XYZQXQYQZQW)" not in g1_layout:
        raise ValueError("Unexpected input quaternion order")
    joints = re.findall(r"^\s+(\w+_joint)\s*$", g1_layout, flags=re.MULTILINE)
    if len(joints) != 29 or len(set(joints)) != 29:
        raise ValueError("G1 input layout needs 29 unique actuated joints")

    with ThreadPoolExecutor(max_workers=8) as pool:
        sources = list(pool.map(download, items))
    torch.set_num_threads(1)
    jobs = [(source, joints) for source in sources]
    if len(jobs) == 1 or args.workers == 1:
        rows = list(map(convert, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(convert, jobs))
    manifest = ROOT / (
        "evidence/motion-selection.csv" if args.clips else "data-manifest.csv"
    )
    with manifest.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Wrote {manifest} for {len(rows)} clips / {sum(row['output_frames'] for row in rows)} frames"
    )


if __name__ == "__main__":
    main()
