"""Validate motion layout and sample reference kinematics in the pinned G1 scene."""

import csv
import re
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.scene import Scene
from mjlab.tasks.tracking.mdp.commands import MOTION_FIELDS, MotionLoader
from mjlab.utils.forward_kinematics import ForwardKinematics

from supermimic.tasks.env_cfgs import gencoord_env_cfg

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = (
    "run1_subject5",
    "walk1_subject1",
    "sprint1_subject2",
    "dance1_subject2",
    "jumps1_subject1",
    "fallAndGetUp1_subject1",
)


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(1)
    cfg = gencoord_env_cfg(play=False)
    robot_cfg = cfg.scene.entities["robot"]
    scene = Scene(cfg.scene, device="cpu")
    model = scene.compile()
    cfg.sim.mujoco.apply(model)
    data = mujoco.MjData(model)
    motion_cfg = cfg.commands["motion"]
    step_dt = model.opt.timestep * cfg.decimation
    print(
        f"Asset nq={model.nq} nv={model.nv} nu={model.nu} joints={model.njnt} bodies={model.nbody}"
    )
    print(
        f"Physics dt={model.opt.timestep} control dt={step_dt} anchor={motion_cfg.anchor_body_name}"
    )
    print("Tracked bodies:", ", ".join(motion_cfg.body_names))
    root_id = model.body("robot/pelvis").id
    tracked = [model.body(f"robot/{name}").id for name in motion_cfg.body_names]
    assert tracked[0] == root_id
    robot = scene["robot"]
    joint_ids = np.array(
        [model.joint(f"robot/{name}").id for name in robot.joint_names]
    )
    joint_q = model.jnt_qposadr[joint_ids]
    fk = ForwardKinematics(
        model, torch.tensor(tracked), torch.tensor(joint_q), torch.arange(len(tracked))
    )
    assert len(joint_ids) == model.nu == 29
    actuator_map = {
        int(joint_id): i for i, (joint_id, _) in enumerate(model.actuator_trnid)
    }
    assert set(actuator_map) == set(joint_ids)
    action_cfg = cfg.actions["joint_pos"]
    _, action_joints = robot.find_joints_by_actuator_names(action_cfg.actuator_names)
    assert action_joints == fk.joint_names and action_cfg.use_default_offset
    action_scale = action_cfg.scale
    rows = []
    for column, (joint_id, name) in enumerate(
        zip(joint_ids, fk.joint_names, strict=True)
    ):
        actuator_id = actuator_map[joint_id]
        motor = next(
            a
            for a in robot_cfg.articulation.actuators
            if any(re.fullmatch(p, name) for p in a.target_names_expr)
        )
        (scale,) = (value for p, value in action_scale.items() if re.fullmatch(p, name))
        offset = next(
            (
                value
                for p, value in robot_cfg.init_state.joint_pos.items()
                if re.fullmatch(p, name)
            ),
            0.0,
        )
        gain = model.actuator_gainprm[actuator_id, 0]
        damping = -model.actuator_biasprm[actuator_id, 2]
        assert model.actuator_forcelimited[actuator_id]
        assert not model.actuator_ctrllimited[actuator_id]
        effort_limit = model.actuator_forcerange[actuator_id, 1]
        armature = model.dof_armature[model.jnt_dofadr[joint_id]]
        np.testing.assert_allclose([gain, damping], [motor.stiffness, motor.damping])
        np.testing.assert_allclose(
            [effort_limit, armature], [motor.effort_limit, motor.armature]
        )
        rows.append(
            {
                "motion_and_action_column": column,
                "joint_name": name,
                "mujoco_joint_id": joint_id,
                "mujoco_qpos_address": joint_q[column],
                "mujoco_actuator_id": actuator_id,
                "mujoco_actuator_name": model.actuator(actuator_id).name,
                "kp": gain,
                "kd": damping,
                "effort_limit_nm": effort_limit,
                "armature": armature,
                "action_scale_rad": scale,
                "action_offset_rad": offset,
                "joint_min_rad": model.jnt_range[joint_id, 0],
                "joint_max_rad": model.jnt_range[joint_id, 1],
            }
        )
    write_table(ROOT / "g1-actuators.csv", rows)

    with (ROOT / "data-manifest.csv").open(newline="", encoding="utf-8") as input_file:
        manifest = list(csv.DictReader(input_file))
    motion = MotionLoader(str(ROOT / "data/npz/*.npz"), fk)
    ends = motion.motion_ends.numpy()
    np.testing.assert_array_equal(
        np.diff(ends, prepend=0), [int(x["output_frames"]) for x in manifest]
    )
    assert motion.motion_names == [x["clip"] for x in manifest] and len(manifest) == 40
    assert motion.fps == 1 / step_dt
    bytes_in_motion_tensors = sum(getattr(motion, key).nbytes for key in MOTION_FIELDS)
    print(
        f"Loaded {len(manifest)} clips, {ends[-1]} frames, motion tensors {bytes_in_motion_tensors} B"
    )
    starts = np.r_[0, ends[:-1]]
    lower, upper = model.jnt_range[joint_ids].T
    qpos = motion.joint_pos.numpy()
    violation = np.maximum(qpos - upper, lower - qpos).max(axis=1)
    print(
        f"Corpus: {(violation > 1e-3).sum()} reference frames with >1 mrad hard joint-limit excess, worst {violation.max():.6g} rad"
    )

    # Measure contact geometry at prescribed reference poses on the scene's flat floor.
    (plane,) = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
    foot_ids = [
        np.array(
            [model.geom(f"robot/{side}_foot{i}_collision").id for i in range(1, 8)]
        )
        for side in ("left", "right")
    ]
    assert (
        model.geom_type[np.concatenate(foot_ids)] == mujoco.mjtGeom.mjGEOM_CAPSULE
    ).all()
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose(data.geom_xpos[plane, 2], 0)
    np.testing.assert_allclose(data.geom_xmat[plane, 6:9], [0, 0, 1])
    qroot = model.jnt_qposadr[model.body_jntadr[root_id]]
    samples = []
    for name in SAMPLES:
        clip = motion.motion_names.index(name)
        first, end = starts[clip], ends[clip]
        frames = np.unique(
            np.r_[
                np.linspace(first, end - 1, 51, dtype=int),
                np.arange(first, min(first + 101, end)),
            ]
        )
        body_pos, body_quat, _, _ = motion.body_state(torch.from_numpy(frames))
        for i, frame in enumerate(frames):
            root_pos = motion.root_pos_w[frame].numpy()
            data.qpos[qroot : qroot + 3] = root_pos
            data.qpos[qroot + 3 : qroot + 7] = motion.root_quat_w[frame].numpy()
            data.qpos[joint_q] = qpos[frame]
            mujoco.mj_fwdPosition(model, data)
            np.testing.assert_allclose(
                data.xpos[tracked], body_pos[i].numpy(), atol=2e-5, rtol=1e-6
            )
            np.testing.assert_allclose(
                np.abs((data.xquat[tracked] * body_quat[i].numpy()).sum(axis=1)),
                1,
                atol=2e-5,
            )
            # A capsule's lowest point = center z − axial half-length projected on z − radius.
            depths = [
                float(
                    (
                        data.geom_xpos[ids, 2]
                        - np.abs(data.geom_xmat[ids, 8]) * model.geom_size[ids, 1]
                        - model.geom_size[ids, 0]
                    ).min()
                )
                for ids in foot_ids
            ]
            pairs = [set(contact.geom) for contact in data.contact[: data.ncon]]
            touches = [
                any(plane in pair and pair.intersection(ids) for pair in pairs)
                for ids in foot_ids
            ]
            samples.append(
                {
                    "clip": name,
                    "frame": frame - first,
                    "pelvis_z_m": root_pos[2],
                    "left_foot_clearance_m": depths[0],
                    "right_foot_clearance_m": depths[1],
                    "left_geometric_contact": int(touches[0]),
                    "right_geometric_contact": int(touches[1]),
                    "hard_joint_limit_excess_rad": max(float(violation[frame]), 0.0),
                }
            )
    write_table(ROOT / "evidence/g1-reference-samples.csv", samples)
    print(f"Checked reference FK against MuJoCo at all {len(samples)} sampled poses")


if __name__ == "__main__":
    main()
