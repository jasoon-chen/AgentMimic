from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from agentmimic.layout import FUTURE_FRAMES, FUTURE_STRIDE, HISTORY_FRAMES, slot_joint_indices
from agentmimic.robots import G1_DEFAULT_POSE, G1_JOINT_NAMES, H2_DEFAULT_POSE, H2_JOINT_NAMES, Robot, compile_robot, unitree_h2
from agentmimic.sonic import SonicPolicy

CONTROL_RATE = 50.0


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def heading(q):
    w, x, y, z = q
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def gravity_in_body(q):
    return quat_mul(quat_mul(quat_conj(q), np.array([0.0, 0.0, 0.0, -1.0])), q)[1:]


def orientation_6d(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)[:, :2].reshape(-1)


def load_robot(gains_path: str | Path) -> Robot:
    # the edited policy comes with its own PD gains, always use them
    robot = unitree_h2()
    gains = json.loads(Path(gains_path).read_text())
    assert list(gains["joint_names"]) == list(robot.joint_names)
    return replace(robot, **{key: np.array(gains[key]) for key in ("kp", "kd", "default_pose", "action_scale", "effort_limit")})


def load_motion(path: str | Path, robot: str) -> dict[str, np.ndarray]:
    # reference motion at 50 Hz with keys <robot>_joint_pos, <robot>_joint_vel, <robot>_root_pos, <robot>_root_quat
    data = np.load(path)
    if "fps" in data and float(data["fps"]) != CONTROL_RATE:
        raise ValueError(f"{path} is at {float(data['fps'])} fps, the policy expects {CONTROL_RATE}")
    return {key: np.asarray(data[f"{robot}_{key}"], float) for key in ("joint_pos", "joint_vel", "root_pos", "root_quat")}


def standing_motion(robot: Robot, seconds: float) -> dict[str, np.ndarray]:
    n = int(seconds * CONTROL_RATE) + 1
    return {
        "joint_pos": np.tile(robot.default_pose, (n, 1)),
        "joint_vel": np.zeros((n, robot.num_joints)),
        "root_pos": np.tile([0.0, 0.0, 1.0], (n, 1)),
        "root_quat": np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
    }


def put_on_floor(model, data):
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    mujoco.mj_forward(model, data)
    gap = min(mujoco.mj_geomDistance(model, data, floor, g, 10.0, np.zeros(6)) for g in range(model.ngeom)
              if g != floor and model.geom_bodyid[g] != 0 and (model.geom_contype[g] or model.geom_conaffinity[g]))
    data.qpos[2] += 0.002 - gap
    mujoco.mj_forward(model, data)


class Controller:
    """Turns the robot state and the reference motion into joint targets, once per control step (20 ms)."""

    def __init__(self, policy: SonicPolicy, robot: Robot, motion: dict[str, np.ndarray], start_quat: np.ndarray):
        self.policy = policy
        self.robot = robot
        self.motion = motion
        self.slots = slot_joint_indices(robot)
        self.order = np.array(robot.policy_order)  # the policy sees the joints in this order
        # turn the reference so it starts facing the same way as the robot
        self.align = quat_mul(heading(start_quat), quat_conj(heading(motion["root_quat"][0])))
        self.history = None
        self.last_action = np.zeros(robot.num_joints)

    def encoder_input(self, step, base_quat):
        frames = np.minimum(step + FUTURE_STRIDE * np.arange(FUTURE_FRAMES), len(self.motion["joint_pos"]) - 1)
        pos = self.motion["joint_pos"][frames][:, self.slots]
        vel = self.motion["joint_vel"][frames][:, self.slots]
        ori = np.stack([orientation_6d(quat_mul(quat_conj(base_quat), quat_mul(self.align, self.motion["root_quat"][f])))
                        for f in frames])
        rows = np.concatenate([pos.reshape(-1), vel.reshape(-1)]).reshape(FUTURE_FRAMES, -1)
        return np.concatenate([rows, ori], axis=1).reshape(-1)

    def __call__(self, step, base_quat, base_ang_vel, q, dq):
        robot = self.robot
        order = self.order
        frame = np.concatenate([base_ang_vel, (q - robot.default_pose)[order], dq[order], self.last_action,
                                gravity_in_body(base_quat)])
        self.history = np.tile(frame, (HISTORY_FRAMES, 1)) if self.history is None else np.vstack([self.history[1:], frame])

        n = robot.num_joints
        h = self.history
        blocks = [h[:, :3], h[:, 3:3 + n], h[:, 3 + n:3 + 2 * n], h[:, 3 + 2 * n:3 + 3 * n], h[:, 3 + 3 * n:]]
        token = self.policy.encode(self.encoder_input(step, base_quat))
        action = self.policy.decode(np.concatenate([token] + [b.reshape(-1) for b in blocks]))
        self.last_action = action
        target = robot.default_pose.copy()
        target[order] += robot.action_scale[order] * action
        return target


def run(policy: SonicPolicy, robot: Robot, xml: str | Path, motion: dict[str, np.ndarray], viewer: bool = True):
    compiled = compile_robot(robot, xml)
    model, data = compiled.model, mujoco.MjData(compiled.model)
    qi, vi = compiled.qpos_index, compiled.qvel_index

    # start in the first frame of the reference, standing on the floor
    data.qpos[0:3] = motion["root_pos"][0]
    data.qpos[3:7] = motion["root_quat"][0]
    data.qpos[qi] = motion["joint_pos"][0]
    data.qvel[vi] = motion["joint_vel"][0]
    put_on_floor(model, data)
    start_height = data.qpos[2]

    controller = Controller(policy, robot, motion, data.qpos[3:7].copy())
    substeps = int(round(robot.control_dt / robot.sim_dt))
    window = mujoco.viewer.launch_passive(model, data) if viewer else None
    fell_at = None
    for step in range(len(motion["joint_pos"]) - 1):
        tick = time.time()
        target = controller(step, data.qpos[3:7].copy(), data.qvel[3:6].copy(), data.qpos[qi].copy(), data.qvel[vi].copy())
        for _ in range(substeps):
            torque = robot.kp * (target - data.qpos[qi]) - robot.kd * data.qvel[vi]
            data.ctrl[:] = np.clip(torque, -robot.effort_limit, robot.effort_limit)
            mujoco.mj_step(model, data)
        if fell_at is None and data.qpos[2] < 0.5 * start_height:
            fell_at = step
        if window is not None:
            if not window.is_running():
                break
            window.sync()
            time.sleep(max(0.0, robot.control_dt - (time.time() - tick)))
    if window is not None:
        window.close()
    return fell_at


# Robots without a controller just hold a standing pose with PD control.
# Nothing is balancing them, so the base is kept in place or they would tip over.
STANDING_POSES = {
    "g1": dict(zip(G1_JOINT_NAMES, G1_DEFAULT_POSE)),
    "h2": dict(zip(H2_JOINT_NAMES, H2_DEFAULT_POSE)),
    "r1": {"left_hip_pitch_joint": -0.2, "left_knee_joint": 0.4, "left_ankle_pitch_joint": -0.2,
           "right_hip_pitch_joint": -0.2, "right_knee_joint": 0.4, "right_ankle_pitch_joint": -0.2},
    # Booster's default pose from their deploy config
    "t1": {"Left_Shoulder_Pitch": 0.2, "Left_Shoulder_Roll": -1.35, "Left_Elbow_Yaw": -0.5,
           "Right_Shoulder_Pitch": 0.2, "Right_Shoulder_Roll": 1.35, "Right_Elbow_Yaw": 0.5,
           "Left_Hip_Pitch": -0.2, "Left_Knee_Pitch": 0.4, "Left_Ankle_Pitch": -0.25,
           "Right_Hip_Pitch": -0.2, "Right_Knee_Pitch": 0.4, "Right_Ankle_Pitch": -0.25},
}


def hold_gains(joint_name: str) -> tuple[float, float]:
    name = joint_name.lower()
    if "ankle" in name:
        return 50.0, 1.25
    if "hip" in name or "knee" in name or "waist" in name:
        return 200.0, 5.0
    return 20.0, 0.5


def stand(robot_name: str, xml: str | Path, seconds: float = 10.0, viewer: bool = True):
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    pose = STANDING_POSES[robot_name]

    # one PD loop per motor in the model
    joints = model.actuator_trnid[:, 0]
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
    qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    target = np.array([pose.get(name, 0.0) for name in names])
    kp, kd = np.array([hold_gains(name) for name in names]).T
    low, high = model.actuator_ctrlrange.T

    data.qpos[2] = 1.5
    data.qpos[qi] = target
    put_on_floor(model, data)
    base = data.qpos[0:7].copy()

    window = mujoco.viewer.launch_passive(model, data) if viewer else None
    for _ in range(int(seconds / model.opt.timestep)):
        tick = time.time()
        data.ctrl[:] = np.clip(kp * (target - data.qpos[qi]) - kd * data.qvel[vi], low, high)
        mujoco.mj_step(model, data)
        data.qpos[0:7] = base
        data.qvel[0:6] = 0.0
        if window is not None:
            if not window.is_running():
                break
            window.sync()
            time.sleep(max(0.0, model.opt.timestep - (time.time() - tick)))
    if window is not None:
        window.close()
    return np.abs(target - data.qpos[qi]).max()
