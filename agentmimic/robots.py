from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

G1_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
G1_POLICY_ORDER = (0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28)
G1_DEFAULT_POSE = (-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
                   0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0)
G1_MOTOR_ARMATURE = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
G1_MOTOR_EFFORT = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}
G1_JOINT_MOTORS = (["7520_22", "7520_22", "7520_14", "7520_22", "5020", "5020"] * 2 + ["7520_14", "5020", "5020"]
                   + ["5020"] * 5 + ["4010"] * 2 + ["5020"] * 5 + ["4010"] * 2)
G1_STIFF_JOINTS = {4, 5, 10, 11, 13, 14}
G1_NATURAL_FREQUENCY = 10 * 2.0 * 3.1415926535

H2_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_roll_joint", "left_ankle_pitch_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_roll_joint", "right_ankle_pitch_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "head_pitch_joint", "head_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
H2_DEFAULT_POSE = (-0.1, 0.0, 0.0, 0.25, 0.0, -0.15, -0.1, 0.0, 0.0, 0.25, 0.0, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0,
                   0.25, 0.1, 0.0, 1.0, 0.0, 0.0, 0.0, 0.25, -0.1, 0.0, 1.0, 0.0, 0.0, 0.0)
H2_KP = (200.0, 200.0, 200.0, 200.0, 40.0, 40.0, 200.0, 200.0, 200.0, 200.0, 40.0, 40.0, 150.0, 150.0, 150.0, 40.0, 40.0,
         40.0, 40.0, 40.0, 40.0, 40.0, 20.0, 20.0, 40.0, 40.0, 40.0, 40.0, 40.0, 20.0, 20.0)
H2_KD = (4.0, 4.0, 4.0, 4.0, 2.0, 2.0, 4.0, 4.0, 4.0, 4.0, 2.0, 2.0, 3.0, 3.0, 3.0, 2.0, 2.0,
         2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0)
H2_EFFORT_LIMIT = (360.0, 360.0, 360.0, 360.0, 19.0, 66.88, 360.0, 360.0, 360.0, 360.0, 19.0, 66.88, 120.0, 180.0, 180.0,
                   50.0, 50.0, 130.0, 60.0, 60.0, 60.0, 60.0, 10.0, 10.0, 130.0, 60.0, 60.0, 60.0, 60.0, 10.0, 10.0)
H2_FLOOR_FRICTION = (1.2, 0.005, 0.0001)


@dataclass(frozen=True)
class Robot:
    name: str
    joint_names: tuple[str, ...]
    policy_order: tuple[int, ...]
    default_pose: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    effort_limit: np.ndarray
    action_scale: np.ndarray
    sim_dt: float
    control_dt: float = 0.02
    integrator: int | None = None
    floor_friction: tuple[float, float, float] | None = None

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def policy_joint_names(self) -> list[str]:
        return [self.joint_names[i] for i in self.policy_order]

    def joint_index(self, name: str) -> int:
        return self.joint_names.index(name)

    def with_gain_scales(self, kp_scale: dict[str, float], kd_scale: dict[str, float]) -> Robot:
        kp = np.array(self.kp, float)
        kd = np.array(self.kd, float)
        for gains, scales in ((kp, kp_scale), (kd, kd_scale)):
            for name_part, factor in scales.items():
                for i, joint in enumerate(self.joint_names):
                    if name_part in joint:
                        gains[i] *= factor
        return replace(self, kp=kp, kd=kd)


def unitree_g1() -> Robot:
    armature = np.array([G1_MOTOR_ARMATURE[m] for m in G1_JOINT_MOTORS])
    effort = np.array([G1_MOTOR_EFFORT[m] for m in G1_JOINT_MOTORS])
    stiffness_factor = np.array([2.0 if i in G1_STIFF_JOINTS else 1.0 for i in range(len(G1_JOINT_MOTORS))])
    omega = G1_NATURAL_FREQUENCY
    kp = np.array([a * omega * omega * s for a, s in zip(armature, stiffness_factor)])
    kd = np.array([2.0 * 2.0 * a * omega * s for a, s in zip(armature, stiffness_factor)])
    action_scale = np.array([0.25 * e / (a * omega * omega) for a, e in zip(armature, effort)])
    return Robot(
        name="g1",
        joint_names=G1_JOINT_NAMES,
        policy_order=G1_POLICY_ORDER,
        default_pose=np.array(G1_DEFAULT_POSE, float),
        kp=kp,
        kd=kd,
        effort_limit=effort,
        action_scale=action_scale,
        sim_dt=0.002,
    )


def unitree_h2() -> Robot:
    kp = np.array(H2_KP)
    effort = np.array(H2_EFFORT_LIMIT)
    return Robot(
        name="h2",
        joint_names=H2_JOINT_NAMES,
        policy_order=tuple(range(len(H2_JOINT_NAMES))),
        default_pose=np.array(H2_DEFAULT_POSE),
        kp=kp,
        kd=np.array(H2_KD),
        effort_limit=effort,
        action_scale=0.25 * effort / kp,
        sim_dt=0.001,
        integrator=int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST),
        floor_friction=H2_FLOOR_FRICTION,
    )


@dataclass
class CompiledRobot:
    model: mujoco.MjModel
    qpos_index: np.ndarray
    qvel_index: np.ndarray


def compile_robot(robot: Robot, xml_path: str | Path) -> CompiledRobot:
    spec = mujoco.MjSpec.from_file(str(xml_path))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for j, name in enumerate(robot.joint_names):
        actuator = spec.add_actuator()
        actuator.name = f"motor_{name}"
        actuator.target = name
        actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
        actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        actuator.biastype = mujoco.mjtBias.mjBIAS_NONE
        actuator.gainprm[0] = 1.0
        actuator.ctrllimited = True
        actuator.ctrlrange = [-robot.effort_limit[j], robot.effort_limit[j]]
    spec.option.timestep = robot.sim_dt
    if robot.integrator is not None:
        spec.option.integrator = robot.integrator
    if robot.floor_friction is not None:
        for geom in spec.geoms:
            if geom.name == "floor":
                geom.friction = list(robot.floor_friction)
    model = spec.compile()
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in robot.joint_names]
    return CompiledRobot(
        model=model,
        qpos_index=np.array([model.jnt_qposadr[j] for j in joint_ids]),
        qvel_index=np.array([model.jnt_dofadr[j] for j in joint_ids]),
    )


def joint_ranges(model: mujoco.MjModel, joint_names: list[str]) -> np.ndarray:
    return np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)] for name in joint_names])
