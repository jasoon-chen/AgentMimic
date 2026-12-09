from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

SIDES = ("left", "right")
HIP_AXES = ("pitch", "roll", "yaw")
ANKLE_AXES = ("pitch", "roll")


def hip_joint_names(side: str) -> list[str]:
    return [f"{side}_hip_{axis}_joint" for axis in HIP_AXES]


def ankle_joint_names(side: str) -> list[str]:
    return [f"{side}_ankle_{axis}_joint" for axis in ANKLE_AXES]


def joint_axes(model: mujoco.MjModel, joint_names: list[str], base_body: str = "pelvis") -> np.ndarray:
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_kinematics(model, data)
    base_rotation = data.xmat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body)].reshape(3, 3)
    return np.array([base_rotation.T @ data.xaxis[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names])


def axis_rotation(axis, angle) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    cross = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def chain_rotation(axes, angles) -> np.ndarray:
    rotation = np.eye(3)
    for axis, angle in zip(axes, angles):
        rotation = rotation @ axis_rotation(axis, angle)
    return rotation


def rotation_log(rotation: np.ndarray) -> np.ndarray:
    cos_angle = np.clip((np.trace(rotation) - 1) / 2, -1, 1)
    angle = np.arccos(cos_angle)
    if angle < 1e-9:
        return np.zeros(3)
    skew = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    return angle / (2 * np.sin(angle)) * skew


def solve_chain(axes, target_rotation, initial_angles, iterations: int = 50) -> np.ndarray:
    angles = np.array(initial_angles, float)
    step = 1e-6
    for _ in range(iterations):
        error = rotation_log(chain_rotation(axes, angles).T @ target_rotation)
        if np.linalg.norm(error) < 1e-12:
            break
        jacobian = np.zeros((3, len(angles)))
        for i in range(len(angles)):
            delta = np.zeros(len(angles))
            delta[i] = step
            jacobian[:, i] = -rotation_log(chain_rotation(axes, angles + delta).T @ target_rotation) / step + error / step
        angles += np.linalg.lstsq(jacobian, error, rcond=None)[0]
    return angles


@dataclass
class LinearHipMap:
    joint_names: list[str]
    source_stand: np.ndarray
    target_stand: np.ndarray
    jacobian: np.ndarray


def linear_hip_maps(source_model, target_model, target_default_by_name: dict[str, float]) -> dict[str, LinearHipMap]:
    maps = {}
    step = 1e-5
    for side in SIDES:
        names = hip_joint_names(side)
        source_axes = joint_axes(source_model, names)
        target_axes = joint_axes(target_model, names)
        target_stand = np.array([target_default_by_name[n] for n in names])
        source_stand = solve_chain(source_axes, chain_rotation(target_axes, target_stand), target_stand)
        jacobian = np.zeros((3, 3))
        for i in range(3):
            delta = np.zeros(3)
            delta[i] = step
            target_angles = solve_chain(target_axes, chain_rotation(source_axes, source_stand + delta), target_stand)
            jacobian[:, i] = (target_angles - target_stand) / step
        maps[side] = LinearHipMap(names, source_stand, target_stand, jacobian)
    return maps


def basic_rotation(axis: str, angle) -> np.ndarray:
    t = np.asarray(angle, float)
    c, s = np.cos(t), np.sin(t)
    one, zero = np.ones_like(t), np.zeros_like(t)
    rows = {
        "x": [[one, zero, zero], [zero, c, -s], [zero, s, c]],
        "y": [[c, zero, s], [zero, one, zero], [-s, zero, c]],
        "z": [[c, -s, zero], [s, c, zero], [zero, zero, one]],
    }[axis]
    return np.stack([np.stack(r, -1) for r in rows], -2)


def wrap_angle(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def yxz_euler(rotation: np.ndarray) -> np.ndarray:
    return np.stack([
        np.arctan2(rotation[..., 0, 2], rotation[..., 2, 2]),
        np.arcsin(np.clip(-rotation[..., 1, 2], -1, 1)),
        np.arctan2(rotation[..., 1, 0], rotation[..., 1, 1]),
    ], -1)


class ExactHipMap:
    def __init__(self, source_axes: np.ndarray, target_axes: np.ndarray):
        self.source_axes = np.asarray(source_axes, float)
        self.target_axes = np.asarray(target_axes, float)
        self.source_tilt = float(np.arctan2(-source_axes[1][2], source_axes[1][0]))
        self.target_tilt = float(np.arctan2(target_axes[0][2], target_axes[0][1]))
        self.source_frame = basic_rotation("y", self.source_tilt)
        self.target_frame = basic_rotation("x", self.target_tilt)
        identity = np.eye(3)
        expected_source = np.stack([identity[1], self.source_frame @ identity[0], self.source_frame @ identity[2]])
        expected_target = np.stack([self.target_frame @ identity[1], identity[0], identity[2]])
        if np.abs(self.source_axes - expected_source).max() > 1e-6:
            raise ValueError("source hip axes are not a pitched y, x, z chain")
        if np.abs(self.target_axes - expected_target).max() > 1e-6:
            raise ValueError("target hip axes are not a rolled y, x, z chain")

    def target_rotation(self, angles) -> np.ndarray:
        t = np.asarray(angles, float)
        return (self.target_frame @ basic_rotation("y", t[..., 0]) @ basic_rotation("x", t[..., 1] - self.target_tilt)
                @ basic_rotation("z", t[..., 2]))

    def source_rotation(self, angles) -> np.ndarray:
        s = np.asarray(angles, float)
        return (self.source_frame @ basic_rotation("y", s[..., 0]) @ basic_rotation("x", s[..., 1])
                @ basic_rotation("z", s[..., 2]) @ self.source_frame.T)

    def to_source(self, target_angles) -> np.ndarray:
        t = np.asarray(target_angles, float)
        s = yxz_euler(self.source_frame.T @ self.target_rotation(t) @ self.source_frame)
        s[..., 0] = t[..., 0] + wrap_angle(s[..., 0] - t[..., 0])
        s[..., 2] = t[..., 2] + wrap_angle(s[..., 2] - t[..., 2])
        return s

    def to_target(self, source_angles) -> np.ndarray:
        s = np.asarray(source_angles, float)
        t = yxz_euler(self.target_frame.T @ self.source_rotation(s))
        t[..., 1] += self.target_tilt
        t[..., 0] = s[..., 0] + wrap_angle(t[..., 0] - s[..., 0])
        t[..., 2] = s[..., 2] + wrap_angle(t[..., 2] - s[..., 2])
        return t

    def to_source_jacobian(self, target_angles, step: float = 1e-6) -> np.ndarray:
        t = np.atleast_2d(np.asarray(target_angles, float))
        return np.stack([(self.to_source(t + step * e) - self.to_source(t - step * e)) / (2 * step) for e in np.eye(3)], -1)


def ankle_to_source(target_angles) -> np.ndarray:
    t = np.asarray(target_angles, float)
    pitch, roll = t[..., 0], t[..., 1]
    return np.stack([
        np.arctan2(np.sin(pitch), np.cos(pitch) * np.cos(roll)),
        np.arcsin(np.clip(np.cos(pitch) * np.sin(roll), -1, 1)),
    ], -1)


def ankle_to_target(source_angles) -> np.ndarray:
    s = np.asarray(source_angles, float)
    pitch, roll = s[..., 0], s[..., 1]
    return np.stack([
        np.arcsin(np.clip(np.cos(roll) * np.sin(pitch), -1, 1)),
        np.arctan2(np.sin(roll), np.cos(roll) * np.cos(pitch)),
    ], -1)


def numerical_jacobian(function, point, step: float = 1e-6) -> np.ndarray:
    x = np.atleast_2d(np.asarray(point, float))
    return np.stack([(function(x + step * e) - function(x - step * e)) / (2 * step) for e in np.eye(x.shape[-1])], -1)
