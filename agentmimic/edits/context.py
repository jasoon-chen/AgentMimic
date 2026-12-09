from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from agentmimic.edits.kinematics import ExactHipMap, LinearHipMap, SIDES, hip_joint_names, joint_axes, linear_hip_maps
from agentmimic.layout import slot_joint_indices
from agentmimic.robots import CompiledRobot, Robot
from agentmimic.sonic import Weights


@dataclass
class TransferContext:
    source: Robot
    target: Robot
    source_compiled: CompiledRobot
    target_compiled: CompiledRobot
    original: Weights
    gain_scales: dict[str, dict[str, float]] = field(default_factory=lambda: {"kp_scale": {}, "kd_scale": {}})

    @property
    def target_names(self) -> list[str]:
        return self.target.policy_joint_names

    @property
    def num_target_joints(self) -> int:
        return self.target.num_joints

    @cached_property
    def target_default(self) -> np.ndarray:
        return np.asarray(self.target.default_pose[list(self.target.policy_order)], np.float64)

    @cached_property
    def target_action_scale(self) -> np.ndarray:
        return np.asarray(self.target.action_scale[list(self.target.policy_order)], np.float64)

    @cached_property
    def source_frame_on_target(self) -> tuple[np.ndarray, np.ndarray]:
        source_names = self.source.joint_names
        default, scale = [], []
        for i, name in enumerate(self.target_names):
            if name in source_names:
                j = source_names.index(name)
                default.append(self.source.default_pose[j])
                scale.append(self.source.action_scale[j])
            else:
                default.append(self.target.default_pose[self.target.policy_order[i]])
                scale.append(self.target.action_scale[self.target.policy_order[i]])
        return np.array(default, np.float64), np.array(scale, np.float64)

    @cached_property
    def target_slot_default(self) -> np.ndarray:
        return np.asarray(self.target.default_pose, np.float64)[slot_joint_indices(self.target)]

    @cached_property
    def linear_hip_maps(self) -> dict[str, LinearHipMap]:
        defaults = {name: self.target.default_pose[i] for i, name in enumerate(self.target.joint_names)}
        return linear_hip_maps(self.source_compiled.model, self.target_compiled.model, defaults)

    @cached_property
    def exact_hip_maps(self) -> dict[str, ExactHipMap]:
        maps = {}
        for side in SIDES:
            names = hip_joint_names(side)
            maps[side] = ExactHipMap(joint_axes(self.source_compiled.model, names), joint_axes(self.target_compiled.model, names))
        return maps

    def target_policy_index(self, name: str) -> int:
        return self.target_names.index(name)

    def multiply_gain_scales(self, kind: str, joint_name_part: str, factor: float) -> None:
        scales = self.gain_scales[kind]
        matching = [key for key in scales if joint_name_part in key]
        if not matching:
            for side in SIDES:
                scales[f"{side}_{joint_name_part}"] = factor
        for key in matching:
            scales[key] *= factor

    def target_robot_with_gains(self) -> Robot:
        return self.target.with_gain_scales(self.gain_scales["kp_scale"], self.gain_scales["kd_scale"])
