from __future__ import annotations

import json
from pathlib import Path


from agentmimic.robots import Robot


def save_gains(robot: Robot, gain_scales: dict[str, dict[str, float]], path: str | Path) -> None:
    record = {
        "joint_names": list(robot.joint_names),
        "kp": [float(x) for x in robot.kp],
        "kd": [float(x) for x in robot.kd],
        "default_pose": [float(x) for x in robot.default_pose],
        "action_scale": [float(x) for x in robot.action_scale],
        "effort_limit": [float(x) for x in robot.effort_limit],
        "gain_scales": gain_scales,
    }
    Path(path).write_text(json.dumps(record, indent=1))
