from __future__ import annotations

from agentmimic.robots import G1_JOINT_NAMES, G1_POLICY_ORDER, Robot

TOKEN_SIZE = 64
HISTORY_FRAMES = 10
FUTURE_FRAMES = 10
FUTURE_STRIDE = 5
ORIENTATION_SIZE = 6
VECTOR_SIZE = 3

ENCODER_SLOTS = tuple(G1_JOINT_NAMES[i] for i in G1_POLICY_ORDER)
NUM_SLOTS = len(ENCODER_SLOTS)

DECODER_BLOCKS = ("ang_vel", "qrel", "dq", "act", "grav")


def decoder_input_size(num_joints: int) -> int:
    return TOKEN_SIZE + HISTORY_FRAMES * (2 * VECTOR_SIZE + 3 * num_joints)


def decoder_column(num_joints: int, block: str, frame: int, index: int) -> int:
    block_start = {
        "ang_vel": TOKEN_SIZE,
        "qrel": TOKEN_SIZE + HISTORY_FRAMES * VECTOR_SIZE,
        "dq": TOKEN_SIZE + HISTORY_FRAMES * (VECTOR_SIZE + num_joints),
        "act": TOKEN_SIZE + HISTORY_FRAMES * (VECTOR_SIZE + 2 * num_joints),
        "grav": TOKEN_SIZE + HISTORY_FRAMES * (VECTOR_SIZE + 3 * num_joints),
    }[block]
    width = VECTOR_SIZE if block in ("ang_vel", "grav") else num_joints
    return block_start + frame * width + index


def encoder_input_size(num_slots: int = NUM_SLOTS) -> int:
    return FUTURE_FRAMES * (2 * num_slots + ORIENTATION_SIZE)


def encoder_column(kind: str, frame: int, index: int, num_slots: int = NUM_SLOTS) -> int:
    row_width = 2 * num_slots + ORIENTATION_SIZE
    if kind == "ori":
        return frame * row_width + 2 * num_slots + index
    flat = (0 if kind == "pos" else FUTURE_FRAMES * num_slots) + frame * num_slots + index
    return (flat // (2 * num_slots)) * row_width + flat % (2 * num_slots)


def slot_joint_indices(robot: Robot) -> list[int]:
    return [robot.joint_index(name) for name in ENCODER_SLOTS]
