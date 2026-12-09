from __future__ import annotations

from agentmimic.edits.context import TransferContext


def apply_ankle_damping(context: TransferContext, ankle_pitch_damping_factor: float) -> None:
    context.multiply_gain_scales("kd_scale", "ankle_pitch", ankle_pitch_damping_factor)
