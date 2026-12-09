from __future__ import annotations

from dataclasses import dataclass

from agentmimic.edits.ankle_damping import apply_ankle_damping
from agentmimic.edits.ankle_roll_offset import apply_ankle_roll_offset
from agentmimic.edits.context import TransferContext
from agentmimic.edits.exact_ankle_map import ExactAnkleMapParameters, apply_exact_ankle_map
from agentmimic.edits.exact_hip_map import ExactHipMapParameters, apply_exact_hip_map
from agentmimic.edits.lean_correction import LeanCorrectionParameters, apply_lean_correction
from agentmimic.edits.reference_frame import ReferenceFrameParameters, apply_reference_frame
from agentmimic.edits.time_scaling import apply_time_scaling
from agentmimic.robots import Robot
from agentmimic.sonic import Weights


@dataclass(frozen=True)
class H2ReleaseParameters:
    reference_frame: ReferenceFrameParameters
    exact_hip_map: ExactHipMapParameters
    exact_ankle_map: ExactAnkleMapParameters
    ankle_history_frames: int
    lean_correction: LeanCorrectionParameters
    ankle_pitch_damping_factor: float
    ankle_roll_offset: float
    time_scale: float


H2_RELEASE = H2ReleaseParameters(
    reference_frame=ReferenceFrameParameters(
        leg_anchor=0.2043,
        arm_anchor=0.6094,
        knee_reading=1.1171,
        hip_pitch_reading=0.9232,
        leg_reference_scale=0.8984,
        orientation_gain=0.9729,
        reference_pitch=-0.0449,
        kp_exponent=1.1218,
        kd_exponent=0.7645,
    ),
    exact_hip_map=ExactHipMapParameters(
        num_features=256,
        decoder_history_frames=10,
        command_history_frames=1,
        velocity_step=0.02,
        clamp_margin=0.04,
        clamp_sharpness=1000.0,
        hip_roll_reading_offset=0.0662,
        hip_roll_gate_start=0.5,
        hip_roll_gate_width=0.5,
    ),
    exact_ankle_map=ExactAnkleMapParameters(
        encoder_features=32,
        decoder_features=32,
        output_features=128,
        velocity_step=0.01,
        clamp_margin=0.02,
        clamp_sharpness=1000.0,
    ),
    ankle_history_frames=10,
    lean_correction=LeanCorrectionParameters(
        lean_back=0.15,
        trig_features=64,
        product_features=256,
        ramp_slope=500.0,
        speed_slope=500.0,
        single_support_gap=0.05,
        single_support_width=0.04,
        slow_speed=0.6,
        slow_width=0.3,
        robot_lean=0.1,
        robot_lean_width=0.05,
    ),
    ankle_pitch_damping_factor=1.25,
    ankle_roll_offset=0.06,
    time_scale=1.1976,
)


def build_h2_policy(context: TransferContext, parameters: H2ReleaseParameters = H2_RELEASE) -> tuple[Weights, Robot]:
    frame = parameters.reference_frame
    weights = apply_reference_frame(context, frame)
    weights = apply_exact_hip_map(weights, context, parameters.exact_hip_map, frame.leg_reference_scale, frame.hip_pitch_reading)
    weights = apply_exact_ankle_map(weights, context, parameters.exact_ankle_map, frame.leg_reference_scale,
                                    parameters.ankle_history_frames)
    weights = apply_lean_correction(weights, context, parameters.lean_correction)
    apply_ankle_damping(context, parameters.ankle_pitch_damping_factor)
    weights = apply_ankle_roll_offset(weights, context, parameters.ankle_roll_offset)
    weights = apply_time_scaling(weights, context, parameters.time_scale, parameters.time_scale)
    return weights, context.target_robot_with_gains()
