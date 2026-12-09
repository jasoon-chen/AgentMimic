from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agentmimic.edits.context import TransferContext
from agentmimic.edits.name_mapping import map_by_joint_name
from agentmimic.layout import ENCODER_SLOTS, FUTURE_FRAMES, HISTORY_FRAMES, decoder_column, encoder_column, encoder_input_size
from agentmimic.layout import slot_joint_indices
from agentmimic.sonic import DECODER, ENCODER, Weights, layer_key, num_layers

LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM_JOINTS = ("shoulder", "elbow", "wrist")
SAGITTAL_LEG_JOINTS = ("hip_pitch", "knee", "ankle_pitch")
LATERAL_LEG_JOINTS = ("hip_roll", "hip_yaw", "ankle_roll")
UPRIGHT_ORIENTATION = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
MASS_RATIO = 2.154
LEG_LENGTH_RATIO = 1.431
MIN_GAIN_SCALE, MAX_GAIN_SCALE = 0.2, 5.0


@dataclass(frozen=True)
class ReferenceFrameParameters:
    leg_anchor: float
    arm_anchor: float
    knee_reading: float
    hip_pitch_reading: float
    leg_reference_scale: float
    orientation_gain: float
    reference_pitch: float
    kp_exponent: float
    kd_exponent: float


@dataclass
class JointFrame:
    hip_jacobian: np.ndarray
    anchor: np.ndarray


def anchor_weights(names: list[str], leg_anchor: float, arm_anchor: float) -> np.ndarray:
    weights = np.zeros(len(names))
    for i, name in enumerate(names):
        if any(part in name for part in LEG_JOINTS):
            weights[i] = leg_anchor
        elif any(part in name for part in ARM_JOINTS):
            weights[i] = arm_anchor
    return weights


def joint_frame(context: TransferContext, leg_anchor: float, arm_anchor: float) -> JointFrame:
    names = context.target_names
    jacobian = np.eye(context.num_target_joints)
    source_stand = context.target_default.copy()
    for hip_map in context.linear_hip_maps.values():
        index = [names.index(n) for n in hip_map.joint_names]
        jacobian[np.ix_(index, index)] = hip_map.jacobian
        source_stand[index] = hip_map.source_stand
    source_default, _ = context.source_frame_on_target
    anchor = source_stand + anchor_weights(names, leg_anchor, arm_anchor) * (source_default - source_stand)
    return JointFrame(jacobian, anchor)


def encoder_on_target_joints(weights: Weights, context: TransferContext, frame: JointFrame) -> tuple[np.ndarray, np.ndarray]:
    count = context.num_target_joints
    inverse = np.linalg.inv(frame.hip_jacobian)
    weight = weights[layer_key(ENCODER, 0, "weight")].astype(np.float64)
    mapped = weight.copy()
    bias = weights[layer_key(ENCODER, 0, "bias")].astype(np.float64).copy()
    for f in range(FUTURE_FRAMES):
        position = [encoder_column("pos", f, j, count) for j in range(count)]
        velocity = [encoder_column("vel", f, j, count) for j in range(count)]
        mapped[:, position] = weight[:, position] @ inverse
        bias += weight[:, position] @ (frame.anchor - inverse @ context.target_default)
        mapped[:, velocity] = weight[:, velocity] @ inverse
    return mapped, bias


def select_encoder_slots(weight: np.ndarray, context: TransferContext) -> np.ndarray:
    count = context.num_target_joints
    slot_joints = slot_joint_indices(context.target)
    selected = np.zeros((weight.shape[0], encoder_input_size()))
    for f in range(FUTURE_FRAMES):
        for e in range(6):
            selected[:, encoder_column("ori", f, e)] = weight[:, encoder_column("ori", f, e, count)]
        for kind in ("pos", "vel"):
            for slot, joint in enumerate(slot_joints):
                selected[:, encoder_column(kind, f, slot)] = weight[:, encoder_column(kind, f, joint, count)]
    return selected


def decoder_input_frame(weights: Weights, context: TransferContext, frame: JointFrame) -> tuple[np.ndarray, np.ndarray]:
    count = context.num_target_joints
    source_default, source_scale = context.source_frame_on_target
    inverse = np.linalg.inv(frame.hip_jacobian)
    weight = weights[layer_key(DECODER, 0, "weight")].astype(np.float64)
    mapped = weight.copy()
    bias = weights[layer_key(DECODER, 0, "bias")].astype(np.float64).copy()
    position_offset = frame.anchor - source_default
    action_map = np.diag(1 / source_scale) @ inverse @ np.diag(context.target_action_scale)
    action_offset = (frame.anchor - source_default) / source_scale
    for f in range(HISTORY_FRAMES):
        position = [decoder_column(count, "qrel", f, j) for j in range(count)]
        velocity = [decoder_column(count, "dq", f, j) for j in range(count)]
        action = [decoder_column(count, "act", f, j) for j in range(count)]
        mapped[:, position] = weight[:, position] @ inverse
        bias += weight[:, position] @ position_offset
        mapped[:, velocity] = weight[:, velocity] @ inverse
        mapped[:, action] = weight[:, action] @ action_map
        bias += weight[:, action] @ action_offset
    return mapped, bias


def decoder_output_frame(weights: Weights, context: TransferContext, frame: JointFrame, last: int) -> tuple[np.ndarray, np.ndarray]:
    source_default, source_scale = context.source_frame_on_target
    weight = weights[layer_key(DECODER, last, "weight")].astype(np.float64)
    bias = weights[layer_key(DECODER, last, "bias")].astype(np.float64)
    target_scale = context.target_action_scale
    output_map = np.diag(1 / target_scale) @ frame.hip_jacobian @ np.diag(source_scale)
    mapped_bias = output_map @ bias + np.diag(1 / target_scale) @ frame.hip_jacobian @ (source_default - frame.anchor)
    return output_map @ weight, mapped_bias


def apply_joint_frame(context: TransferContext, parameters: ReferenceFrameParameters) -> Weights:
    frame = joint_frame(context, parameters.leg_anchor, parameters.arm_anchor)
    mapped = map_by_joint_name(context.original, context.source.policy_joint_names, context.target_names)
    edited = {key: value.copy() for key, value in context.original.items()}
    encoder_weight, encoder_bias = encoder_on_target_joints(mapped, context, frame)
    edited[layer_key(ENCODER, 0, "weight")] = select_encoder_slots(encoder_weight, context).astype(np.float32)
    edited[layer_key(ENCODER, 0, "bias")] = encoder_bias.astype(np.float32)
    decoder_weight, decoder_bias = decoder_input_frame(mapped, context, frame)
    edited[layer_key(DECODER, 0, "weight")] = decoder_weight.astype(np.float32)
    edited[layer_key(DECODER, 0, "bias")] = decoder_bias.astype(np.float32)
    last = num_layers(context.original, DECODER) - 1
    output_weight, output_bias = decoder_output_frame(mapped, context, frame, last)
    edited[layer_key(DECODER, last, "weight")] = output_weight.astype(np.float32)
    edited[layer_key(DECODER, last, "bias")] = output_bias.astype(np.float32)
    return edited


def scale_joint_readings(weights: Weights, context: TransferContext, knee: float, hip_pitch: float) -> None:
    names = context.target_names
    count = len(names)
    weight = weights[layer_key(DECODER, 0, "weight")].copy()
    for name_part, factor in (("knee", knee), ("hip_pitch", hip_pitch)):
        joints = [j for j, name in enumerate(names) if name_part in name]
        columns = [decoder_column(count, "qrel", f, j) for f in range(HISTORY_FRAMES) for j in joints]
        weight[:, columns] *= np.float32(factor)
    weights[layer_key(DECODER, 0, "weight")] = weight


def pitch_orientation_map(pitch: float) -> np.ndarray:
    c, s = np.cos(pitch), np.sin(pitch)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    mapping = np.zeros((6, 6))
    for i in range(3):
        for j in range(2):
            for k in range(3):
                mapping[2 * i + j, 2 * k + j] = rotation[i, k]
    return mapping


def fold_encoder_reference(weights: Weights, context: TransferContext, leg_scale: float, orientation_gain: float,
                           pitch: float) -> None:
    default = context.target_slot_default
    weight = weights[layer_key(ENCODER, 0, "weight")].astype(np.float64)
    folded = weight.copy()
    bias = weights[layer_key(ENCODER, 0, "bias")].astype(np.float64).copy()
    for group in (SAGITTAL_LEG_JOINTS, LATERAL_LEG_JOINTS):
        slots = [i for i, name in enumerate(ENCODER_SLOTS) if any(part in name for part in group)]
        for f in range(FUTURE_FRAMES):
            for i in slots:
                position, velocity = encoder_column("pos", f, i), encoder_column("vel", f, i)
                folded[:, position] = leg_scale * weight[:, position]
                folded[:, velocity] = leg_scale * weight[:, velocity]
                bias += (1.0 - leg_scale) * default[i] * weight[:, position]
    orientation_map = pitch_orientation_map(pitch)
    for f in range(FUTURE_FRAMES):
        columns = [encoder_column("ori", f, e) for e in range(6)]
        orientation_weight = weight[:, columns]
        folded[:, columns] = orientation_gain * (orientation_weight @ orientation_map)
        bias += (1.0 - orientation_gain) * (orientation_weight @ UPRIGHT_ORIENTATION)
    weights[layer_key(ENCODER, 0, "weight")] = folded.astype(np.float32)
    weights[layer_key(ENCODER, 0, "bias")] = bias.astype(np.float32)


def dynamic_similarity_gain_scales(context: TransferContext, kp_exponent: float, kd_exponent: float) -> dict[str, dict[str, float]]:
    source, target = context.source, context.target
    scales: dict[str, dict[str, float]] = {"kp_scale": {}, "kd_scale": {}}
    for i, name in enumerate(target.joint_names):
        if name not in source.joint_names or not any(part in name for part in LEG_JOINTS):
            continue
        j = source.joint_names.index(name)
        kp_ratio = MASS_RATIO * LEG_LENGTH_RATIO * source.kp[j] / target.kp[i]
        kd_ratio = MASS_RATIO * LEG_LENGTH_RATIO ** 1.5 * source.kd[j] / target.kd[i]
        key = name.replace("_joint", "")
        scales["kp_scale"][key] = float(np.clip(kp_ratio ** kp_exponent, MIN_GAIN_SCALE, MAX_GAIN_SCALE))
        scales["kd_scale"][key] = float(np.clip(kd_ratio ** kd_exponent, MIN_GAIN_SCALE, MAX_GAIN_SCALE))
    return scales


def apply_reference_frame(context: TransferContext, parameters: ReferenceFrameParameters) -> Weights:
    weights = apply_joint_frame(context, parameters)
    scale_joint_readings(weights, context, parameters.knee_reading, parameters.hip_pitch_reading)
    fold_encoder_reference(weights, context, parameters.leg_reference_scale, parameters.orientation_gain, parameters.reference_pitch)
    context.gain_scales = dynamic_similarity_gain_scales(context, parameters.kp_exponent, parameters.kd_exponent)
    return weights
