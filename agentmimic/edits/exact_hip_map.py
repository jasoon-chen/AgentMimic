from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from agentmimic.edits.context import TransferContext
from agentmimic.edits.fits import FeatureFit, PinConstraint, fit_pinned_features
from agentmimic.edits.kinematics import SIDES, ExactHipMap, LinearHipMap, hip_joint_names
from agentmimic.edits.name_mapping import map_by_joint_name
from agentmimic.edits.network import (PASSTHROUGH_OFFSET, VELOCITY_PASSTHROUGH_OFFSET, get_layer, insert_first_layer,
                                      last_layer_index, passthrough_block, set_layer)
from agentmimic.layout import ENCODER_SLOTS, FUTURE_FRAMES, HISTORY_FRAMES, decoder_column, decoder_input_size, encoder_column
from agentmimic.robots import joint_ranges
from agentmimic.sonic import DECODER, ENCODER, Weights, layer_key

FORWARD_SAMPLE_BOX = (np.array([-2.5, -0.5, -1.6]), np.array([2.0, 1.0, 1.6]))
INVERSE_SAMPLE_BOX = (np.array([-2.5, -0.5, -1.6]), np.array([2.0, 0.8, 1.6]))
RIGHT_SIDE_MIRROR = np.array([1.0, -1.0, -1.0])
NUM_BOX_SAMPLES, NUM_RANGE_SAMPLES, NUM_HELD_OUT = 60000, 40000, 10000
RANGE_SAMPLE_WEIGHT = 0.03
MAX_SOURCE_ROLL = 1.35
MAX_TARGET_ROLL_FROM_TILT = 1.40
FIT_GAIN = 2.0
FIT_RIDGE = 1e-10
GATE_RAMP_SLOPE = 500.0
GATE_JOINTS = ("left_hip_pitch_joint", "right_hip_pitch_joint", "left_knee_joint", "right_knee_joint")
HIP_ROLL_JOINTS = (("left_hip_roll_joint", 1.0), ("right_hip_roll_joint", -1.0))


@dataclass(frozen=True)
class ExactHipMapParameters:
    num_features: int
    decoder_history_frames: int
    command_history_frames: int
    velocity_step: float
    clamp_margin: float
    clamp_sharpness: float
    hip_roll_reading_offset: float
    hip_roll_gate_start: float
    hip_roll_gate_width: float


@dataclass
class SideFits:
    joint_names: list[str]
    linear: LinearHipMap
    forward: FeatureFit
    inverse: FeatureFit
    forward_box: tuple[np.ndarray, np.ndarray]
    inverse_box: tuple[np.ndarray, np.ndarray]

    @property
    def jacobian_inverse(self) -> np.ndarray:
        return np.linalg.inv(self.linear.jacobian)


@dataclass
class FeatureBlock:
    side: str
    feature_rows: np.ndarray
    offset: np.ndarray
    coefficients: list[dict[int, float]]
    feature_weight: np.ndarray
    linear_weight: np.ndarray
    is_command: bool


@dataclass
class InputStages:
    layers: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    read_out: np.ndarray | None = None
    read_offset: np.ndarray | None = None


def mirrored_box(box: tuple[np.ndarray, np.ndarray], mirror: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.minimum(box[0] * mirror, box[1] * mirror), np.maximum(box[0] * mirror, box[1] * mirror)


def fit_side(context: TransferContext, side_index: int, side: str, num_features: int) -> SideFits:
    names = hip_joint_names(side)
    exact: ExactHipMap = context.exact_hip_maps[side]
    linear = context.linear_hip_maps[side]
    jacobian = linear.jacobian
    inverse = np.linalg.inv(jacobian)
    source_stand, target_stand = linear.source_stand, linear.target_stand

    def forward_residual(x):
        return exact.to_source(x) - source_stand - (x - target_stand) @ inverse.T

    def inverse_residual(s):
        return exact.to_target(s) - target_stand - (s - source_stand) @ jacobian.T

    mirror = np.ones(3) if side == "left" else RIGHT_SIDE_MIRROR
    rng = np.random.default_rng(100 + side_index)

    def uniform(low, high, count):
        return low + (high - low) * rng.random((count, 3))

    def plausible(source_angles):
        return np.abs(source_angles[:, 1]) < MAX_SOURCE_ROLL

    low, high = mirrored_box(FORWARD_SAMPLE_BOX, mirror)
    target_range = joint_ranges(context.target_compiled.model, names)
    box_samples = uniform(low, high, NUM_BOX_SAMPLES)
    keep_box = plausible(exact.to_source(box_samples))
    range_samples = uniform(target_range[:, 0], target_range[:, 1], NUM_RANGE_SAMPLES)
    keep_range = plausible(exact.to_source(range_samples))
    uniform(low, high, NUM_HELD_OUT)
    forward_inputs = np.r_[box_samples[keep_box], range_samples[keep_range]]
    forward_weights = np.r_[np.ones(keep_box.sum()), np.full(keep_range.sum(), RANGE_SAMPLE_WEIGHT)]

    low, high = mirrored_box(INVERSE_SAMPLE_BOX, mirror)
    source_range = joint_ranges(context.source_compiled.model, names)
    box_targets = uniform(low, high, NUM_BOX_SAMPLES)
    box_sources = exact.to_source(box_targets)
    keep_box = plausible(box_sources)
    range_sources = uniform(source_range[:, 0], source_range[:, 1], NUM_RANGE_SAMPLES)
    range_targets = exact.to_target(range_sources)
    keep_range = plausible(range_sources) & (np.abs(range_targets[:, 1] - exact.target_tilt) < MAX_TARGET_ROLL_FROM_TILT)
    uniform(low, high, NUM_HELD_OUT)
    inverse_inputs = np.r_[box_sources[keep_box], range_sources[keep_range]]
    inverse_weights = np.r_[np.ones(keep_box.sum()), np.full(keep_range.sum(), RANGE_SAMPLE_WEIGHT)]

    forward_jacobian = exact.to_source_jacobian(target_stand[None])[0] - inverse
    step = 1e-6
    inverse_jacobian = np.stack([(exact.to_target(source_stand + step * e) - exact.to_target(source_stand - step * e)) / (2 * step)
                                 for e in np.eye(3)], -1) - jacobian
    forward = fit_pinned_features(
        forward_inputs, forward_residual(forward_inputs), forward_weights, target_range[:, 0], target_range[:, 1], num_features,
        10 + side_index, PinConstraint(target_stand, forward_residual(target_stand[None])[0], forward_jacobian), FIT_GAIN, FIT_RIDGE)
    inverse_fit = fit_pinned_features(
        inverse_inputs, inverse_residual(inverse_inputs), inverse_weights, box_sources[keep_box].min(0), box_sources[keep_box].max(0),
        num_features, 20 + side_index, PinConstraint(source_stand, inverse_residual(source_stand[None])[0], inverse_jacobian),
        FIT_GAIN, FIT_RIDGE)
    return SideFits(names, linear, forward, inverse_fit, (forward_inputs.min(0), forward_inputs.max(0)),
                    (inverse_inputs.min(0), inverse_inputs.max(0)))


def fit_hip_maps(context: TransferContext, num_features: int) -> dict[str, SideFits]:
    return {side: fit_side(context, i, side, num_features) for i, side in enumerate(SIDES)}


def spread_history_groups(num_anchors: int) -> dict[int, list[int]]:
    anchors = sorted(set(int(round(x)) for x in np.linspace(HISTORY_FRAMES - 1, 0, num_anchors)))
    groups = {a: [] for a in anchors}
    for frame in range(HISTORY_FRAMES):
        groups[min(anchors, key=lambda a: (abs(a - frame), -a))].append(frame)
    return groups


def feature_rows(size: int, num_features: int, columns: list[int], weight: np.ndarray, extra_columns=None, extra_scale: float = 0.0):
    rows = np.zeros((num_features, size))
    rows[:, columns] = weight
    if extra_columns is not None:
        rows[:, extra_columns] = extra_scale * weight
    return rows


def encoder_passthrough_offsets(size: int) -> np.ndarray:
    offsets = np.full(size, PASSTHROUGH_OFFSET)
    for f in range(FUTURE_FRAMES):
        for i in range(len(ENCODER_SLOTS)):
            offsets[encoder_column("vel", f, i)] = VELOCITY_PASSTHROUGH_OFFSET
    return offsets


def decoder_passthrough_offsets(num_joints: int) -> np.ndarray:
    offsets = np.full(decoder_input_size(num_joints), PASSTHROUGH_OFFSET)
    for f in range(HISTORY_FRAMES):
        for j in range(num_joints):
            offsets[decoder_column(num_joints, "dq", f, j)] = VELOCITY_PASSTHROUGH_OFFSET
        for j in range(3):
            offsets[decoder_column(num_joints, "ang_vel", f, j)] = VELOCITY_PASSTHROUGH_OFFSET
    return offsets


def add_encoder_hip_map(weights: Weights, context: TransferContext, fits: dict[str, SideFits], leg_scale: float, step: float) -> None:
    original_first = context.original[layer_key(ENCODER, 0, "weight")].astype(np.float64)
    first, first_bias = (x.astype(np.float64) for x in get_layer(weights, ENCODER, 0))
    size = first.shape[1]
    offsets = encoder_passthrough_offsets(size)
    rows, biases, columns = [np.eye(size)], [offsets], [first.copy()]
    bias = first_bias.copy()
    for side, side_fits in fits.items():
        fit = side_fits.forward
        slots = [ENCODER_SLOTS.index(name) for name in side_fits.joint_names]
        scale = np.diag([leg_scale] * 3)
        default = context.target_slot_default[slots]
        input_weight = fit.feature_weight @ scale
        input_bias = fit.feature_weight @ ((np.eye(3) - scale) @ default) + fit.feature_bias
        for f in range(FUTURE_FRAMES):
            position = [encoder_column("pos", f, i) for i in slots]
            velocity = [encoder_column("vel", f, i) for i in slots]
            position_weight = original_first[:, position]
            velocity_weight = original_first[:, velocity]
            columns[0][:, position] += position_weight @ fit.linear.T @ scale
            bias = bias + position_weight @ (fit.linear.T @ ((np.eye(3) - scale) @ default) + fit.constant)
            rows.append(feature_rows(size, fit.num_features, position, input_weight))
            biases.append(input_bias)
            columns[0][:, velocity] += velocity_weight @ fit.linear.T @ scale
            rows.append(feature_rows(size, fit.num_features, position, input_weight, velocity, step))
            biases.append(input_bias)
            columns += [position_weight @ fit.readout.T - velocity_weight @ fit.readout.T / step, velocity_weight @ fit.readout.T / step]
    bias = bias - columns[0] @ offsets
    set_layer(weights, ENCODER, 0, np.concatenate(columns, 1), bias)
    insert_first_layer(weights, ENCODER, np.concatenate(rows), np.concatenate(biases))


class HipDecoderMap:
    def __init__(self, context: TransferContext, fits: dict[str, SideFits], parameters: ExactHipMapParameters, hip_pitch_reading: float):
        self.context = context
        self.fits = fits
        self.parameters = parameters
        self.hip_pitch_reading = hip_pitch_reading
        self.count = context.num_target_joints
        self.source_default, self.source_scale = context.source_frame_on_target
        mapped = map_by_joint_name(context.original, context.source.policy_joint_names, context.target_names)
        self.source_first = mapped[layer_key(DECODER, 0, "weight")].astype(np.float64)

    def joints(self, side: str) -> list[int]:
        return [self.context.target_policy_index(name) for name in self.fits[side].joint_names]

    def columns(self, block: str, frame: int, joints: list[int]) -> list[int]:
        return [decoder_column(self.count, block, frame, j) for j in joints]

    def source_block(self, block: str, frames: list[int], joints: list[int]) -> np.ndarray:
        return sum(self.source_first[:, self.columns(block, f, joints)] for f in frames)

    def feature_blocks(self) -> list[FeatureBlock]:
        step = self.parameters.velocity_step
        reading = np.array([self.hip_pitch_reading, 1.0, 1.0])
        blocks, row = [], decoder_input_size(self.count)
        num_features = self.parameters.num_features
        for side, side_fits in self.fits.items():
            joints = self.joints(side)
            default = self.context.target_default[joints]
            fit = side_fits.forward
            for anchor, frames in spread_history_groups(self.parameters.decoder_history_frames).items():
                position = self.columns("qrel", anchor, joints)
                velocity = self.columns("dq", anchor, joints)
                position_weight = self.source_block("qrel", frames, joints)
                velocity_weight = self.source_block("dq", frames, joints)
                for kind_step in (0.0, step):
                    coefficients = [{position[i]: reading[i], **({velocity[i]: kind_step} if kind_step else {})} for i in range(3)]
                    if kind_step:
                        linear_weight = velocity_weight @ fit.linear.T / step
                    else:
                        linear_weight = position_weight @ fit.linear.T - velocity_weight @ fit.linear.T / step
                    blocks.append(FeatureBlock(side, np.arange(row, row + num_features), default.copy(), coefficients,
                                               fit.feature_weight, linear_weight, False))
                    row += num_features
            for anchor, frames in spread_history_groups(self.parameters.command_history_frames).items():
                action = self.columns("act", anchor, joints)
                action_weight = self.source_block("act", frames, joints) @ np.diag(1 / self.source_scale[joints])
                coefficients = [{action[i]: self.context.target_action_scale[joints][i]} for i in range(3)]
                blocks.append(FeatureBlock(side, np.arange(row, row + num_features), default.copy(), coefficients,
                                           fit.feature_weight, action_weight @ fit.linear.T, True))
                row += num_features
        return blocks

    def add_feature_layer(self, weights: Weights) -> None:
        step = self.parameters.velocity_step
        num_features = self.parameters.num_features
        first, first_bias = (x.astype(np.float64) for x in get_layer(weights, DECODER, 0))
        size = first.shape[1]
        offsets = decoder_passthrough_offsets(self.count)
        rows, biases, columns = [np.eye(size)], [offsets], [first.copy()]
        bias = first_bias.copy()
        for side, side_fits in self.fits.items():
            fit = side_fits.forward
            joints = self.joints(side)
            default = self.context.target_default[joints]
            reading = np.diag([self.hip_pitch_reading, 1.0, 1.0])
            input_weight = fit.feature_weight @ reading
            input_bias = fit.feature_weight @ default + fit.feature_bias
            for anchor, frames in spread_history_groups(self.parameters.decoder_history_frames).items():
                position = self.columns("qrel", anchor, joints)
                velocity = self.columns("dq", anchor, joints)
                position_weight = self.source_block("qrel", frames, joints)
                velocity_weight = self.source_block("dq", frames, joints)
                bias = bias + position_weight @ fit.constant
                rows.append(feature_rows(size, num_features, position, input_weight))
                biases.append(input_bias)
                shifted = np.zeros((num_features, size))
                shifted[:, position] = input_weight
                shifted[:, velocity] = step * fit.feature_weight
                rows.append(shifted)
                biases.append(input_bias)
                columns += [position_weight @ fit.readout.T - velocity_weight @ fit.readout.T / step,
                            velocity_weight @ fit.readout.T / step]
            action_scale = self.context.target_action_scale[joints]
            command_weight = fit.feature_weight @ np.diag(action_scale)
            for anchor, frames in spread_history_groups(self.parameters.command_history_frames).items():
                action = self.columns("act", anchor, joints)
                action_weight = self.source_block("act", frames, joints) @ np.diag(1 / self.source_scale[joints])
                bias = bias + action_weight @ fit.constant
                rows.append(feature_rows(size, num_features, action, command_weight))
                biases.append(input_bias)
                columns.append(action_weight @ fit.readout.T)
        bias = bias - columns[0] @ offsets
        set_layer(weights, DECODER, 0, np.concatenate(columns, 1), bias)
        insert_first_layer(weights, DECODER, np.concatenate(rows), np.concatenate(biases))

    def add_bounded_output(self, weights: Weights) -> None:
        sharpness = self.parameters.clamp_sharpness
        margin = self.parameters.clamp_margin
        last = last_layer_index(weights, DECODER)
        output_weight, output_bias = (x.astype(np.float64) for x in get_layer(weights, DECODER, last))
        num_actions = output_weight.shape[0]
        rows, biases = [output_weight], [output_bias + PASSTHROUGH_OFFSET]
        positions, start = {}, num_actions
        for side, side_fits in self.fits.items():
            joints = self.joints(side)
            command_map = side_fits.jacobian_inverse @ np.diag(self.context.target_action_scale[joints])
            command = command_map @ output_weight[joints]
            command_bias = command_map @ output_bias[joints]
            low = side_fits.inverse_box[0] - margin
            high = side_fits.inverse_box[1] + margin
            source_stand = side_fits.linear.source_stand
            rows += [command, -command, sharpness * command, -sharpness * command]
            biases += [command_bias, -command_bias, sharpness * (source_stand + command_bias - high),
                       sharpness * (low - source_stand - command_bias)]
            positions[side] = start
            start += 12
        bounded_first = np.concatenate(rows)
        bounded_first_bias = np.concatenate(biases)
        num_inputs = bounded_first.shape[0]

        middle_rows = [np.zeros((num_actions, num_inputs))]
        middle_rows[0][:, :num_actions] = np.eye(num_actions)
        middle_biases = [np.zeros(num_actions)]
        for side, side_fits in self.fits.items():
            fit = side_fits.inverse
            first_unit = positions[side]
            plus, minus = first_unit + np.arange(3), first_unit + 3 + np.arange(3)
            ramp_high, ramp_low = first_unit + 6 + np.arange(3), first_unit + 9 + np.arange(3)
            features = np.zeros((fit.num_features, num_inputs))
            features[:, plus] = fit.feature_weight
            features[:, minus] = -fit.feature_weight
            features[:, ramp_high] = -fit.feature_weight / sharpness
            features[:, ramp_low] = fit.feature_weight / sharpness
            middle_rows.append(features)
            middle_biases.append(fit.feature_weight @ side_fits.linear.source_stand + fit.feature_bias)

        final_columns = [np.eye(num_actions)]
        final_bias = np.full(num_actions, -PASSTHROUGH_OFFSET)
        for side, side_fits in self.fits.items():
            joints = self.joints(side)
            action_scale = self.context.target_action_scale[joints]
            readout = np.zeros((num_actions, side_fits.inverse.num_features))
            readout[joints] = (side_fits.inverse.readout / action_scale[None, :]).T
            final_columns.append(readout)
            final_bias[joints] += side_fits.inverse.constant / action_scale
        for side, side_fits in self.fits.items():
            first_unit = positions[side]
            pair_rows = np.zeros((6, num_inputs))
            pair_bias = np.zeros(6)
            for i in range(3):
                pair_rows[i, first_unit + i], pair_rows[i, first_unit + 3 + i] = 1.0, -1.0
                pair_rows[i, first_unit + 9 + i], pair_rows[i, first_unit + 6 + i] = 1.0 / sharpness, -1.0 / sharpness
                pair_bias[i] = side_fits.linear.source_stand[i]
                pair_rows[3 + i], pair_bias[3 + i] = -pair_rows[i], -pair_bias[i]
            middle_rows.append(pair_rows)
            middle_biases.append(pair_bias)
            joints = self.joints(side)
            linear_columns = np.zeros((num_actions, 6))
            linear_columns[np.ix_(joints, range(3))] = np.diag(1 / self.context.target_action_scale[joints]) @ side_fits.inverse.linear.T
            linear_columns[:, 3:] = -linear_columns[:, :3]
            final_columns.append(linear_columns)

        set_layer(weights, DECODER, last, bounded_first, bounded_first_bias)
        set_layer(weights, DECODER, last + 1, np.concatenate(middle_rows), np.concatenate(middle_biases))
        set_layer(weights, DECODER, last + 2, np.concatenate(final_columns, 1), final_bias)

    def exact_columns(self) -> set[int]:
        hips = [self.context.target_policy_index(name) for side in SIDES for name in hip_joint_names(side)]
        columns = set()
        for anchor in spread_history_groups(self.parameters.decoder_history_frames):
            columns |= {decoder_column(self.count, block, anchor, j) for block in ("qrel", "dq") for j in hips}
        for anchor in spread_history_groups(self.parameters.command_history_frames):
            columns |= {decoder_column(self.count, "act", anchor, j) for j in hips}
        return columns

    def hip_roll_reading_stages(self, paired: set[int], offsets: np.ndarray) -> tuple[InputStages, np.ndarray, np.ndarray]:
        size = decoder_input_size(self.count)
        names = self.context.target_names
        read_out, read_offset = np.eye(size), np.zeros(size)
        stages = InputStages()
        weight, bias, next_read_out, next_read_offset = passthrough_block(read_out, read_offset, paired, offsets)
        gate_columns = [decoder_column(self.count, "dq", f, names.index(n)) for f in range(HISTORY_FRAMES) for n in GATE_JOINTS]
        speed_units = np.concatenate([np.stack([GATE_RAMP_SLOPE * read_out[c], -GATE_RAMP_SLOPE * read_out[c]]) for c in gate_columns])
        stages.layers.append((np.concatenate([weight, speed_units]), np.concatenate([bias, np.zeros(len(speed_units))])))
        speed_positions = np.arange(weight.shape[0], weight.shape[0] + len(speed_units))
        raw_read_out = np.concatenate([next_read_out, np.zeros((size, len(speed_units)))], 1)
        raw_read_offset = next_read_offset

        weight, bias, next_read_out, next_read_offset = passthrough_block(raw_read_out, raw_read_offset, paired, offsets)
        rows, biases = [weight], [bias]
        perceived_offset = next_read_offset.copy()
        start, width, reading_offset = (self.parameters.hip_roll_gate_start, self.parameters.hip_roll_gate_width,
                                        self.parameters.hip_roll_reading_offset)
        mean_speed = np.zeros((1, raw_read_out.shape[1]))
        mean_speed[0, speed_positions] = GATE_RAMP_SLOPE / (GATE_RAMP_SLOPE * len(gate_columns))
        rows += [mean_speed, mean_speed.copy()]
        biases += [np.array([-GATE_RAMP_SLOPE * start]), np.array([-GATE_RAMP_SLOPE * (start + width)])]
        gate_column = np.zeros(size)
        for name, sign in HIP_ROLL_JOINTS:
            for f in range(HISTORY_FRAMES):
                gate_column[decoder_column(self.count, "qrel", f, names.index(name))] = -sign * reading_offset / (GATE_RAMP_SLOPE * width)
        stages.layers.append((np.concatenate(rows), np.concatenate(biases)))
        stages.read_out = np.concatenate([next_read_out, np.stack([gate_column, -gate_column], 1)], 1)
        stages.read_offset = perceived_offset
        return stages, raw_read_out, raw_read_offset

    def add_bounded_inputs(self, weights: Weights) -> None:
        sharpness = self.parameters.clamp_sharpness
        margin = self.parameters.clamp_margin
        size = decoder_input_size(self.count)
        paired = self.exact_columns()
        offsets = decoder_passthrough_offsets(self.count)
        stages, raw_read_out, raw_read_offset = self.hip_roll_reading_stages(paired, offsets)
        perceived_read_out, perceived_offset = stages.read_out, stages.read_offset
        last_stage_weight, last_stage_bias = stages.layers[-1]
        num_stage_units = last_stage_weight.shape[0]

        blocks = self.feature_blocks()
        ramp_rows, ramp_biases, ramp_units = [], [], {}
        for b, block in enumerate(blocks):
            low, high = self.fits[block.side].forward_box
            block_margin = np.full(3, margin)
            if not block.is_command:
                block_margin[1] += self.parameters.hip_roll_reading_offset
            low, high = low - block_margin, high + block_margin
            for c in range(3):
                selector = np.zeros(size)
                selector[list(block.coefficients[c])] = list(block.coefficients[c].values())
                value_row = selector @ raw_read_out
                value_offset = selector @ raw_read_offset + block.offset[c]
                ramp_units[(b, c)] = (num_stage_units + len(ramp_rows), num_stage_units + len(ramp_rows) + 1)
                ramp_rows += [sharpness * value_row, -sharpness * value_row]
                ramp_biases += [sharpness * (value_offset - high[c]), sharpness * (low[c] - value_offset)]
        num_ramps = len(ramp_rows)
        stages.layers[-1] = (np.concatenate([last_stage_weight, np.array(ramp_rows)]),
                             np.concatenate([last_stage_bias, np.array(ramp_biases)]))
        extended_read_out = np.concatenate([perceived_read_out, np.zeros((size, num_ramps))], 1)

        feature_layer, feature_bias = (x.astype(np.float64) for x in get_layer(weights, DECODER, 0))
        composed = (feature_layer @ perceived_read_out).astype(np.float32)
        composed_bias = (feature_bias + feature_layer @ perceived_offset).astype(np.float32)
        clamp_columns = np.zeros((feature_layer.shape[0], num_ramps))
        for b, block in enumerate(blocks):
            for c in range(3):
                high_unit, low_unit = (u - num_stage_units for u in ramp_units[(b, c)])
                clamp_columns[block.feature_rows, high_unit] = -block.feature_weight[:, c] / sharpness
                clamp_columns[block.feature_rows, low_unit] = block.feature_weight[:, c] / sharpness
        layer = np.concatenate([composed, clamp_columns.astype(np.float32)], 1)

        pair_rows, pair_biases, linear_columns = [], [], []
        for b, block in enumerate(blocks):
            for c in range(3):
                row = np.zeros(extended_read_out.shape[1])
                row_offset = block.offset[c]
                for column, coefficient in block.coefficients[c].items():
                    row[:perceived_read_out.shape[1]] += coefficient * perceived_read_out[column]
                    row_offset += coefficient * perceived_offset[column]
                high_unit, low_unit = ramp_units[(b, c)]
                row[low_unit] += 1.0 / sharpness
                row[high_unit] -= 1.0 / sharpness
                pair_rows += [row, -row]
                pair_biases += [row_offset, -row_offset]
                linear_columns += [block.linear_weight[:, c], -block.linear_weight[:, c]]
        layer = np.concatenate([layer, np.array(pair_rows).astype(np.float32)])
        layer_bias = np.concatenate([composed_bias, np.array(pair_biases).astype(np.float32)])
        next_key = layer_key(DECODER, 1, "weight")
        weights[next_key] = np.concatenate([weights[next_key], np.stack(linear_columns, 1).astype(np.float32)], 1)
        weights[layer_key(DECODER, 0, "weight")] = layer
        weights[layer_key(DECODER, 0, "bias")] = layer_bias
        for stage_weight, stage_bias in reversed(stages.layers):
            insert_first_layer(weights, DECODER, stage_weight, stage_bias)


def apply_exact_hip_map(weights: Weights, context: TransferContext, parameters: ExactHipMapParameters, leg_reference_scale: float,
                        hip_pitch_reading: float) -> Weights:
    fits = fit_hip_maps(context, parameters.num_features)
    add_encoder_hip_map(weights, context, fits, leg_reference_scale, parameters.velocity_step)
    decoder_map = HipDecoderMap(context, fits, parameters, hip_pitch_reading)
    decoder_map.add_feature_layer(weights)
    decoder_map.add_bounded_output(weights)
    decoder_map.add_bounded_inputs(weights)
    return weights

