from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agentmimic.edits.context import TransferContext
from agentmimic.edits.exact_hip_map import spread_history_groups
from agentmimic.edits.fits import FeatureFit, PinConstraint, fit_pinned_features
from agentmimic.edits.kinematics import SIDES, ankle_joint_names, ankle_to_source, ankle_to_target, numerical_jacobian
from agentmimic.edits.name_mapping import map_by_joint_name
from agentmimic.edits.network import PASSTHROUGH_OFFSET, append_units, get_layer, last_layer_index
from agentmimic.layout import ENCODER_SLOTS, FUTURE_FRAMES, decoder_column, encoder_column
from agentmimic.sonic import DECODER, ENCODER, Weights, layer_key

TARGET_SAMPLE_BOX = (np.array([-1.25, -0.45]), np.array([0.8, 0.45]))
NUM_SAMPLES, NUM_HELD_OUT, NUM_IMAGE_SAMPLES = 20000, 5000, 20000
IMAGE_SAMPLE_WEIGHT = 0.03
MAX_IMAGE_TARGET_ROLL = 0.6
SAMPLE_SEED = 721
FORWARD_FIT = dict(seed=7210, gain=2.0, ridge=1e-8)
INVERSE_FIT = dict(seed=7211, gain=3.0, ridge=1e-10)


@dataclass(frozen=True)
class ExactAnkleMapParameters:
    encoder_features: int
    decoder_features: int
    output_features: int
    velocity_step: float
    clamp_margin: float
    clamp_sharpness: float


@dataclass
class AnkleSamples:
    targets: np.ndarray
    sources: np.ndarray
    image_samples: np.ndarray
    image_box: tuple[np.ndarray, np.ndarray]


@dataclass
class AnkleBlock:
    position: np.ndarray
    offset: np.ndarray
    source_weight: np.ndarray


@dataclass
class AnkleInputBlock:
    offset: np.ndarray
    coefficients: list[dict[int, float]]
    source_weight: np.ndarray


def standing_ankle(context: TransferContext) -> np.ndarray:
    target = context.target
    return np.array([target.default_pose[target.joint_index(name)] for name in ankle_joint_names("left")], float)


def construct_samples() -> AnkleSamples:
    low, high = TARGET_SAMPLE_BOX
    rng = np.random.default_rng(SAMPLE_SEED)
    targets = low + (high - low) * rng.random((NUM_SAMPLES, 2))
    low + (high - low) * rng.random((NUM_HELD_OUT, 2))
    sources = ankle_to_source(targets)
    image_low, image_high = sources.min(0), sources.max(0)
    image_samples = image_low + (image_high - image_low) * rng.random((NUM_IMAGE_SAMPLES, 2))
    image_samples = image_samples[np.abs(ankle_to_target(image_samples)[:, 1]) < MAX_IMAGE_TARGET_ROLL]
    return AnkleSamples(targets, sources, image_samples, (image_low, image_high))


def forward_residual(t):
    return ankle_to_source(t) - t


def inverse_residual(s):
    return ankle_to_target(s) - s


def fit_forward(samples: AnkleSamples, stand: np.ndarray, num_features: int) -> FeatureFit:
    low, high = TARGET_SAMPLE_BOX
    jacobian = numerical_jacobian(ankle_to_source, stand[None])[0] - np.eye(2)
    pin = PinConstraint(stand, forward_residual(stand[None])[0], jacobian)
    return fit_pinned_features(samples.targets, forward_residual(samples.targets), np.ones(len(samples.targets)), low, high,
                               num_features, FORWARD_FIT["seed"], pin, FORWARD_FIT["gain"], FORWARD_FIT["ridge"])


def fit_inverse(samples: AnkleSamples, stand: np.ndarray, num_features: int) -> FeatureFit:
    source_stand = ankle_to_source(stand[None])[0]
    inputs = np.r_[samples.sources, samples.image_samples]
    sample_weight = np.r_[np.ones(len(samples.sources)), np.full(len(samples.image_samples), IMAGE_SAMPLE_WEIGHT)]
    jacobian = numerical_jacobian(ankle_to_target, source_stand[None])[0] - np.eye(2)
    pin = PinConstraint(source_stand, inverse_residual(source_stand[None])[0], jacobian)
    low, high = samples.image_box
    return fit_pinned_features(inputs, inverse_residual(inputs), sample_weight, low, high, num_features, INVERSE_FIT["seed"], pin,
                               INVERSE_FIT["gain"], INVERSE_FIT["ridge"])


def finite_difference_terms(step: float, position_weight: np.ndarray, velocity_weight: np.ndarray):
    return [(0.0, position_weight - velocity_weight / step), (step, velocity_weight / step)]


def unit_vector(size: int, index: int) -> np.ndarray:
    vector = np.zeros(size)
    vector[index] = 1.0
    return vector


def add_encoder_ankle_map(weights: Weights, context: TransferContext, fit: FeatureFit, leg_scale: float, step: float) -> None:
    original_first = context.original[layer_key(ENCODER, 0, "weight")].astype(np.float64)
    input_size = original_first.shape[1]
    blocks = []
    for side in SIDES:
        slots = [ENCODER_SLOTS.index(name) for name in ankle_joint_names(side)]
        default = context.target_slot_default[slots]
        for f in range(FUTURE_FRAMES):
            position = [encoder_column("pos", f, i) for i in slots]
            velocity = [encoder_column("vel", f, i) for i in slots]
            position_weight = original_first[:, position]
            velocity_weight = original_first[:, velocity]
            for term_step, source_weight in finite_difference_terms(step, position_weight, velocity_weight):
                reader = np.zeros((2, input_size))
                for c in range(2):
                    reader[c, position[c]] = leg_scale
                    if term_step:
                        reader[c, velocity[c]] = term_step * leg_scale
                blocks.append(AnkleBlock(reader, (1.0 - leg_scale) * default, source_weight))
    rows, biases, columns = [], [], []
    bias_change = np.zeros(get_layer(weights, ENCODER, 1)[1].shape[0])
    for block in blocks:
        rows += [fit.feature_weight @ block.position, block.position, -block.position]
        biases += [fit.feature_weight @ block.offset + fit.feature_bias, block.offset, -block.offset]
        linear = block.source_weight @ fit.linear.T
        columns += [block.source_weight @ fit.readout.T, linear, -linear]
        bias_change += block.source_weight @ fit.constant
    first_new = append_units(weights, ENCODER, 0, np.concatenate(rows), np.concatenate(biases))
    weights[layer_key(ENCODER, 1, "weight")][:, first_new:] = np.concatenate(columns, 1).astype(np.float32)
    bias_key = layer_key(ENCODER, 1, "bias")
    weights[bias_key] = (weights[bias_key].astype(np.float64) + bias_change).astype(np.float32)


def decoder_input_blocks(context: TransferContext, step: float, history_frames: int) -> list[AnkleInputBlock]:
    count = context.num_target_joints
    mapped = map_by_joint_name(context.original, context.source.policy_joint_names, context.target_names)
    source_first = mapped[layer_key(DECODER, 0, "weight")].astype(np.float64)
    _, source_scale = context.source_frame_on_target

    def source_block(block, frames, joints):
        return sum(source_first[:, [decoder_column(count, block, f, j) for j in joints]] for f in frames)

    blocks = []
    for side in SIDES:
        joints = [context.target_policy_index(name) for name in ankle_joint_names(side)]
        default = context.target_default[joints]
        action_scale = context.target_action_scale[joints]
        groups = spread_history_groups(history_frames)
        for anchor, frames in groups.items():
            position = [decoder_column(count, "qrel", anchor, j) for j in joints]
            velocity = [decoder_column(count, "dq", anchor, j) for j in joints]
            for term_step, source_weight in finite_difference_terms(step, source_block("qrel", frames, joints),
                                                                    source_block("dq", frames, joints)):
                coefficients = [{position[c]: 1.0, **({velocity[c]: term_step} if term_step else {})} for c in range(2)]
                blocks.append(AnkleInputBlock(default.copy(), coefficients, source_weight))
        for anchor, frames in groups.items():
            action = [decoder_column(count, "act", anchor, j) for j in joints]
            source_weight = source_block("act", frames, joints) @ np.diag(1 / source_scale[joints])
            blocks.append(AnkleInputBlock(default.copy(), [{action[c]: action_scale[c]} for c in range(2)], source_weight))
    return blocks


def add_decoder_input_ankle_map(weights: Weights, context: TransferContext, fit: FeatureFit, parameters: ExactAnkleMapParameters,
                                history_frames: int) -> None:
    blocks = decoder_input_blocks(context, parameters.velocity_step, history_frames)
    sharpness = parameters.clamp_sharpness
    low, high = TARGET_SAMPLE_BOX[0] - parameters.clamp_margin, TARGET_SAMPLE_BOX[1] + parameters.clamp_margin
    raw_columns = sorted({column for block in blocks for coefficients in block.coefficients for column in coefficients})
    pair_index = {column: i for i, column in enumerate(raw_columns)}
    input_size = get_layer(weights, DECODER, 0)[0].shape[1]
    raw_pairs = np.zeros((2 * len(raw_columns), input_size))
    for column, i in pair_index.items():
        raw_pairs[2 * i, column], raw_pairs[2 * i + 1, column] = 1.0, -1.0
    first_pair = append_units(weights, DECODER, 0, raw_pairs, np.zeros(2 * len(raw_columns)))

    carried_size = get_layer(weights, DECODER, 1)[0].shape[1]

    def carried_value(column):
        unit = first_pair + 2 * pair_index[column]
        return unit_vector(carried_size, unit) - unit_vector(carried_size, unit + 1)

    rows, biases, ramp_units = [], [], {}
    for column in pair_index:
        rows += [carried_value(column), -carried_value(column)]
        biases += [0.0, 0.0]
    for b, block in enumerate(blocks):
        for c in range(2):
            value = sum(coefficient * carried_value(column) for column, coefficient in block.coefficients[c].items())
            ramp_units[(b, c)] = len(rows)
            rows += [sharpness * value, -sharpness * value]
            biases += [sharpness * (block.offset[c] - high[c]), sharpness * (low[c] - block.offset[c])]
    first_carried = append_units(weights, DECODER, 1, np.array(rows), np.array(biases))

    feature_input_size = get_layer(weights, DECODER, 2)[0].shape[1]
    rows, biases, columns = [], [], []
    bias_change = np.zeros(get_layer(weights, DECODER, 3)[1].shape[0])
    for b, block in enumerate(blocks):
        clamped = np.zeros((2, feature_input_size))
        for c in range(2):
            for column, coefficient in block.coefficients[c].items():
                clamped[c, first_carried + 2 * pair_index[column]] += coefficient
                clamped[c, first_carried + 2 * pair_index[column] + 1] -= coefficient
            clamped[c, first_carried + ramp_units[(b, c)]] -= 1.0 / sharpness
            clamped[c, first_carried + ramp_units[(b, c)] + 1] += 1.0 / sharpness
        rows += [fit.feature_weight @ clamped, clamped, -clamped]
        biases += [fit.feature_weight @ block.offset + fit.feature_bias, block.offset, -block.offset]
        linear = block.source_weight @ fit.linear.T
        columns += [block.source_weight @ fit.readout.T, linear, -linear]
        bias_change += block.source_weight @ fit.constant
    first_feature = append_units(weights, DECODER, 2, np.concatenate(rows), np.concatenate(biases))
    weights[layer_key(DECODER, 3, "weight")][:, first_feature:] = np.concatenate(columns, 1).astype(np.float32)
    bias_key = layer_key(DECODER, 3, "bias")
    weights[bias_key] = (weights[bias_key].astype(np.float64) + bias_change).astype(np.float32)


def add_decoder_output_ankle_map(weights: Weights, context: TransferContext, fit: FeatureFit, image_box, parameters: ExactAnkleMapParameters) -> None:
    sharpness = parameters.clamp_sharpness
    low, high = image_box[0] - parameters.clamp_margin, image_box[1] + parameters.clamp_margin
    default, action_scale = context.target_default, context.target_action_scale
    last = last_layer_index(weights, DECODER)
    command_layer, middle_layer = last - 2, last - 1
    command_weight, command_bias = (x.astype(np.float64) for x in get_layer(weights, DECODER, command_layer))
    joints_by_side = {side: [context.target_policy_index(name) for name in ankle_joint_names(side)] for side in SIDES}
    rows, biases, positions = [], [], {}
    for side in SIDES:
        joints = joints_by_side[side]
        command = np.diag(action_scale[joints]) @ command_weight[joints]
        offset = action_scale[joints] * (command_bias[joints] - PASSTHROUGH_OFFSET)
        positions[side] = len(rows)
        rows += list(command) + list(-command) + list(sharpness * command) + list(-sharpness * command)
        biases += (list(offset) + list(-offset) + list(sharpness * (default[joints] + offset - high))
                   + list(sharpness * (low - default[joints] - offset)))
    first_command = append_units(weights, DECODER, command_layer, np.array(rows), np.array(biases))

    middle_input_size = get_layer(weights, DECODER, middle_layer)[0].shape[1]
    final_bias = get_layer(weights, DECODER, last)[1].astype(np.float64).copy()
    num_actions = len(final_bias)
    rows, biases, columns = [], [], []
    for side in SIDES:
        joints = joints_by_side[side]
        start = first_command + positions[side]
        clamped = np.zeros((2, middle_input_size))
        for c in range(2):
            clamped[c, start + c] = 1.0
            clamped[c, start + 2 + c] = -1.0
            clamped[c, start + 4 + c] = -1.0 / sharpness
            clamped[c, start + 6 + c] = 1.0 / sharpness
        offset = default[joints]
        rows += [fit.feature_weight @ clamped, clamped, -clamped]
        biases += [fit.feature_weight @ offset + fit.feature_bias, offset, -offset]
        readout = np.zeros((num_actions, fit.num_features))
        readout[joints] = (fit.readout / action_scale[joints][None, :]).T
        linear = np.zeros((num_actions, 2))
        linear[joints] = np.diag(1 / action_scale[joints]) @ fit.linear.T
        columns += [readout, linear, -linear]
        final_bias[joints] += fit.constant / action_scale[joints]
    first_feature = append_units(weights, DECODER, middle_layer, np.concatenate(rows), np.concatenate(biases))
    weights[layer_key(DECODER, last, "weight")][:, first_feature:] = np.concatenate(columns, 1).astype(np.float32)
    weights[layer_key(DECODER, last, "bias")] = final_bias.astype(np.float32)


def apply_exact_ankle_map(weights: Weights, context: TransferContext, parameters: ExactAnkleMapParameters, leg_reference_scale: float,
                          history_frames: int) -> Weights:
    samples = construct_samples()
    stand = standing_ankle(context)
    add_encoder_ankle_map(weights, context, fit_forward(samples, stand, parameters.encoder_features), leg_reference_scale,
                          parameters.velocity_step)
    add_decoder_input_ankle_map(weights, context, fit_forward(samples, stand, parameters.decoder_features), parameters, history_frames)
    add_decoder_output_ankle_map(weights, context, fit_inverse(samples, stand, parameters.output_features), samples.image_box, parameters)
    return weights
