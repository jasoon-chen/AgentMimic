from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agentmimic.edits.context import TransferContext
from agentmimic.edits.fits import AngleTrigFit, FeatureFit, fit_angle_trig, fit_product
from agentmimic.edits.network import insert_first_layer
from agentmimic.layout import ENCODER_SLOTS, FUTURE_FRAMES, encoder_column, encoder_input_size
from agentmimic.sonic import ENCODER, Weights, layer_key

THIGH_LENGTH, SHANK_LENGTH, HIP_WIDTH = 0.32, 0.50, 0.16
HIP_PITCH_RANGE = (-2.65, 2.98)
HIP_PLUS_KNEE_RANGE = (-2.74, 5.51)
PITCH_SIN_RANGE = (-0.75, 0.75)
FOOT_OFFSET_RANGE = (-1.75, 1.75)
SPEED_JOINTS = ("left_hip_pitch_joint", "right_hip_pitch_joint", "left_knee_joint", "right_knee_joint")
TRIG_SEED = 10211
PRODUCT_SEED = 10212
ORIENTATION_PITCH_SIN = 4
ORIENTATION_ROLL_SIN = 5
NUM_GATE_CONDITIONS = 3


@dataclass(frozen=True)
class LeanCorrectionParameters:
    lean_back: float
    trig_features: int
    product_features: int
    ramp_slope: float
    speed_slope: float
    single_support_gap: float
    single_support_width: float
    slow_speed: float
    slow_width: float
    robot_lean: float
    robot_lean_width: float


def unit(size: int, index: int) -> np.ndarray:
    vector = np.zeros(size)
    vector[index] = 1.0
    return vector


class PrependedLayer:
    def __init__(self, input_size: int, carried_size: int):
        self.input_size = input_size
        self.carried_size = carried_size
        identity = np.eye(carried_size)
        pairs = np.zeros((2 * carried_size, input_size))
        if input_size == carried_size:
            pairs[:carried_size], pairs[carried_size:] = identity, -identity
        else:
            pairs[:carried_size, :carried_size], pairs[:carried_size, carried_size:2 * carried_size] = identity, -identity
            pairs[carried_size:, :carried_size], pairs[carried_size:, carried_size:2 * carried_size] = -identity, identity
        self.rows = [pairs]
        self.biases = [np.zeros(2 * carried_size)]
        self.size = 2 * carried_size

    def add(self, weight, bias) -> int:
        weight = np.atleast_2d(weight)
        bias = np.atleast_1d(bias)
        first = self.size
        self.rows.append(weight)
        self.biases.append(bias)
        self.size += len(weight)
        return first

    def carry(self, row, constant: float = 0.0) -> int:
        return self.add(np.stack([row, -row]), np.array([constant, -constant]))

    def clipped_ramp(self, row, constant: float, slope: float) -> int:
        return self.add(np.stack([slope * row, slope * row]), np.array([slope * constant, slope * (constant - 1.0)]))

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        return np.concatenate(self.rows), np.concatenate(self.biases)


def carried_input(size: int, carried_size: int, column: int) -> np.ndarray:
    return unit(size, column) - unit(size, carried_size + column)


def carried_unit(size: int, index: int) -> np.ndarray:
    return unit(size, index) - unit(size, index + 1)


def lean_back_orientation_change(lean_back: float) -> np.ndarray:
    c, s = np.cos(-lean_back), np.sin(-lean_back)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    change = np.array([rotation[i, j] for i in range(3) for j in range(2)]) - np.array([1.0, 0, 0, 1.0, 0, 0])
    told = np.zeros(encoder_input_size())
    for f in range(FUTURE_FRAMES):
        for e in range(6):
            told[encoder_column("ori", f, e)] = change[e]
    return told


def position_column(name: str, frame: int = 0) -> int:
    return encoder_column("pos", frame, ENCODER_SLOTS.index(name))


def orientation_column(index: int, frame: int = 0) -> int:
    return encoder_column("ori", frame, index)


class LeanGate:
    def __init__(self, parameters: LeanCorrectionParameters):
        self.parameters = parameters
        self.size = encoder_input_size()
        self.hip_trig: AngleTrigFit = fit_angle_trig(*HIP_PITCH_RANGE, parameters.trig_features, TRIG_SEED)
        self.leg_trig: AngleTrigFit = fit_angle_trig(*HIP_PLUS_KNEE_RANGE, parameters.trig_features, TRIG_SEED)
        self.product: FeatureFit = fit_product(np.array([PITCH_SIN_RANGE[0], FOOT_OFFSET_RANGE[0]]),
                                               np.array([PITCH_SIN_RANGE[1], FOOT_OFFSET_RANGE[1]]),
                                               parameters.product_features, PRODUCT_SEED)

    def first_layer(self) -> tuple[np.ndarray, np.ndarray]:
        p = self.parameters
        layer = PrependedLayer(self.size, self.size)
        speed_columns = [encoder_column("vel", f, ENCODER_SLOTS.index(n)) for f in range(FUTURE_FRAMES) for n in SPEED_JOINTS]
        speed_rows = np.zeros((2 * len(speed_columns), self.size))
        for k, column in enumerate(speed_columns):
            speed_rows[2 * k, column] = p.speed_slope
            speed_rows[2 * k + 1, column] = -p.speed_slope
        self.speed_units = layer.add(speed_rows, np.zeros(2 * len(speed_columns)))
        self.num_speed_columns = len(speed_columns)
        self.trig_units = {}
        num_features = p.trig_features
        for side in ("left", "right"):
            hip, knee = position_column(f"{side}_hip_pitch_joint"), position_column(f"{side}_knee_joint")
            hip_features = np.zeros((num_features, self.size))
            hip_features[:, hip] = self.hip_trig.feature_weight
            leg_features = np.zeros((num_features, self.size))
            leg_features[:, hip] = self.leg_trig.feature_weight
            leg_features[:, knee] = self.leg_trig.feature_weight
            self.trig_units[side] = (layer.add(hip_features, self.hip_trig.feature_bias),
                                     layer.add(leg_features, self.leg_trig.feature_bias), hip, knee)
        weight, bias = layer.finish()
        self.first_size = len(weight)
        return weight, bias

    def first_input(self, column: int) -> np.ndarray:
        return carried_input(self.first_size, self.size, column)

    def trig_value(self, side: str, which: int) -> tuple[np.ndarray, float]:
        hip_units, leg_units, hip, knee = self.trig_units[side]
        num_features = self.parameters.trig_features
        row = np.zeros(self.first_size)
        k = which % 2
        if which < 2:
            row[hip_units:hip_units + num_features] = self.hip_trig.readout[:, k]
            row += self.hip_trig.linear[k] * self.first_input(hip)
            return row, self.hip_trig.constant[k]
        row[leg_units:leg_units + num_features] = self.leg_trig.readout[:, k]
        row += self.leg_trig.linear[k] * (self.first_input(hip) + self.first_input(knee))
        return row, self.leg_trig.constant[k]

    def foot_offsets(self):
        height_row, height_constant = np.zeros(self.first_size), 0.0
        forward_row, forward_constant = np.zeros(self.first_size), 0.0
        for side, sign in (("left", 1.0), ("right", -1.0)):
            for which, length in ((0, THIGH_LENGTH), (2, SHANK_LENGTH)):
                row, constant = self.trig_value(side, which)
                height_row -= sign * length * row
                height_constant -= sign * length * constant
                row, constant = self.trig_value(side, which + 1)
                forward_row -= sign * length * row
                forward_constant -= sign * length * constant
        return height_row, height_constant, forward_row, forward_constant

    def mean_speed(self) -> np.ndarray:
        row = np.zeros(self.first_size)
        row[self.speed_units:self.speed_units + 2 * self.num_speed_columns] = 1.0 / (self.parameters.speed_slope * self.num_speed_columns)
        return row

    def second_layer(self) -> tuple[np.ndarray, np.ndarray]:
        p = self.parameters
        layer = PrependedLayer(self.first_size, self.size)
        pitch_sin = -self.first_input(orientation_column(ORIENTATION_PITCH_SIN))
        self.slow_unit = layer.clipped_ramp(-self.mean_speed() / p.slow_width, p.slow_speed / p.slow_width, p.ramp_slope)
        self.lean_units = {}
        for raised, stance in (("left", "right"), ("right", "left")):
            stance_lean = -(self.first_input(position_column(f"{stance}_hip_pitch_joint"))
                            + self.first_input(position_column(f"{stance}_knee_joint"))
                            + self.first_input(position_column(f"{stance}_ankle_pitch_joint")))
            self.lean_units[raised] = layer.clipped_ramp((stance_lean - pitch_sin) / p.robot_lean_width,
                                                         -p.robot_lean / p.robot_lean_width, p.ramp_slope)
        height_row, height_constant, forward_row, forward_constant = self.foot_offsets()
        self.height_unit = layer.carry(height_row, height_constant)
        self.forward_unit = layer.carry(forward_row, forward_constant)
        pitch_row = self.first_input(orientation_column(ORIENTATION_PITCH_SIN))
        product_input = np.outer(self.product.feature_weight[:, 0], pitch_row) + np.outer(self.product.feature_weight[:, 1], forward_row)
        self.product_units = layer.add(product_input, self.product.feature_bias + self.product.feature_weight[:, 1] * forward_constant)
        weight, bias = layer.finish()
        self.second_size = len(weight)
        return weight, bias

    def third_layer(self) -> tuple[np.ndarray, np.ndarray]:
        p = self.parameters
        size = self.second_size
        layer = PrependedLayer(size, self.size)
        self.slow_carry = layer.carry(carried_unit(size, self.slow_unit) / p.ramp_slope)
        self.lean_carry = {side: layer.carry(carried_unit(size, unit_index) / p.ramp_slope)
                           for side, unit_index in self.lean_units.items()}
        gap = carried_unit(size, self.height_unit) + HIP_WIDTH * carried_input(size, self.size, orientation_column(ORIENTATION_ROLL_SIN))
        gap[self.product_units:self.product_units + p.product_features] += self.product.readout
        gap += (self.product.linear[0] * carried_input(size, self.size, orientation_column(ORIENTATION_PITCH_SIN))
                + self.product.linear[1] * carried_unit(size, self.forward_unit))
        self.single_support = {}
        for sign, raised in ((1.0, "left"), (-1.0, "right")):
            self.single_support[raised] = layer.clipped_ramp(sign * gap / p.single_support_width,
                                                             (sign * self.product.constant - p.single_support_gap) / p.single_support_width,
                                                             p.ramp_slope)
        weight, bias = layer.finish()
        self.third_size = len(weight)
        return weight, bias

    def fourth_layer(self) -> tuple[np.ndarray, np.ndarray]:
        p = self.parameters
        size = self.third_size
        layer = PrependedLayer(size, self.size)
        self.gate_units = []
        for raised in ("left", "right"):
            conditions = (carried_unit(size, self.slow_carry) + carried_unit(size, self.single_support[raised]) / p.ramp_slope
                          + carried_unit(size, self.lean_carry[raised]))
            self.gate_units.append(layer.clipped_ramp(conditions, -(NUM_GATE_CONDITIONS - 1.0), p.ramp_slope))
        weight, bias = layer.finish()
        self.fourth_size = len(weight)
        return weight, bias

def apply_lean_correction(weights: Weights, context: TransferContext, parameters: LeanCorrectionParameters) -> Weights:
    gate = LeanGate(parameters)
    layers = [gate.first_layer(), gate.second_layer(), gate.third_layer(), gate.fourth_layer()]
    first = np.asarray(weights[layer_key(ENCODER, 0, "weight")], np.float64)
    size = gate.size
    told_change = first @ lean_back_orientation_change(parameters.lean_back) / parameters.ramp_slope
    reader = np.zeros((first.shape[0], gate.fourth_size))
    reader[:, :size], reader[:, size:2 * size] = first, -first
    for unit_index in gate.gate_units:
        reader[:, unit_index] = told_change
        reader[:, unit_index + 1] = -told_change
    weights[layer_key(ENCODER, 0, "weight")] = reader.astype(np.float32)
    for weight, bias in reversed(layers):
        insert_first_layer(weights, ENCODER, weight, bias)
    return weights
