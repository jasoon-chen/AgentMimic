from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agentmimic.edits.network import silu, silu_derivative


@dataclass
class FeatureFit:
    feature_weight: np.ndarray
    feature_bias: np.ndarray
    readout: np.ndarray
    linear: np.ndarray
    constant: np.ndarray

    @property
    def num_features(self) -> int:
        return len(self.feature_bias)

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        return silu(x @ self.feature_weight.T + self.feature_bias) @ self.readout + x @ self.linear + self.constant

    def without_linear_term(self) -> FeatureFit:
        return FeatureFit(self.feature_weight, self.feature_bias, self.readout, np.zeros_like(self.linear), self.constant)


@dataclass
class PinConstraint:
    point: np.ndarray
    value: np.ndarray
    jacobian: np.ndarray


def fit_pinned_features(inputs, targets, sample_weight, low, high, num_features: int, seed: int, pin: PinConstraint,
                        gain: float, ridge: float) -> FeatureFit:
    dim = inputs.shape[1]
    rng = np.random.default_rng(seed)
    feature_weight = rng.normal(size=(num_features, dim)) * (2.0 / (high - low)) * gain
    feature_bias = rng.uniform(-2.0, 2.0, num_features) - feature_weight @ ((low + high) / 2)
    row_scale = np.sqrt(sample_weight)[:, None]
    design = np.c_[silu(inputs @ feature_weight.T + feature_bias), inputs, np.ones(len(inputs))] * row_scale
    regularizer = ridge * len(inputs) * np.eye(design.shape[1])
    regularizer[num_features:, num_features:] = 0.0
    normal_matrix = design.T @ design + regularizer
    right_side = design.T @ (targets * row_scale)
    pin_features = feature_weight @ pin.point + feature_bias
    constraint_rows = [np.r_[silu(pin_features), pin.point, 1.0]]
    constraint_values = [pin.value]
    for i in range(dim):
        unit = np.zeros(dim)
        unit[i] = 1.0
        constraint_rows.append(np.r_[silu_derivative(pin_features) * feature_weight[:, i], unit, 0.0])
        constraint_values.append(pin.jacobian[:, i])
    constraints = np.array(constraint_rows)
    size = normal_matrix.shape[0]
    system = np.block([[normal_matrix, constraints.T], [constraints, np.zeros((len(constraints), len(constraints)))]])
    solution = np.linalg.solve(system, np.r_[right_side, np.array(constraint_values)])[:size]
    return FeatureFit(feature_weight, feature_bias, solution[:num_features], solution[num_features:num_features + dim],
                      solution[num_features + dim])


@dataclass
class AngleTrigFit:
    feature_weight: np.ndarray
    feature_bias: np.ndarray
    readout: np.ndarray
    linear: np.ndarray
    constant: np.ndarray


def fit_angle_trig(low: float, high: float, num_features: int, seed: int) -> AngleTrigFit:
    rng = np.random.default_rng(seed)
    feature_weight = rng.normal(size=num_features) * (2.0 / (high - low)) * 3.0
    centers = rng.uniform(low, high, num_features)
    feature_bias = -feature_weight * centers
    angles = np.linspace(low, high, 6000)
    design = np.c_[silu(np.outer(angles, feature_weight) + feature_bias), angles, np.ones_like(angles)]
    targets = np.c_[np.cos(angles), np.sin(angles)]
    solution = np.linalg.lstsq(design, targets, rcond=None)[0]
    return AngleTrigFit(feature_weight, feature_bias, solution[:num_features], solution[num_features],
                        solution[num_features + 1])


def fit_product(low: np.ndarray, high: np.ndarray, num_features: int, seed: int, grid_size: int = 241) -> FeatureFit:
    rng = np.random.default_rng(seed)
    feature_weight = rng.normal(size=(num_features, 2)) * (2.0 / (high - low)) * 2.0
    centers = low + (high - low) * rng.random((num_features, 2))
    feature_bias = -(feature_weight * centers).sum(1)
    axes = [np.linspace(low[i], high[i], grid_size) for i in range(2)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
    design = np.c_[silu(points @ feature_weight.T + feature_bias), points, np.ones(len(points))]
    solution = np.linalg.lstsq(design, points[:, 0] * points[:, 1], rcond=None)[0]
    return FeatureFit(feature_weight, feature_bias, solution[:num_features], solution[num_features:num_features + 2],
                      solution[num_features + 2])
