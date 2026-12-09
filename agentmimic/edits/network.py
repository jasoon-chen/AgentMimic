from __future__ import annotations

import numpy as np

from agentmimic.sonic import Weights, layer_key, num_layers

PASSTHROUGH_OFFSET = 40.0
VELOCITY_PASSTHROUGH_OFFSET = 80.0


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu_derivative(x):
    return sigmoid(x) * (1.0 + x * (1.0 - sigmoid(x)))


def copy_weights(weights: Weights) -> Weights:
    return {key: np.array(value, copy=True) for key, value in weights.items()}


def get_layer(weights: Weights, prefix: str, index: int) -> tuple[np.ndarray, np.ndarray]:
    return weights[layer_key(prefix, index, "weight")], weights[layer_key(prefix, index, "bias")]


def set_layer(weights: Weights, prefix: str, index: int, weight: np.ndarray, bias: np.ndarray) -> None:
    weights[layer_key(prefix, index, "weight")] = weight.astype(np.float32)
    weights[layer_key(prefix, index, "bias")] = bias.astype(np.float32)


def last_layer_index(weights: Weights, prefix: str) -> int:
    return num_layers(weights, prefix) - 1


def insert_first_layer(weights: Weights, prefix: str, weight: np.ndarray, bias: np.ndarray) -> None:
    for i in reversed(range(num_layers(weights, prefix))):
        for kind in ("weight", "bias"):
            weights[layer_key(prefix, i + 1, kind)] = weights.pop(layer_key(prefix, i, kind))
    set_layer(weights, prefix, 0, weight, bias)


def append_units(weights: Weights, prefix: str, index: int, weight: np.ndarray, bias: np.ndarray) -> int:
    old_weight, old_bias = get_layer(weights, prefix, index)
    weights[layer_key(prefix, index, "weight")] = np.concatenate([old_weight, np.asarray(weight, np.float64).astype(np.float32)])
    weights[layer_key(prefix, index, "bias")] = np.concatenate([old_bias, np.asarray(bias, np.float64).astype(np.float32)])
    next_key = layer_key(prefix, index + 1, "weight")
    next_weight = weights[next_key]
    weights[next_key] = np.concatenate([next_weight, np.zeros((next_weight.shape[0], len(bias)), np.float32)], 1)
    return old_weight.shape[0]


def passthrough_block(read_out: np.ndarray, read_offset: np.ndarray, paired_columns: set[int], offsets: np.ndarray):
    size = len(read_offset)
    num_units = size + len(paired_columns)
    weight = np.zeros((num_units, read_out.shape[1]))
    bias = np.zeros(num_units)
    next_read_out = np.zeros((size, num_units))
    next_read_offset = np.zeros(size)
    row = 0
    for column in range(size):
        if column in paired_columns:
            weight[row], bias[row] = read_out[column], read_offset[column]
            weight[row + 1], bias[row + 1] = -read_out[column], -read_offset[column]
            next_read_out[column, row], next_read_out[column, row + 1] = 1.0, -1.0
            row += 2
        else:
            weight[row], bias[row] = read_out[column], read_offset[column] + offsets[column]
            next_read_out[column, row] = 1.0
            next_read_offset[column] = -offsets[column]
            row += 1
    return weight, bias, next_read_out, next_read_offset
