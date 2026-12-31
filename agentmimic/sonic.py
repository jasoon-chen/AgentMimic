from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

ENCODER = "encoder"
DECODER = "decoder"
QUANTIZER_KEYS = ("shift", "scale", "offset", "width")
QUANTIZER_GROUP_SIZE = 32
ONNX_ENCODER_LAYERS = (0, 2, 4, 6, 8)
ONNX_QUANTIZER_OPS = {"Add": "shift", "Mul": "scale", "Sub": "offset", "Div": "width"}

Weights = dict[str, np.ndarray]


def layer_key(prefix: str, index: int, kind: str) -> str:
    return f"{prefix}.{index}.{kind}"


def quantizer_key(name: str) -> str:
    return f"{ENCODER}.quantizer.{name}"


def num_layers(weights: Weights, prefix: str) -> int:
    count = 0
    while layer_key(prefix, count, "weight") in weights:
        count += 1
    return count


def load_sonic_weights(encoder_onnx: str | Path, decoder_onnx: str | Path) -> Weights:
    import onnx
    from onnx import numpy_helper

    weights: Weights = {}
    encoder = onnx.load(str(encoder_onnx))
    initializers = {t.name: numpy_helper.to_array(t) for t in encoder.graph.initializer}
    for i, onnx_index in enumerate(ONNX_ENCODER_LAYERS):
        source = f"module.encoders.g1.module.{onnx_index}"
        weights[layer_key(ENCODER, i, "weight")] = initializers[f"{source}.weight"].astype(np.float32)
        weights[layer_key(ENCODER, i, "bias")] = initializers[f"{source}.bias"].astype(np.float32)
    constants = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in encoder.graph.node if n.op_type == "Constant"}
    found: dict[str, np.ndarray] = {}
    for node in encoder.graph.node:
        if node.name.startswith("/quantizer/") and node.op_type in ONNX_QUANTIZER_OPS and node.op_type not in found:
            values = [constants[i] for i in node.input if i in constants]
            if values:
                found[node.op_type] = values[0].astype(np.float32).reshape(-1)
    for op_type, name in ONNX_QUANTIZER_OPS.items():
        weights[quantizer_key(name)] = found[op_type]

    decoder = onnx.load(str(decoder_onnx))
    initializers = {t.name: numpy_helper.to_array(t) for t in decoder.graph.initializer}
    matmuls = [n for n in decoder.graph.node if n.op_type == "MatMul"]
    for i, node in enumerate(matmuls):
        weights[layer_key(DECODER, i, "weight")] = initializers[node.input[1]].T.astype(np.float32).copy()
        weights[layer_key(DECODER, i, "bias")] = initializers[f"module.decoders.g1_dyn.module.{2 * i}.bias"].astype(np.float32)
    return weights


def save_weights(weights: Weights, path: str | Path) -> None:
    np.savez(path, **weights)


def weights_digest(weights: Weights) -> str:
    digest = hashlib.sha256()
    for key in sorted(weights):
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(weights[key]).tobytes())
    return digest.hexdigest()


def load_weights(path: str | Path) -> Weights:
    with np.load(path) as stored:
        return {key: stored[key] for key in stored.files}


def silu(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return x / (1.0 + np.exp(-x))


def mlp(weights: Weights, prefix: str, x: np.ndarray) -> np.ndarray:
    count = num_layers(weights, prefix)
    for i in range(count):
        x = weights[layer_key(prefix, i, "weight")] @ x + weights[layer_key(prefix, i, "bias")]
        if i < count - 1:
            x = silu(x)
    return x


class SonicPolicy:
    """Numpy forward pass of the SONIC encoder and decoder."""

    def __init__(self, weights: Weights):
        self.weights = weights
        self.quantizer = {name: weights[quantizer_key(name)] for name in QUANTIZER_KEYS}

    def encode(self, reference: np.ndarray) -> np.ndarray:
        h = mlp(self.weights, ENCODER, np.asarray(reference, np.float32))
        q = self.quantizer
        levels = np.tanh(h.reshape(-1, QUANTIZER_GROUP_SIZE) + q["shift"]) * q["scale"] - q["offset"]
        return (np.round(levels) / q["width"]).reshape(-1)

    def decode(self, observation: np.ndarray) -> np.ndarray:
        return mlp(self.weights, DECODER, np.asarray(observation, np.float32)).astype(float)
