from __future__ import annotations

import numpy as np

from agentmimic.layout import decoder_column, decoder_input_size, encoder_column, encoder_input_size
from agentmimic.sonic import DECODER, ENCODER, Weights, layer_key, num_layers


def map_by_joint_name(weights: Weights, source_names: list[str], target_names: list[str]) -> Weights:
    mapped = {key: value.copy() for key, value in weights.items()}
    source_count, target_count = len(source_names), len(target_names)
    pairs = [(source_names.index(name), t) for t, name in enumerate(target_names) if name in source_names]

    first = weights[layer_key(DECODER, 0, "weight")]
    first_mapped = np.full((first.shape[0], decoder_input_size(target_count)), 0.0, np.float32)
    shared = decoder_column(target_count, "qrel", 0, 0)
    first_mapped[:, :shared] = first[:, :shared]
    for frame in range(10):
        target_gravity = decoder_column(target_count, "grav", frame, 0)
        source_gravity = decoder_column(source_count, "grav", frame, 0)
        first_mapped[:, target_gravity:target_gravity + 3] = first[:, source_gravity:source_gravity + 3]
        for block in ("qrel", "dq", "act"):
            for s, t in pairs:
                first_mapped[:, decoder_column(target_count, block, frame, t)] = first[:, decoder_column(source_count, block, frame, s)]
    mapped[layer_key(DECODER, 0, "weight")] = first_mapped

    last = num_layers(weights, DECODER) - 1
    last_weight, last_bias = weights[layer_key(DECODER, last, "weight")], weights[layer_key(DECODER, last, "bias")]
    last_weight_mapped = np.full((target_count, last_weight.shape[1]), 0.0, np.float32)
    last_bias_mapped = np.full(target_count, 0.0, np.float32)
    for s, t in pairs:
        last_weight_mapped[t], last_bias_mapped[t] = last_weight[s], last_bias[s]
    mapped[layer_key(DECODER, last, "weight")] = last_weight_mapped
    mapped[layer_key(DECODER, last, "bias")] = last_bias_mapped

    encoder_first = weights[layer_key(ENCODER, 0, "weight")]
    encoder_mapped = np.full((encoder_first.shape[0], encoder_input_size(target_count)), 0.0, np.float32)
    for frame in range(10):
        for e in range(6):
            encoder_mapped[:, encoder_column("ori", frame, e, target_count)] = encoder_first[:, encoder_column("ori", frame, e, source_count)]
        for kind in ("pos", "vel"):
            for s, t in pairs:
                encoder_mapped[:, encoder_column(kind, frame, t, target_count)] = encoder_first[:, encoder_column(kind, frame, s, source_count)]
    mapped[layer_key(ENCODER, 0, "weight")] = encoder_mapped
    return mapped
