from __future__ import annotations

import numpy as np

from agentmimic.edits.context import TransferContext
from agentmimic.layout import FUTURE_FRAMES, NUM_SLOTS, ORIENTATION_SIZE, encoder_column, encoder_input_size
from agentmimic.sonic import ENCODER, Weights, layer_key


def future_reading_matrix(frame_scale: float, velocity_scale: float) -> np.ndarray:
    size = encoder_input_size()
    reading = np.zeros((size, size))
    last_frame = FUTURE_FRAMES - 1
    for frame in range(FUTURE_FRAMES):
        for kind, count in (("pos", NUM_SLOTS), ("vel", NUM_SLOTS), ("ori", ORIENTATION_SIZE)):
            gain = velocity_scale if kind == "vel" else 1.0
            position = frame * frame_scale
            lower = int(np.floor(position))
            fraction = position - lower
            for i in range(count):
                row = encoder_column(kind, frame, i)
                if lower + 1 <= last_frame:
                    reading[row, encoder_column(kind, lower, i)] += gain * (1 - fraction)
                    reading[row, encoder_column(kind, lower + 1, i)] += gain * fraction
                else:
                    reading[row, encoder_column(kind, min(lower, last_frame), i)] += gain
    return reading


def apply_time_scaling(weights: Weights, context: TransferContext, frame_scale: float, velocity_scale: float) -> Weights:
    key = layer_key(ENCODER, 0, "weight")
    first = np.asarray(weights[key], np.float64)
    weights[key] = (first @ future_reading_matrix(frame_scale, velocity_scale)).astype(np.float32)
    return weights
