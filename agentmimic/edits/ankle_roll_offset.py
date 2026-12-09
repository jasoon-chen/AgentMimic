from __future__ import annotations

import numpy as np

from agentmimic.edits.context import TransferContext
from agentmimic.edits.network import last_layer_index
from agentmimic.sonic import DECODER, Weights, layer_key

ANKLE_ROLL_SIGNS = (("left_ankle_roll_joint", -1.0), ("right_ankle_roll_joint", 1.0))


def apply_ankle_roll_offset(weights: Weights, context: TransferContext, offset: float) -> Weights:
    bias_key = layer_key(DECODER, last_layer_index(weights, DECODER), "bias")
    bias = np.asarray(weights[bias_key], np.float64).copy()
    for name, sign in ANKLE_ROLL_SIGNS:
        joint = context.target.joint_index(name)
        bias[context.target.policy_order.index(joint)] += sign * offset / context.target.action_scale[joint]
    weights[bias_key] = bias.astype(np.float32)
    return weights
