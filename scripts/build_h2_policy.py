from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentmimic.assets import add_asset_arguments, asset_paths, compiled_robots
from agentmimic.edits.context import TransferContext
from agentmimic.edits.h2_release import build_h2_policy
from agentmimic.gains import save_gains
from agentmimic.sonic import load_sonic_weights, save_weights, weights_digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply the AgentMimic edits to the original SONIC weights for the Unitree H2.")
    add_asset_arguments(parser)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    paths = asset_paths(args)
    g1, g1_compiled, h2, h2_compiled = compiled_robots(paths)
    context = TransferContext(g1, h2, g1_compiled, h2_compiled, load_sonic_weights(paths.sonic_encoder, paths.sonic_decoder))
    weights, robot = build_h2_policy(context)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_weights(weights, args.output_dir / "h2_policy.npz")
    save_gains(robot, context.gain_scales, args.output_dir / "h2_gains.json")
    num_parameters = sum(v.size for v in weights.values())
    print(f"wrote {args.output_dir / 'h2_policy.npz'} ({num_parameters / 1e6:.1f} M parameters) and {args.output_dir / 'h2_gains.json'}")
    print(f"weights sha256 {weights_digest(weights)}")


if __name__ == "__main__":
    main()
