from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentmimic.assets import DEFAULT_G1_XML, DEFAULT_H2_XML, DEFAULT_R1_XML, DEFAULT_SONIC_DIR, DEFAULT_T1_XML
from agentmimic.robots import unitree_g1
from agentmimic.sim import CONTROL_RATE, load_motion, load_robot, run, stand, standing_motion
from agentmimic.sonic import SonicPolicy, load_sonic_weights, load_weights

MODELS = {"g1": DEFAULT_G1_XML, "h2": DEFAULT_H2_XML, "r1": DEFAULT_R1_XML, "t1": DEFAULT_T1_XML}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SONIC on the G1 in MuJoCo, or load the H2, R1 or T1 standing.")
    parser.add_argument("--robot", choices=list(MODELS), default="g1")
    parser.add_argument("--xml", type=Path, help="robot model, defaults to the one from Step 2")
    parser.add_argument("--motion", type=Path, help="reference motion (.npz). Stands still if not given.")
    parser.add_argument("--seconds", type=float, default=10.0, help="how long to run when no motion is given")
    parser.add_argument("--policy", type=Path, help="H2 only: run the edited policy from Step 3 (outputs/h2_policy.npz)")
    parser.add_argument("--gains", type=Path, default=Path("outputs/h2_gains.json"), help="H2 only: PD gains for --policy")
    parser.add_argument("--no-viewer", action="store_true")
    args = parser.parse_args()
    xml = args.xml or MODELS[args.robot]

    if args.robot == "g1":
        # the original SONIC release
        robot = unitree_g1()
        policy = SonicPolicy(load_sonic_weights(DEFAULT_SONIC_DIR / "model_encoder.onnx", DEFAULT_SONIC_DIR / "model_decoder.onnx"))
    elif args.robot == "h2" and args.policy:
        robot = load_robot(args.gains)
        policy = SonicPolicy(load_weights(args.policy))
    else:
        error = stand(args.robot, xml, args.seconds, viewer=not args.no_viewer)
        print(f"held the standing pose for {args.seconds:.1f} s (largest joint error {error:.3f} rad)")
        return

    motion = load_motion(args.motion, args.robot) if args.motion else standing_motion(robot, args.seconds)
    fell_at = run(policy, robot, xml, motion, viewer=not args.no_viewer)
    seconds = (len(motion["joint_pos"]) - 1) / CONTROL_RATE
    print(f"fell after {fell_at / CONTROL_RATE:.1f} s" if fell_at is not None else f"no fall in {seconds:.1f} s")


if __name__ == "__main__":
    main()
