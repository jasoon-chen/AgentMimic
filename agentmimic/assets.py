from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from agentmimic.robots import CompiledRobot, Robot, compile_robot, unitree_g1, unitree_h2

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SONIC_DIR = REPO_ROOT / "assets" / "sonic"
DEFAULT_G1_XML = REPO_ROOT / "third_party" / "GR00T-WholeBodyControl" / "gear_sonic_deploy" / "g1" / "scene_29dof.xml"
DEFAULT_H2_XML = REPO_ROOT / "third_party" / "GMR_unitree_h2" / "assets" / "unitree_h2" / "physics_scene.xml"
DEFAULT_R1_XML = REPO_ROOT / "third_party" / "unitree_mujoco" / "unitree_robots" / "r1" / "scene.xml"
DEFAULT_T1_XML = REPO_ROOT / "third_party" / "GMR_unitree_h2" / "assets" / "booster_t1" / "T1_serial.xml"


@dataclass
class AssetPaths:
    sonic_encoder: Path
    sonic_decoder: Path
    g1_xml: Path
    h2_xml: Path


def add_asset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sonic-encoder", type=Path, default=DEFAULT_SONIC_DIR / "model_encoder.onnx")
    parser.add_argument("--sonic-decoder", type=Path, default=DEFAULT_SONIC_DIR / "model_decoder.onnx")
    parser.add_argument("--g1-xml", type=Path, default=DEFAULT_G1_XML)
    parser.add_argument("--h2-xml", type=Path, default=DEFAULT_H2_XML)


def asset_paths(args: argparse.Namespace) -> AssetPaths:
    paths = AssetPaths(args.sonic_encoder, args.sonic_decoder, args.g1_xml, args.h2_xml)
    missing = [str(p) for p in (paths.sonic_encoder, paths.sonic_decoder, paths.g1_xml, paths.h2_xml) if not p.exists()]
    if missing:
        raise FileNotFoundError("missing assets (see README, Setup): " + ", ".join(missing))
    return paths


def compiled_robots(paths: AssetPaths) -> tuple[Robot, CompiledRobot, Robot, CompiledRobot]:
    g1, h2 = unitree_g1(), unitree_h2()
    return g1, compile_robot(g1, paths.g1_xml), h2, compile_robot(h2, paths.h2_xml)
