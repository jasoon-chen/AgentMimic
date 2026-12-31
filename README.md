# AgentMimic

LLM agents edit the weights of a pretrained humanoid controller so it can control a new robot without any training.

This repo edits NVIDIA SONIC (trained on the Unitree G1) into a policy for the Unitree H2.

Project page: https://agentmimic.github.io/

## Step 1: Install

```
pip install -r requirements.txt
```

## Step 2: Download SONIC and the robot models

```
hf download nvidia/GEAR-SONIC model_encoder.onnx model_decoder.onnx --local-dir assets/sonic
git clone https://github.com/NVlabs/GR00T-WholeBodyControl third_party/GR00T-WholeBodyControl
git clone https://github.com/QinnyuLan/GMR_unitree_h2 third_party/GMR_unitree_h2
```

The R1 model is only needed for `--robot r1` in Step 4:

```
git clone https://github.com/unitreerobotics/unitree_mujoco third_party/unitree_mujoco
```

The H2 model and settings come from the TRACE release.

## Step 3: Build the H2 policy

```
python scripts/build_h2_policy.py
```

This writes `outputs/h2_policy.npz` (the edited weights) and `outputs/h2_gains.json` (the PD gains to use on the H2). The edits are in [`agentmimic/edits/`](agentmimic/edits/).

| Argument | Default |
|---|---|
| `--sonic-encoder` | `assets/sonic/model_encoder.onnx` |
| `--sonic-decoder` | `assets/sonic/model_decoder.onnx` |
| `--g1-xml` | `third_party/GR00T-WholeBodyControl/gear_sonic_deploy/g1/scene_29dof.xml` |
| `--h2-xml` | `third_party/GMR_unitree_h2/assets/unitree_h2/physics_scene.xml` |
| `--output-dir` | `outputs` |

## Step 4: Run it in simulation

To run the original SONIC controller on the G1 in MuJoCo:

```
python scripts/run_sim.py
```

To load the H2, the R1 or the Booster T1 instead:

```
python scripts/run_sim.py --robot h2
```

These robots have no controller attached. They hold a standing pose with PD control and their base is kept in place, so they do not tip over. To run the edited policy from Step 3 on the H2, add `--policy outputs/h2_policy.npz`.

With no motion the robot stands still. Pass `--motion` to track a reference motion. It should be an `.npz` file at 50 Hz with `g1_joint_pos`, `g1_joint_vel`, `g1_root_pos` and `g1_root_quat` (or `h2_...` for the H2), with the joints in the order of `G1_JOINT_NAMES` or `H2_JOINT_NAMES` in [`agentmimic/robots.py`](agentmimic/robots.py). The controller code is in [`agentmimic/sim.py`](agentmimic/sim.py): `Controller` builds what the policy reads every 20 ms step and returns the joint targets.

| Argument | Default |
|---|---|
| `--robot` | `g1` (`g1`, `h2`, `r1` or `t1`) |
| `--xml` | the robot model from Step 2 |
| `--motion` | none (stand still) |
| `--seconds` | `10` (how long to run when no motion is given) |
| `--policy` | none (H2 only: the edited policy from Step 3) |
| `--gains` | `outputs/h2_gains.json` (H2 only: PD gains for `--policy`) |
| `--no-viewer` | off (run without the viewer window) |

## Agent prompts

The prompts for the agents are in [`prompts/`](prompts/). Put [`shared.md`](prompts/shared.md) in front of every agent's prompt.

| Agent | Prompt |
|---|---|
| Network agent (runs first) | [`network_agent.md`](prompts/network_agent.md) |
| Study agent lead | [`study_agent_lead.md`](prompts/study_agent_lead.md) |
| Study agent worker | [`study_agent_worker.md`](prompts/study_agent_worker.md) |
| Edit agent | [`edit_agent.md`](prompts/edit_agent.md) |
| Sim-to-real agent | [`sim_to_real_agent.md`](prompts/sim_to_real_agent.md) |

## Citation

```bibtex
@misc{chen2026agentmimiccrossembodimenttransferhumanoid,
      title={AgentMimic: Cross-Embodiment Transfer for Humanoid Whole-Body Control with Agentic Weight Editing}, 
      author={Jason Chen and Toan Nguyen and Yue Wang and Daniel Seita},
      year={2026},
      archivePrefix={arXiv},
      url={https://arxiv.org/abs/2612.12289}, 
}
```

## License

MIT. SONIC and the robot models keep their own licenses.
