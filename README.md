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
