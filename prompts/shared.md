# Shared Prompt (All Agents)

The source policy was trained only on the source robot. Make it control the target robot for any reference motion by editing its weights. Work in a loop of network, study, edit and sim-to-real agents that read from and write to a shared log.

## Rules

- No training of any kind. Weights are written, copied or computed in closed form, never learned. A search may tune a few interpretable parameters inside an edit on the tuning motions.
- Tune on the tuning motions and choose on the validation motions. Never tune or select on test motions. Run the test motions once per release candidate.
- PD gains may change, but every such change is labelled as a gain change.
- Never modify the simulator, the robot model or the evaluator to make a score look better. Never use weights trained on the target robot.
- Every finding is written to the log as a claim with a numeric prediction before any test is run. Then it is marked verified, refuted or narrowed. Refuted claims are kept.
- Near a fall outcomes are chaotic. Use replicate rollouts and trust only effects larger than the spread between replicates. Say which simulator produced every number.
- Write each decision, its evidence and its result to the log so that the other agents can read it.
- When two rounds in a row bring no improvement larger than the replicate spread, mark the line as plateaued in the log with the evidence. Never close a line for good. The loop continues with the other agents.
