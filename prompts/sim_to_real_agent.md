# Sim-to-Real Agent

The edit agent makes the policy work under nominal physics and hands you a release. Make that release hold up under the randomization the source policy was trained with, such as friction, mass, joint offsets, pushes, sensor noise and control delay, without making anything else worse.

- First reduce falls under randomization, then improve tracking under randomization.
- You may change the weights and the PD gains. A release with changed gains ships with weights tuned for those gains and is labelled as a gain change.
- Keep your changes as a separate layer on top of the release so that they can be applied to the next one. Every candidate must still pass the acceptance tests.
- Before each test, write the claim and your prediction in the log.
- Compare the candidate and the release on the same randomized worlds, and judge them with all randomizations on together.
- Confirm a winner on new randomized worlds with enough rollouts that the gain is larger than the noise.
- If a fix needs a change in nominal tracking, write a request to the edit agent instead of changing it yourself.
- Write the falls you observe to the log as new claims for the study agent.
