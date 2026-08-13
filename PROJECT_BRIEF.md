# Orbit Wars — Project Brief

*Original brief by Mohamed Atoui. Drafted under the working title "Blindsight"; the project takes its
name from the repository. Kept as written, as the statement of intent the build was measured against —
see [PROJECT_PLAN.md](PROJECT_PLAN.md) for the executed plan and where reality diverged from the
assumptions below.*

**One line:** Train an autonomous satellite operator with reinforcement learning, then poison its
situational awareness and build a detector that catches the attack from telemetry before the mission
fails.

**Runtime:** Modal (cloud Linux container). Targeting a 3–4 day build.

## 1. What this is and why it is worth building

Autonomous Earth-observation satellites increasingly plan their own operations: when to charge, when to
image, when to downlink. That planner runs on a stream of situational data (battery, storage, eclipse
timing, ground-station access windows). If an attacker corrupts that stream, the satellite makes
confident, wrong decisions.

The gap: adversarial attacks on RL policies are well studied (Huang et al. 2017, Gleave et al. 2020),
and GNSS spoofing detection is a mature field, but the two have not been combined on a spacecraft
planner. Existing spoofing work targets a vehicle's navigation. This project targets the autonomous
scheduler's perception instead. That is the novelty. Do not claim the attack-on-policy idea is new;
claim the target is.

## 2. Technical facts to build against

- **Simulator:** `bsk-rl` (PyPI), built on the Basilisk astrodynamics engine, AVS Lab.
  Gymnasium-compatible.
- The agent is a **planner, not a low-level controller**. Observations are high-level state, not raw
  IMU or GPS.
- Observation is modular: `SatProperties` (battery, storage), `OpportunityProperties` (ground-access
  windows), `Eclipse`, `Time`.
- Actions are discrete flight modes: Charge, Desat, Downlink, Scan, Image.
- Reference result: the BSK-RL paper trains a demo env with RLlib PPO over ~50M steps and reaches
  ~94.5% survival over five-orbit episodes. We do not need to match this.
- Basilisk is CPU. The GPU only accelerates the policy network. The attack/detector grid is
  embarrassingly parallel.

Docs: https://avslab.github.io/bsk_rl/

## 3. Tech stack

- Env: `bsk-rl` on Basilisk
- Trainer: Stable-Baselines3 PPO (their examples use RLlib; SB3 is lighter for a solo build)
- Attack + detector: plain PyTorch and NumPy
- Orchestration: Modal — train once, fan out evaluation rollouts with `.map()`, results to a Volume
- Plotting: matplotlib

## 4. Phase 0 — install gate (do this first)

Basilisk has historically needed a compiled build (cmake, swig, conda) even though `bsk-rl` is on PyPI.
Before writing any project code, prove the install works: `import bsk_rl`, construct one environment,
run 100 random steps, and time one episode.

**Hard rule:** if the Basilisk build is not working within ~60–90 minutes, STOP and switch to a lighter
pure-Python orbital Gymnasium env. Flag the switch clearly in the README and keep the same
attack/detector design.

## 5. Phases

- **Phase 1 — Baseline operator.** Train a single-satellite tasking agent (power + data + imaging) with
  SB3 PPO. Acceptance: survives a clear majority of multi-orbit episodes, learning curve saved, fixed
  seed, logged config.
- **Phase 2 — The attack.** Wrap the env with an adversary that perturbs the observation vector at
  inference time. At least three spoof types: eclipse spoof, access-window spoof, resource-bias spoof.
  Each takes a strength parameter. Sweep it. Acceptance: degradation vs attack strength, per attack
  type, fanned out on Modal.
- **Phase 3 — The detector.** Train an anomaly detector on clean-agent telemetry. Acceptance: detection
  latency vs strength, false-positive rate on clean rollouts, and an explicit list of which spoofs are
  undetectable from telemetry alone. **The "undetectable" finding is a required output, not a failure.**
- **Phase 4 — The headline visual.** One animation: the attacked window flagged, the battery curve
  diving under the eclipse spoof, the detector firing before the brownout.
- **Phase 5 — Writeup.** README stating threat model, method, results, the honest novelty line, and the
  reading lineage.

## 6. Reading list

**Framework:** BSK-RL: Modular, High-Fidelity RL for Spacecraft Tasking (Stephenson et al., 2024).

**Security half (position against these):** Detection of GPS Spoofing in UAVs Based on Adversarial ML
(Sensors 2024); GNSS/GPS Spoofing and Jamming Identification Using ML and DL (2025).

**RL robustness lineage (cite honestly):** Huang et al. 2017, adversarial attacks on neural network
policies; Gleave et al. 2020, adversarial policies.

## 7. Guardrails for the coding agent

- **Verify the bsk-rl API against the live docs before writing env code. Do not invent class names or
  kwargs**; if unsure, construct the object and inspect it.
- Keep every experiment seeded and every config logged. This project's whole point is credible
  measurement, so a result that cannot be reproduced is worthless here.
- **Log any silent caps or sampling** (e.g. "only swept 5 attack strengths") in the README. Do not
  present a partial sweep as complete.
- Commit the Phase 0 smoke test before anything else, and keep it green.
- Do not overstate novelty in code comments or the README.

## 8. Stretch goals (only after Phases 1–4)

- Adversarial training: retrain the operator with spoofed observations mixed in; measure robustness gain
  and the cost to clean-mission performance.
- Multi-satellite constellation attack: does a spoof on one satellite cascade through a cooperative
  constellation.
- Gradient-based attack on the exported policy, compared against the hand-designed spoofs.
