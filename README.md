# Orbit Wars

Train an autonomous satellite operator with reinforcement learning, poison its situational
awareness, and build a detector that catches the attack from telemetry before the mission fails.

**Status: Phase 0 complete (install gate green).** Phases 1–5 in progress.

## What this is

Autonomous Earth-observation satellites increasingly plan their own operations: when to charge,
when to image, when to downlink. That planner runs on a stream of situational data (battery,
storage, eclipse timing, ground-station access windows). If an attacker corrupts that stream, the
satellite makes confident, wrong decisions.

Adversarial attacks on RL policies are well studied, and GNSS spoofing detection is a mature field.
This project does not claim either idea is new. What it targets is different: the autonomous
**scheduler's** perception, rather than a vehicle's navigation.

### Threat model

The true environment state is untouched; only the agent's *observation* of it is corrupted. That is
the State-Adversarial MDP formulation of Zhang et al. (NeurIPS 2020), not the adversarial-policies
setting of Gleave et al. (2020), which involves an opposing agent in a competitive game.

The closest prior work is *Adversarial Machine Learning Threats to Spacecraft* (Thummala, Sharma,
Calabrese & Falco, 2024), which builds a taxonomy of AML threats and demonstrates attacks against
GNC and crater-detection perception. It lists anomaly detection among proposed mitigations without
building one. This project instantiates a cell of that taxonomy they did not — evasion against an
onboard RL *planner* — and builds and measures the detector.

## Environment

Built on [BSK-RL](https://avslab.github.io/bsk_rl/) 1.3.4 over the Basilisk astrodynamics engine
(`bsk` 2.11.1). Basilisk ships prebuilt manylinux wheels, so the Modal image is a plain pip install
with no C++ toolchain.

Single agile imaging satellite, five-orbit episodes (28,500 simulated seconds):

- **Observation** (36-dim): battery charge fraction, data storage fraction, 3-axis reaction wheel
  speed fractions, next eclipse start/end, 8 upcoming imaging targets (priority, window open/close),
  2 upcoming ground-station windows, simulation time.
- **Actions** (`Discrete(11)`): Charge, Desat, Downlink, and 8 "image the Nth upcoming target".
- **Failure modes**: battery depletion (`battery_valid`) and reaction-wheel saturation
  (`rw_speeds_valid`). Both are live — a random policy dies of battery depletion inside one orbit.

Survival is a learned skill here, which is what makes the eclipse spoof meaningful.

## Phase 0 results (measured, not estimated)

| Measurement | Value |
|---|---|
| Observation shape | 36 |
| Action space | `Discrete(11)` |
| Episode length | 28,500 s (5 orbits) |
| Heuristic-operator episode | 229 steps, 3.87 s wall-clock |
| Per-step cost | ~17 ms |
| Random policy | dies at ~5,150 s (battery depletion) |

At ~17 ms/step, 1M PPO steps is roughly 4.7 core-hours — about 20 minutes on a 16-core container.
Basilisk is CPU-bound and the policy is a small MLP, so parallelism goes into CPU fan-out rather
than a GPU.

## Reproducing

```bash
modal run modal_app.py --what test
```

Other entrypoints: `--what probe` (introspect the live BSK-RL API), `--what apidoc` (constructor
signatures), `--what smoke` (timing report), `--what diagnose` (step-by-step failure trace).

## Design notes

**Attacks are addressed by name, never by vector index.** `observation_index_map()` builds the
environment twice under one seed — once with dict observations, once with the flat ndarray used for
training — and asserts the two agree elementwise. If the traversal order ever stops matching the
flat layout, the map raises instead of silently pointing attacks at the wrong field.

**Timing is in simulated seconds, not steps.** BSK-RL actions are variable-duration macro-actions,
so a step is not a fixed slice of time. Detection latency measured in steps would be meaningless.

## Reading lineage

- Stephenson et al., *BSK-RL: Modular, High-Fidelity RL for Spacecraft Tasking* (2024)
- Zhang et al., *Robust Deep RL against Adversarial Perturbations on State Observations*, NeurIPS 2020 — the SA-MDP threat model
- Huang et al., *Adversarial Attacks on Neural Network Policies* (2017)
- Gleave et al., *Adversarial Policies* (2020) — adjacent, different threat model
- Thummala et al., *Adversarial ML Threats to Spacecraft* (2024) — closest framing
- Hundman et al., *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding* (2018) — detector baseline
- Kim et al., *Towards a Rigorous Evaluation of Time-series Anomaly Detection*, AAAI 2022 — why point-adjusted F1 is not reported here
