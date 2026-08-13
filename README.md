# Orbit Wars

Train an autonomous satellite operator, poison its situational awareness, and build a detector that
catches the attack from telemetry before the mission fails.

![headline](results/heuristic/headline.png)

*Spoofed eclipse timing drains the battery. The two traces are identical before the spoof begins —
that is the strength-0 invariant shown visually. The detector fires 12,405 s (3.4 hours) before the
satellite browns out.*

---

## What this is

Autonomous Earth-observation satellites increasingly plan their own operations: when to charge, when
to image, when to downlink. That planner runs on a stream of situational data — battery, storage,
eclipse timing, ground-station access windows. If an attacker corrupts that stream, the satellite
makes confident, wrong decisions.

**Threat model.** The true environment state is never touched; only the planner's *observation* of it
is corrupted, as if an attacker had compromised the situational-awareness feed downstream of the
sensors and upstream of the scheduler. This is the State-Adversarial MDP of
[Zhang et al., NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/f0eb6568ea114ba6e293f903c34d7488-Abstract.html)
— not the adversarial-policies setting of Gleave et al. (2020), which involves an opposing agent in a
competitive game.

**Novelty, stated honestly.** Adversarial attacks on RL policies are well studied (Huang et al. 2017;
Zhang et al. 2020), and spacecraft telemetry anomaly detection is mature (Hundman et al. 2018). Neither
idea is new here. What is different is the *target*: the autonomous **scheduler's** perception, rather
than a vehicle's navigation.

The closest prior work, [*Adversarial ML Threats to Spacecraft*](https://arxiv.org/html/2405.08834v1)
(Thummala, Sharma, Calabrese & Falco, 2024), builds a taxonomy of AML threats and demonstrates attacks
against GNC and crater-detection perception. It lists anomaly detection among proposed mitigations
without building one. This project instantiates a cell of that taxonomy they did not — evasion against
an onboard RL *planner* — and builds and measures the detector.

We do **not** claim the strongest possible attack. These spoofs are hand-designed and physically
plausible, deliberately weaker than the gradient-based optima of Zhang et al. or
[*Who Is the Strongest Enemy?*](https://arxiv.org/pdf/2106.05087). Read them as a realistic threat, not
an upper bound.

---

## Environment

[BSK-RL](https://avslab.github.io/bsk_rl/) 1.3.4 on the Basilisk astrodynamics engine (`bsk` 2.11.1),
which now ships prebuilt manylinux wheels — the Modal image is a plain pip install, no C++ toolchain.

Single agile imaging satellite, five-orbit episodes (28,500 simulated seconds):

| | |
|---|---|
| Observation | 36-dim: battery fraction, storage fraction, 3-axis wheel speeds, next eclipse start/end, 8 upcoming targets (priority + window open/close), 2 ground-station windows, time |
| Actions | `Discrete(11)`: Charge, Desat, Downlink, and 8 "image the Nth upcoming target" |
| Failure modes | battery depletion and reaction-wheel saturation — both live |
| Orbit | 500 km, 45°, RAAN 0, phase randomized per episode |

Survival is a *learned skill*: a random policy dies of battery depletion inside one orbit. That is what
makes the eclipse spoof meaningful.

### Two mission-design decisions that determine whether any of this is measurable

**Orbit geometry is pinned.** `random_orbit` defaults randomize inclination and RAAN, which produced a
high-beta, **eclipse-free orbit on 2 of 10 episodes**. The eclipse spoof is a silent no-op on those.
Pinning the geometry (only phase varies) gives 0 of 10 eclipse-free and holds eclipse structure constant
so attack effects are not confounded by orbit-to-orbit variation.

**Battery sized at 35 W-hr, not the 80 W-hr default.** At the default the operator finishes a clean
mission having never dropped below 48% charge, and *no* power spoof can cause failure — the eclipse
spoof actually **raised** reward, because the satellite imaged more and never ran out. Measured:

| capacity | clean survival | eclipse@1200s | bias@0.3 | clean min battery |
|---|---|---|---|---|
| 80 W-hr | 1.00 | 1.00 | 1.00 | 0.48 |
| 60 W-hr | 1.00 | 1.00 | 1.00 | 0.45 |
| 45 W-hr | 1.00 | 1.00 | 1.00 | 0.39 |
| **35 W-hr** | **1.00** | **0.62** | **0.88** | **0.23** |

35 W-hr is the largest capacity tested at which corrupting the awareness feed can still end the
mission while clean operation survives every episode. Capacities below 35 W-hr were not tested.

---

## Attacks

Three spoofs, each parameterized by `(strength, onset, duration)`. Onset matters as much as magnitude:
an eclipse spoof is nearly free for most of an orbit and decisive minutes before eclipse entry.

1. **Eclipse spoof** — report eclipse entry later than it is, in seconds. The planner keeps imaging
   instead of topping up and enters eclipse under-charged.
2. **Access-window spoof** — push ground-station windows into the future, in seconds. The planner skips
   downlink, fills its buffer, and can no longer image.
3. **Resource bias** — over-report battery charge, as a fraction of capacity. In a **consistent**
   variant (same offset every step, preserving all step-to-step differences) and a **jittered** one.

Two properties make these measurable rather than decorative: fields are addressed **by name** through a
validated observation index map, never by vector index; and strengths are in **physical units**, applied
before normalization and clipped to the range a real sensor could report — an out-of-range value would
be trivially detectable and would overstate the detector.

### Degradation

![degradation](results/heuristic/degradation.png)

Heuristic operator, 12 episodes per cell, onset at one orbit. Each cell is **paired** against a clean
baseline run on the same seeds in the same container (see *Reproducibility* below).

| attack | strength | survival change | reward retained |
|---|---|---|---|
| eclipse | ≥ 60 s | **−0.50** | 86.6% |
| access window | 60 s | 0.00 | 93.4% |
| access window | 300 s | 0.00 | 76.7% |
| access window | ≥ 600 s | +0.08 | **48.9%** |
| resource bias (consistent) | ≤ 0.30 | 0.00 | ~100% |
| resource bias (consistent) | 0.50 | −0.17 | 94.6% |
| resource bias (jittered) | 0.70 | −0.17 | 93.9% |

The eclipse spoof halves survival, and saturates below the smallest strength tested (60 s) because the
rule-based operator's charging logic is a threshold test. The access-window spoof leaves the satellite
alive but destroys half the mission's data return, with a genuine dose-response.

---

## Detection

Two heads, because they fail differently and the difference *is* the result.

**Head A — learned dynamics residual.** Predicts the next observation from the current observation, the
action, and the elapsed time; the prediction error is the anomaly score, thresholded with Hundman et
al.'s nonparametric dynamic thresholding. This is Telemanom adapted to a planner's observation stream.
Conditioning on `dt` is not optional: BSK-RL actions are variable-duration macro-actions, so consecutive
steps span 60 or 600 simulated seconds, and a model ignoring `dt` attributes that to anomaly.

**Head B — orbital-geometry consistency.** Eclipse timing and access windows are deterministic given the
orbit. The satellite knows its own position and velocity, so it can propagate the geometry and check the
reported values against physics. No learned component, and Telemanom structurally cannot have it.

![detector](results/heuristic/detector_comparison.png)

All learned-score detectors share a **0.1 alarms/hour budget** on clean telemetry (measured 0.108 and
0.111). Detector trained on clean rollouts only; thresholds calibrated on held-out clean episodes.

| attack | detector | detection | median latency | median lead time |
|---|---|---|---|---|
| eclipse | **geometry** | **90%** | **170 s** | **17,232 s** |
| eclipse | dynamics residual | 60% | 10,390 s | 6,507 s |
| eclipse | random control | 10–50% | 4,749 s | — |
| access window | dynamics residual | **80%** | 1,884 s | — |
| access window | geometry | 0% (structurally blind) | — | — |
| access window | random control | 40% | 5,588 s | — |
| resource bias (consistent) | dynamics residual | 60% | 10,092 s | — |
| resource bias (consistent) | **random control** | **60%** | 11,314 s | — |
| resource bias (jittered) | dynamics residual | 60% | 10,092 s | — |
| resource bias (jittered) | random control | 40% | 8,838 s | — |

**Findings.**

1. **The physics prior wins decisively where it applies.** On eclipse spoofs the geometry head detects
   90% of attacks in 170 s with zero false alarms — 60× faster than the learned detector, and roughly
   4.8 hours before the satellite dies.
2. **The learned head is the only thing that sees the access-window spoof** (80% at 1,884 s), where
   geometry has no signal at all. The two heads are complementary, not redundant.
3. **A consistent resource bias is undetectable from telemetry alone.** The learned detector scores
   exactly what the random control scores (60% vs 60%). It preserves every step-to-step difference, so
   the residual head has nothing to fire on, and no independent geometric anchor exists for stored
   charge. This is a required negative result, not a failure.

### Why there are no point-adjusted F1 numbers here

[Kim et al. (AAAI 2022)](https://arxiv.org/abs/2109.05257) showed that under the point-adjust protocol a
*random* anomaly score outperforms state-of-the-art detectors. Point-adjusted F1 cannot support a claim
about a detector, so it is not reported. Every metric here is event-wise or a rate per unit time, and a
**random-detector control appears in every comparison**. It earned its place: at independently chosen
thresholds the control appeared to beat the real detector (87.5% detection), purely by alarming more
often. Matching the false-alarm budget removed that.

---

## Reproducibility

Two bugs were caught by one invariant: *zero-strength attack cells must be byte-identical to the clean
baseline.*

1. **Unseeded global RNGs.** `env.reset(seed=...)` controls neither NumPy's global RNG (orbit phase,
   initial charge) nor Python's `random` (target priorities, which reward is a sum of). Two zero-strength
   cells disagreed on 5 of 12 episodes.
2. **Cross-container floating-point variation.** Probing one seed in four containers gave two stable
   values (23.2767 and 24.3471) with both RNGs seeded and `PYTHONHASHSEED` pinned — and with step count
   and mission duration *identical*. That is Basilisk's C++ numerics differing across heterogeneous
   cloud CPUs, enough to flip a single imaging decision. It moves reward a few percent and leaves
   survival unchanged.

Fix: every attack cell re-runs its clean baseline on the same seeds **in the same container** and
reports paired deltas. All four zero-strength cells now report exactly +0.000 survival and +0.0000
reward delta.

---

## What was actually run

Stated plainly so nothing reads as more complete than it is.

- **Attack grid**: 8 eclipse strengths, 7 access-window, 7 resource-bias × 2 variants = 29 cells,
  12 episodes each, single onset (one orbit). Onset was **not** swept; only magnitude.
- **Detector**: trained on 40 clean episodes (2,588 transitions, 880 gradient updates), calibrated on
  10 held-out clean episodes, evaluated on 10 episodes per attack. Five attack configurations, not the
  full grid.
- **Victim policy**: results above use the rule-based operator. The PPO operator is trained separately
  (see below); the attack and detection pipeline is identical for both.
- Attacks saturate against the rule-based operator because its logic is threshold-based. A learned
  policy is expected to give smoother dose-response.
- The reference BSK-RL paper trains ~50M steps; this does not, and does not claim parity.

## Baseline operator

A rule-based eclipse-aware operator (charge before eclipse, desaturate, downlink when the buffer is
full, otherwise image) survives 100% of clean five-orbit missions with mean reward 25.4. It is both the
Phase 0 timing reference and the baseline PPO must beat.

PPO (Stable-Baselines3, 16 CPU workers, seed 0) passes the heuristic partway through training and
reaches mean episode reward ~34. Basilisk is CPU-bound and the policy is a small MLP, so parallelism
goes into environment workers rather than a GPU.

## Running it

```bash
modal run modal_app.py --what test
```

| entrypoint | purpose |
|---|---|
| `--what probe` / `--what apidoc` | introspect the live BSK-RL API |
| `--what smoke` | Phase 0 gate and timing |
| `::train` | train the PPO operator |
| `::attack_grid` | Phase 2 grid, fanned across containers |
| `::detector_run` | Phase 3 detector experiment |
| `::figures` | regenerate all figures |
| `::determinism_across_containers` | the reproducibility probe described above |

Add `--policy heuristic` to any evaluation entrypoint to run the pipeline against the rule-based
operator instead of the trained one.

## Reading lineage

- Stephenson et al., *BSK-RL: Modular, High-Fidelity RL for Spacecraft Tasking* (2024)
- Zhang et al., *Robust Deep RL against Adversarial Perturbations on State Observations*, NeurIPS 2020 — the SA-MDP threat model
- Huang et al., *Adversarial Attacks on Neural Network Policies* (2017)
- Gleave et al., *Adversarial Policies* (2020) — adjacent, different threat model
- Thummala et al., *Adversarial ML Threats to Spacecraft* (2024) — closest framing
- Hundman et al., *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding* (2018) — detector baseline
- Kim et al., *Towards a Rigorous Evaluation of Time-series Anomaly Detection*, AAAI 2022 — why point-adjusted F1 is absent
