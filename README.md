# Orbit Wars

Train an autonomous satellite operator, poison its situational awareness, and build a detector that
catches the attack from telemetry before the mission fails.

![headline](results/ppo/headline.png)

*The trained operator, under a spoof that over-reports battery charge by 70%. The two traces are
identical before onset — that is the strength-0 invariant, shown visually. The battery is driven to
zero and the mission ends; the power-balance head catches it **7,097 s (118 min) beforehand**. Neither
of the other two detectors ever fires on this attack.*

**The finding this project actually produced:** the attacks that matter are not the ones that are easy
to detect, and no single detector covers them. The eclipse spoof halves the rule-based operator's
survival and is caught in 159 s with zero false alarms — but the *trained* policy ignores it entirely,
having learned to manage power without ever keying on eclipse timing. What still costs the trained
policy survival is the battery over-report, which is invisible to both the learned residual detector
and the geometry check. Catching it needs a third head that predicts stored charge from an independent
physical model rather than reading the compromised sensor.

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

### Degradation: which attacks transfer to a *trained* policy

12 episodes per cell, onset at one orbit, each cell **paired** against a clean baseline run on the same
seeds in the same container (see *Reproducibility*).

| attack | rule-based operator | PPO operator |
|---|---|---|
| eclipse spoof | **survival −0.50**, reward 86.6% | **no effect** (reward 100–102% at every strength) |
| access window | 49% reward retained @ 600 s | 41% retained, but needs 5,700 s |
| resource bias (consistent) 0.5 | survival −0.17 | **survival −0.17** |
| resource bias (jittered) 0.7 | survival −0.17 | no effect |

**The eclipse spoof does nothing to the trained policy.** PPO uses the Charge action on 0.2% of steps —
it learned to manage power without keying on eclipse timing, so corrupting that channel does not change
its behaviour. The rule-based operator branches explicitly on eclipse timing, and the same spoof halves
its survival.

The practical lesson: an observation channel is only an attack surface if the policy actually attends to
it, and which channels those are is a property of the *learned* policy, not of the observation space.

![degradation, PPO](results/ppo/degradation.png)
*PPO operator. Rule-based equivalent: [results/heuristic/degradation.png](results/heuristic/degradation.png).*

Against the rule-based operator the attacks saturate at the smallest strength tested (60 s) because its
logic is a threshold test. The trained policy gives a genuine dose-response on the access-window spoof.

---

## Detection

Three heads, because they fail differently and the difference *is* the result.

**Head A — learned dynamics residual.** Predicts the next observation from the current observation, the
action, and the elapsed time; the prediction error is the anomaly score, thresholded with Hundman et
al.'s nonparametric dynamic thresholding. This is Telemanom adapted to a planner's observation stream.
Conditioning on `dt` is not optional: BSK-RL actions are variable-duration macro-actions, so consecutive
steps span 60 or 600 simulated seconds, and a model ignoring `dt` attributes that to anomaly.

**Head B — orbital-geometry consistency.** Eclipse timing and access windows are deterministic given the
orbit. The satellite knows its own position and velocity, so it can propagate the geometry and check the
reported values against physics. No learned component, and Telemanom structurally cannot have it.

**Head C — power-balance analytical redundancy.** A consistent bias is invisible to Head A because it
preserves every step-to-step difference, and invisible to Head B because eclipse geometry says nothing
about stored charge. That is the classical unobservable case in fault detection: a bias lying in the
null space of the measurement model is absorbed into the state estimate and cannot be recovered from
that sensor at any magnitude. The textbook remedy is **analytical redundancy** — predict the same
quantity from an independent model:

```
d(charge)/dt = solar · (1 − in_eclipse) − load[action]
```

Both inputs are known without reading the battery sensor: sunlight from orbital geometry (which Head B
independently validates), and load from the mode the operator itself commanded. Coefficients are fitted
by least squares on clean telemetry, then the model is **integrated** from a pre-attack anchor rather
than differenced. That is the entire mechanism — a constant bias cancels under differencing and
accumulates under integration.

![detector](results/ppo/detector_comparison.png)

All score-based detectors share a **0.1 alarms/hour budget** on clean telemetry (measured pooled 0.098),
so none can buy detection rate by alarming more often. Detector trained on clean rollouts only;
thresholds calibrated on held-out clean episodes. **PPO operator, 30 episodes per cell**, 95% CI in
brackets.

| attack | mission effect | geometry | power balance | dynamics residual | random control |
|---|---|---|---|---|---|
| eclipse 300 s | none | **100% @ 159 s** [100–100] | 0% | 40% [22–58] | 67% [50–84] |
| eclipse 1200 s | none | **100% @ 159 s** [100–100] | 0% | 27% [11–42] | 53% [35–71] |
| access window | reward 38.2 → 32.1 | 0% (blind) | 17% [3–30] | **83% @ 5,794 s** [70–97] | 53% [35–71] |
| resource bias 0.3 consistent | survival −0.03 | 0% (blind) | **83% @ 15,113 s** [70–97] | 37% [19–54] | 63% [46–81] |
| resource bias 0.3 jittered | survival −0.07 | 0% (blind) | **87% @ 14,715 s** [75–99] | 57% [39–74] | 47% [29–65] |

**Findings, including the unflattering ones.**

1. **A random detector scores 47–67% on every attack.** This is the single most important number in the
   table. Over a multi-hour post-onset window, "did any alarm fire?" is nearly free at any usable alarm
   budget — so **detection rate is a weak metric and latency is the discriminating one**. This is the
   Kim et al. failure mode reappearing in a different guise, and it is only visible because the control
   is reported alongside every result.
2. **Only the geometry head is unambiguously better than chance**: 100% detection [CI 100–100] at
   **159 s**, with zero false alarms, against the control's 67% at 7,804 s. A ~50× latency margin, not a
   detection-rate margin.
3. **Analytical redundancy recovers the "undetectable" attack.** Head C detects the consistent bias at
   83% [70–97] where both other heads are structurally blind at 0%. But its advantage over the random
   control (63% [46–81]) has **overlapping confidence intervals**, and its latency (~15,100 s) is only
   modestly better than the control's (~18,100 s). The mechanism is sound and the effect is real, but at
   30 episodes this is **suggestive rather than established**.
4. **The learned residual detector does not beat the random control on eclipse or resource bias** —
   on eclipse it is *worse* (27–40% vs 53–67%). Its one genuine win is the access-window spoof, 83%
   [70–97] against 53% [35–71]. A Telemanom-style detector is therefore not, on its own, a defence for
   this threat model.

The through-line: **physics-based heads carry this problem, and the learned head largely does not.**
Each attack is caught by exactly one head, and each head is blind to the others — geometry for eclipse,
analytical redundancy for battery bias, learned residual for access windows.

**Statistical scope.** 30 episodes per cell. Differences with overlapping CIs above are not claimed as
real. Only two results survive that bar cleanly: geometry's 100%-at-159 s, and the residual head's
access-window advantage.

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
- **Detector**: three heads (learned dynamics residual, orbital-geometry consistency, power-balance
  analytical redundancy), trained/fitted on 50 clean episodes (5,163 transitions; 1,680 gradient
  updates for the learned head), calibrated on 14 held-out clean episodes, evaluated on **30 episodes**
  per attack. Five attack configurations, not the full 29-cell grid.
- **Both victims** were run through the identical pipeline: the rule-based operator
  ([results/heuristic/](results/heuristic)) and the PPO operator ([results/ppo/](results/ppo)). The
  detection table above is the PPO victim; the heuristic detector JSON is in `results/heuristic/`.
- **Detection rates use 30 episodes per cell**, with 95% confidence intervals reported. Differences
  with overlapping intervals are not claimed as real — see the statistical scope note above.
- **PPO trained 500k steps**, one seed, ~85 minutes on 16 CPU workers. The reference BSK-RL paper
  trains ~50M steps; this does not, and claims no parity. No hyperparameter search was run, and no
  multi-seed variance is reported.
- Attacks saturate against the rule-based operator because its logic is threshold-based.

## Baseline operator

A rule-based eclipse-aware operator (charge before eclipse, desaturate, downlink when the buffer is
full, otherwise image) is the baseline PPO must beat. Measured on 16 clean episodes:

| | rule-based | PPO (500k steps) |
|---|---|---|
| survival rate | **1.00** | 0.94 |
| mean reward | 25.4 | **38.2** (+50%) |
| min battery | 0.47 | **0.18** |
| actions used | Charge, Downlink, Image | Charge, Desat, Downlink, Image ×2 |

PPO trades a little survival for substantially more data return, and operates far closer to the power
limit — which is why it is the more interesting victim. It also learned to use reaction-wheel
desaturation, which the rule-based operator never needed, while almost abandoning the explicit Charge
action (0.2% of steps).

Basilisk is CPU-bound and the policy is a small MLP, so parallelism goes into environment workers rather
than a GPU. Throughput rose from 33 to 86 fps during training as episodes lengthened from 9 to 95 steps
and per-episode reset cost amortized.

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
