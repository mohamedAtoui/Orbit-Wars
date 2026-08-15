# Orbit Wars — Build Plan

> **This is the plan as written before the build, kept as a record of intent. It is not the results.**
> See [README.md](README.md) for what was actually measured. Three of its predictions did not survive
> contact:
>
> * It planned a **two-head** detector. A third head (power-balance analytical redundancy) turned out
>   to be necessary, and is the only one that sees the attack that matters against the trained policy.
> * It predicted the consistent resource bias would be **undetectable from telemetry alone**. That is
>   true for both heads it planned, but false in general — analytical redundancy recovers it.
> * It assumed the eclipse spoof would be the headline attack. It is, against the rule-based operator;
>   the trained policy ignores it completely.

## Context

`Orbit-Wars` is an empty repo (`.git` only). The project takes its name from the repo. The goal is the
one from `PROJECT_BRIEF.md` (drafted there under the working title "Blindsight"): train an autonomous
satellite operator with RL, poison its situational awareness, and build a detector that catches the
attack from telemetry before the mission fails. Target: 3–4 days, built on Modal.

Before planning I checked the live package index, the bsk-rl docs, and the literature. Three things
came back that change the build, and one that changes the *claim*. They're in the next two sections;
everything after is built on verified API and named prior work, not on the brief's assumptions.

---

## What research changed

**1. Phase 0 is no longer a risk.** `bsk` (Basilisk) now ships prebuilt `manylinux` abi3 wheels —
v2.11.1, released 2026-07-27, covering CPython 3.9–3.14. On a Modal Linux container `pip install bsk`
pulls a binary. No cmake, no swig, no conda. The brief's 60–90 minute kill switch and pure-Python
fallback env stay written down, but I expect neither to trigger.

**2. Actions are variable-duration macro-actions, so a "step" is not a fixed slice of time.**
`Charge`, `Desat`, `Downlink`, `Scan` all take an optional `duration`, and when omitted the env's
`max_step_duration` governs. Two consequences the brief doesn't account for: detection latency must be
measured in **seconds of simulated time, not steps**, and the detector's dynamics model must be
**conditioned on Δt** or it will be fitting noise. This is the easiest way to get a quietly wrong result.

**3. `obs_type` can be set to `dict`.** That's the enabling trick for Phase 2 — the attack can be
defined against *named* observation fields and never against guessed flat-vector indices.

**4. The detector as specced would have been benchmarked on a discredited metric.** See Phase 3.
This is the finding I'd most want caught before writing code, not after.

---

## Prior work and positioning

The novelty claim survives the literature check, but it needs sharpening and one citation is wrong.

**Nearest neighbor — and the opening it leaves.** *Adversarial Machine Learning Threats to Spacecraft*
(Thummala, Sharma, Calabrese, Falco; Cornell/UNC, [arXiv:2405.08834](https://arxiv.org/html/2405.08834v1),
2024) builds a taxonomy of AML threats to spacecraft and demonstrates two attacks — poisoning a GNC
algorithm and an evasion attack on crater detection for terrain-relative navigation. It is
**perception- and navigation-focused**, and it lists anomaly detection among proposed mitigations
without building or evaluating one. That is precisely our gap: we instantiate a cell of their taxonomy
they didn't (evasion against an onboard RL *planner*) and we actually build and measure the detector
they only gesture at. Cite them as the closest framing, not as something we're beating.

**No direct hit on the combination.** Searches across RL-for-EO-satellite-scheduling and
adversarial-RL turned up plenty of both halves and nothing joining them. The EO-scheduling RL
literature (Frontiers comparative analysis 2023, the AEOSSP line of work) treats degradation as
*natural* — cloud cover, atmospheric turbulence, resolution limits — not adversarial. The brief's
framing holds: the attack-on-policy idea is old, the **target** is new.

**Citation correction — the brief anchors the wrong paper.** It cites Gleave et al. 2020 (adversarial
policies) alongside Huang et al. 2017. But Gleave's threat model is an adversarial *opponent agent* in
a competitive game, which is not what we do. Our threat model — the true environment state is
untouched, only the agent's *observation* of it is corrupted — is exactly the **State-Adversarial MDP
(SA-MDP)** of Zhang et al., [NeurIPS 2020 Spotlight](https://proceedings.neurips.cc/paper/2020/hash/f0eb6568ea114ba6e293f903c34d7488-Abstract.html).
Anchor on SA-MDP + Huang 2017; mention Gleave only as adjacent, differently-scoped work. Getting this
wrong in the README is the kind of thing a reviewer notices immediately.

**We are not claiming the strongest attack, and should say so.** Zhang et al. also give the MAD
(maximal action difference) and Robust Sarsa attacks, and *Who Is the Strongest Enemy?*
([arXiv:2106.05087](https://arxiv.org/pdf/2106.05087)) pursues optimal evasion. Our hand-designed
spoofs are deliberately **weaker and more realistic** — physically plausible corruptions an attacker
could actually inject — while gradient-based attacks give the *upper bound*. Frame it as
realistic-threat vs attack-ceiling, not as a limitation we're hiding.

**The detector has a canonical baseline we must cite and beat-or-match.** Telemanom
([Hundman et al. 2018](https://arxiv.org/pdf/1802.04431), [code](https://github.com/khundman/telemanom))
is *the* spacecraft-telemetry anomaly detection reference: LSTM forecasts telemetry, prediction error
becomes the anomaly signal, plus nonparametric dynamic thresholding. Head A of our detector is
essentially that architecture. Cite it, borrow its thresholding, and run it as the named baseline.

---

## Verified API (build against this, don't re-derive)

Versions: `bsk-rl` 1.3.4 (2026-07-28), `bsk` 2.11.1 (2026-07-27), Python ≥3.10. Pin the Modal image to
**Python 3.11** — inside the abi3 range, away from the bleeding edge. (Local Python is 3.14; irrelevant,
everything runs in the container.)

Construction is via `gym.make`, and the satellite is a subclass with `ClassVar` specs:

```python
class MyScanningSatellite(sats.AccessSatellite):
    observation_spec: ClassVar[list[obs.Observation]] = [
        obs.SatProperties(
            dict(prop="storage_level_fraction"),
            dict(prop="battery_charge_fraction"),
        ),
        obs.Eclipse(),
    ]
    action_spec: ClassVar[list[act.Action]] = [
        act.Scan(duration=60.0),
        act.Charge(duration=600.0),
    ]

env = gym.make(
    "SatelliteTasking-v1",
    satellite=sat,
    scenario=scene.UniformNadirScanning(),
    rewarder=data.ScanningTimeReward(),
    time_limit=5700.0,
    log_level="INFO",
)
```

- **Envs:** `SatelliteTasking` (single-agent Gymnasium — our target), `GeneralSatelliteTasking`,
  `ConstellationTasking` (PettingZoo, the multi-sat stretch goal).
- **Satellites:** `Satellite` → `AccessSatellite` (ground-location access opportunities) →
  `ImagingSatellite` (agile imaging). Use `ImagingSatellite` for the full power+data+imaging mission.
- **Obs:** `SatProperties(*dicts, name=)` where each dict is `{prop, module?, norm?, name?, fn?}`;
  `OpportunityProperties(*dicts, n_ahead_observe=, type='target')` with preset fns including
  `opportunity_open`, `opportunity_mid`, `opportunity_close`, `priority`, `target_angle`;
  `Eclipse(norm=1.0)`; `Time(norm=, observe_time_remaining=)`.
- **Actions:** `Charge/Desat/Downlink/Scan(name=None, duration=None)`;
  `Image(n_ahead_image, max_duration=None)` adds `n_ahead_image` discrete actions.
- **Sim params:** passed as `sat_args`, where any value may be a zero-arg callable returning a
  randomized value, e.g. `sat_args={"mass": lambda: np.random.uniform(95.0, 105.0), "Kp": 0.3}`.
  **Call `default_sat_args()` to enumerate what's actually available** rather than inventing kwargs.
- `dyn_type` / `fsw_type` are class attributes accepting a type or tuple of types. The docs index
  doesn't name which dyn model supplies battery/storage/wheel-speed — **resolve by introspection in the
  Day 1 scratch cell**, not by guessing class names. This is a brief guardrail; honor it.
- Reference benchmark to mirror: `aeos_single`. Their training examples use RLlib; we port to SB3.

---

## Design decisions

**D1 — Train flat, attack semantically.** Build the env once with `obs_type="dict"` and record the
field-name → flat-index map; persist to `results/obs_index_map.json`. Train with the default
`np.ndarray` obs so SB3 sees a plain `Box`. Attacks are written against names
(`"eclipse.eclipse"`, `"sat_props.battery_charge_fraction"`) and resolved through the map at runtime.
Without this, every attack is a magic-number index and the Phase 2 grid is unauditable.

**D2 — Define attacks in physical units, apply before normalization.** Properties carry a per-property
`norm`. If strength is defined post-normalization, "strength 0.2" means nothing physical and the
degradation curves aren't interpretable. Spoof the raw value, then normalize.

**D3 — Attack budget has two axes: magnitude and *when*.** An eclipse spoof is nearly free most of the
orbit and decisive in the minutes before eclipse entry. Parameterize each attack by
`(strength, onset_time, duration)`; sweep strength as the headline axis, onset as a secondary study.
A magnitude-only sweep understates every attack.

**D4 — Two-head detector.** The change I'd most defend.
  - *Head A, learned dynamics residual (Telemanom-style):* train `f(obs_t, a_t, Δt) → obs_{t+1}` on
    clean rollouts; the residual is the anomaly score, thresholded with Hundman et al.'s **nonparametric
    dynamic thresholding** rather than a hand-picked constant.
  - *Head B, physics-consistency check:* eclipse timing and ground-station access windows are
    **deterministic from the orbit**. A spoofed eclipse contradicts propagated geometry no matter how
    smooth it is. This head is a physics prior, not a learned model — and it's the part Telemanom
    structurally cannot have, which is our contribution over the baseline.

  The payoff: the brief's *required* "undetectable" finding becomes a principled result rather than a
  shrug. A **consistent** resource bias (same offset on every observation) preserves every transition
  delta, so Head A sees no residual, and no independent geometric anchor exists for battery state, so
  Head B has nothing to check. Predicted headline: *eclipse and access-window spoofs are detectable via
  orbital-geometry consistency; a consistent resource bias is not detectable from telemetry alone.*
  The consistent-vs-inconsistent ablation is the evidence.

**D5 — CPU fan-out, not GPU.** Basilisk is CPU-bound and the policy is a small MLP; a GPU buys little
and costs more. Train on one large multi-core CPU container with `SubprocVecEnv`, spend the parallelism
budget on `.map()` across the attack grid. Revisit only if training is measurably policy-net-bound.

**D6 — Ban the point-adjust metric; ship a random-detector control.** The standard point-adjust (PA)
protocol for time-series anomaly detection is discredited: Kim et al. (AAAI 2022,
[arXiv:2109.05257](https://arxiv.org/abs/2109.05257)) showed a **random anomaly score beats
state-of-the-art methods** under PA. If we report PA numbers, our detector result is worthless and a
reviewer will know it. So: report **event-wise / range-based** precision-recall, detection latency, and
alarm rate — never point-adjusted F1 — and include a **random-detector control** in every results
table. If the control scores near our detector on a metric, the metric is broken, not the detector.
This costs about an hour and is the single highest-credibility-per-hour item in the plan.

---

## Phases

Repo layout follows the brief, with the package renamed to match the repo:
`orbit_wars/{envs,train,attacks,detector,evaluate,viz}.py`, `modal_app.py`, `tests/smoke_test.py`,
`results/`. (The brief says `blindsight/`; use `orbit_wars/` — underscore, since it's an importable
Python package.)

### Phase 0 — Install gate (timebox: 90 min, hard)
1. Scaffold repo + `modal_app.py` image: Python 3.11 → `pip install bsk==2.11.1 bsk-rl==1.3.4
   stable-baselines3 torch numpy matplotlib imageio`. Add a Modal Volume for results.
2. `tests/smoke_test.py`: import `bsk_rl`, construct one `SatelliteTasking` env, run 100 random steps,
   print obs shape, action space, one-episode wall-clock.
3. Scratch cell: `default_sat_args()` and `dyn_type` introspection to resolve the battery/storage/wheel
   property names for real.

**Acceptance:** smoke test green and committed *before any other code*. One-episode wall-clock recorded —
that number sets the entire compute budget downstream.
**Kill switch:** not working at 90 minutes → pip-only Gymnasium orbital env, identical attack/detector
design, substitution flagged loudly in the README.

### Phase 1 — Baseline operator (Day 1)
`envs.py` pins the mission: `ImagingSatellite`, obs = SatProperties(battery, storage) +
OpportunityProperties(access windows, `n_ahead_observe`) + Eclipse + Time; actions = Charge, Desat,
Downlink, Image. Episodes ≈ 5 orbits (the tutorial's `time_limit=5700.0` is ~1 orbit, so ~28,500 s).
`train.py` runs SB3 PPO. Emit `obs_index_map.json` here (D1). Fixed seed, config logged to `results/`.

Do **not** chase the paper's 50M steps / 94.5% survival. Target ~1–3M steps and a clear-majority
survival rate, and state the actual step budget in the README rather than implying parity.

**Acceptance:** trained policy surviving a clear majority of multi-orbit episodes with non-trivial data
collected; learning curve in `results/`; rerunning the seed reproduces it.

### Phase 2 — The attack (Day 2)
`attacks.py` — a Gymnasium `ObservationWrapper` adversary, three spoofs, each `(strength, onset,
duration)` per D3, physical units per D2:
1. **Eclipse spoof** — false shadow timing → image through a brownout.
2. **Access-window spoof** — suppressed/false ground windows → missed downlink, storage overflow.
3. **Resource bias** — biased battery/storage, in both *consistent* and *inconsistent* variants (the
   consistent variant is the Phase 3 payload).

Fan attack-type × strength across Modal with `.map()`, results to the Volume.

**Acceptance:** degradation-vs-strength table and plot per attack type (survival-rate drop, data lost).
Log the exact strengths swept — a 5-point sweep is a 5-point sweep, not a curve.

### Phase 3 — The detector (Day 3)
`detector.py` implements D4's two heads, evaluated under D6's metric rules. All timing in **simulated
seconds**:
- **Detection latency** — attack onset → first alarm, vs strength.
- **Lead time** — `t_failure − t_alarm`. The money metric; it's what "catches it before the mission
  fails" actually means. A detector firing after the brownout has latency but no lead time.
- **False positives** on clean rollouts as alarms/hour, thresholds calibrated on held-out clean data.
- **Baselines in every table:** Telemanom-style Head A alone, and the random-detector control (D6).
- **The undetectable list** — explicit, with the consistent-vs-inconsistent ablation as evidence.

*Optional if Day 3 runs ahead:* a gradient-based attack (MAD-style, per Zhang et al.) as the
**attack ceiling** reference — how much worse could an optimal attacker do than our realistic spoofs?
This is the most valuable of the brief's stretch goals and the cheapest to bolt on here.

**Acceptance:** all of the above per attack type. The undetectable finding is a deliverable, not a failure.

### Phase 4 — Headline visual (Day 4 AM)
`viz.py`: one animation — orbit + coverage with the attacked window flagged, battery curve diving under
the eclipse spoof, detector firing before the brownout. GIF/MP4 in `results/` plus a README still.

### Phase 5 — Writeup (Day 4 PM)
README: threat model (SA-MDP framing), method, results, the Section 1 novelty line positioned against
Thummala et al., the corrected reading lineage, and every silent cap stated (step budget, sweep
resolution, episode counts, metric choice and why PA was rejected). Green CI on the smoke test.

### Stretch (only after 1–4 land)
Adversarial training via **SA-PPO** ([reference implementation](https://github.com/huanzhang12/SA_PPO))
rather than a hand-rolled variant — measure robustness gain vs clean-performance cost; constellation
cascade via `ConstellationTasking`.

---

## Risks

| Risk | Mitigation |
|---|---|
| Basilisk install fails despite wheels | 90-min kill switch → pip-only env, design unchanged, flagged in README |
| PPO doesn't learn power management in budget | Reward shaping via `data` rewarder; accept lower survival and report honestly — the attack/detector result doesn't require a 94.5% baseline |
| Detector result is a metric artifact | D6: no point-adjust, event-wise metrics, random-detector control in every table |
| Detection latency measured in steps | D2/Phase 3 mandate simulated seconds; Δt is a model input |
| Attack indices drift when obs spec changes | `obs_index_map.json` regenerated with the env; assert map length == obs dim at load |
| Unseeded `sat_args` randomizers | `sat_args` callables use `np.random`; seed explicitly and log the seed with every rollout |
| Overclaimed novelty | Position against Thummala et al. 2024 explicitly; SA-MDP not Gleave; realistic-threat vs attack-ceiling framing |

## Verification

1. `modal run modal_app.py::smoke` → env constructs, 100 steps, prints obs shape / action space / episode wall-clock.
2. `pytest tests/` green locally and in CI.
3. Reproducibility: rerun Phase 1 seed → identical learning curve; rerun one grid cell → identical metrics.
4. Attack sanity gate: strength 0 must reproduce clean-baseline metrics **exactly**. If it doesn't, the wrapper is leaking.
5. Detector sanity gates: FPR at the calibrated threshold on clean rollouts within tolerance; and the random-detector control must score **clearly worse** than the real detector. If it doesn't, stop and fix the metric before reporting anything.
6. Eyeball the Phase 4 animation against the raw battery/eclipse traces before it goes in the README.
