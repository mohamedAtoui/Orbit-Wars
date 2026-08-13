# Blindsight — Execution Plan

Companion to [PROJECT_BRIEF.md](PROJECT_BRIEF.md). This is the build order, with facts
re-verified on 2026-08-13 and decisions resolved so the build never stalls on a choice.

## Verified facts (updates to the brief — build against these)

| Brief said | Verified now |
|---|---|
| bsk-rl v1.3.0 | **v1.3.4** (PyPI, released 2026-07-28), Python ≥3.10 |
| Basilisk "historically needs a compiled build (cmake, swig, conda)" | **No longer.** `pip install bsk` → Basilisk 2.11.1 with prebuilt manylinux x86-64/aarch64 wheels (cp39-abi3, Python 3.9–3.14). Plain pip works on Modal Linux containers. |
| Phase 0 budget: 60–90 min before bailing to fallback | Keep the gate and the fallback, but expect ~15–30 min. The 60–90 min bail rule still stands if wheels somehow fail at import/runtime (e.g. missing shared libs in the container). |

Local environment: Modal CLI 1.1.4 installed and on PATH; Python 3.14.3.

## Decisions resolved up front (so the build doesn't stall)

- **Environment**: start from bsk-rl's single-satellite `GeneralSatelliteTasking` demo config
  (the one the paper trains to ~94.5% survival) — battery + storage + imaging + downlink,
  five-orbit episodes. Verify exact class/kwargs against the live v1.3.4 docs in a scratch
  cell before writing `envs.py` (guardrail 8.1 of the brief).
- **Trainer**: SB3 PPO, `MlpPolicy`, default hyperparameters first; only tune if survival
  plateaus below ~70%. Vectorize with `SubprocVecEnv` (Basilisk is CPU-bound; one env per core).
- **Attack surface**: a `gym.ObservationWrapper` around the trained policy's eval env.
  Attacks never touch the simulator state — only the observation vector the policy sees.
  This keeps ground truth intact for metrics and for the detector's "actual dynamics" signal.
- **Detector**: a one-step observation-prediction model (small MLP or GRU trained on clean
  rollouts: predict obs[t+1] from obs[t], action[t]; flag when prediction error exceeds a
  quantile threshold calibrated on clean validation rollouts). CUSUM on the residual for
  latency measurement. This is the simplest design that yields all three required outputs
  (latency, FPR, undetectable-spoof list). No fancier model unless this one is degenerate.
- **Compute**: train on one GPU container (policy net is tiny — a T4/A10 is plenty; the
  bottleneck is CPU env stepping, so request high CPU count). Attack/detector grids are
  CPU-only `.map()` fan-outs. All artifacts to a Modal Volume, synced down to `results/`.

## Build order (3–4 days)

### Day 1 — Phase 0 gate + Phase 1 training launched
1. Scaffold repo per brief §6. `pyproject.toml` pinning `bsk-rl==1.3.4`, `bsk==2.11.1`,
   `stable-baselines3`, `torch`, `matplotlib`, `imageio`.
2. `modal_app.py`: image = `debian_slim` + pip installs. Entrypoint `smoke_test`:
   import bsk_rl, construct env, 100 random steps, print obs shape / action space /
   one-episode wall-clock. **Commit this first, keep it green.**
3. Gate decision: if smoke test isn't green within 60–90 min of effort, switch to the
   pure-Python fallback env and flag it in the README. (Unlikely now — wheels exist.)
4. `envs.py` + `train.py`: SB3 PPO, fixed seed, config logged to JSON alongside the model.
   Launch training on Modal (checkpoints every N steps to the Volume). Use the one-episode
   wall-clock from step 2 to size total steps to an overnight budget — do NOT default to
   the paper's 50M; start with what fits in ~8–12 h and extend only if survival is poor.

### Day 2 — Phase 1 accepted + Phase 2 attacks
1. Pull learning curve; accept when survival is a clear majority over multi-orbit episodes
   with non-trivial data collected. If not: one round of tuning (ent_coef, n_steps, lr),
   relaunch, and proceed to write Phase 2 code against a checkpoint while it runs.
2. `attacks.py`: three `ObservationWrapper` attacks, each with a strength/budget param:
   eclipse spoof, access-window spoof (suppress + fabricate variants), resource bias
   (battery high-bias is the headline case). Unit-test each: assert the wrapper perturbs
   exactly the intended obs indices and respects the budget.
3. `evaluate.py` + Modal `.map()` grid: {3 attacks × ≥5 strengths × ≥20 seeded episodes}
   plus clean baseline. Metrics per cell: survival rate, data downlinked, time-to-failure.
   Log the exact grid in the README (guardrail: no silent caps).
4. Output: degradation table + plot (mission metric vs strength, per attack).

### Day 3 — Phase 3 detector
1. Collect clean-rollout dataset (reuse the Day-2 clean episodes; add more via `.map()`).
2. Train predictor on clean (obs, action) → next-obs. Calibrate threshold for a target
   FPR (e.g. 1% per-episode) on held-out clean rollouts.
3. Evaluate against every attack cell from Day 2: detection latency (steps from attack
   onset to first alarm) vs strength, FPR on clean, and the explicit list of spoofs that
   stay under the noise floor. **The undetectable list is a required deliverable** —
   expect small resource biases to be invisible; say so plainly.
4. Optional same-day: ROC-style latency/FPR trade-off curve per attack type.

### Day 4 — Phase 4 visual + Phase 5 writeup
1. `viz.py`: headline animation — orbit + coverage, attacked window flagged, battery
   curve diving under the eclipse spoof, detector alarm firing before the brownout.
   Pick the single most cinematic episode from the Day-2/3 logs; matplotlib animation →
   MP4/GIF via imageio. Static README figure alongside.
2. README: threat model, method, results tables/figures, honest novelty line (brief §1
   verbatim: the *target* is new, not the attack-on-policy idea), reading lineage (§7),
   and any caps/sampling disclosures.
3. CI: GitHub Actions running the smoke test (local pip install of bsk wheels — no Modal
   needed in CI) + attack unit tests.

## Risks and pre-committed mitigations

- **Wheel import fails on Modal** (missing system libs): add the reported `apt` packages
  to the image; if >90 min total, take the brief's fallback env.
- **Training too slow / survival poor**: shrink episode length (e.g. 3 orbits) or use
  bsk-rl's simpler demo config; the attack/detector story is unchanged by env fidelity.
- **Attacks don't degrade the mission** (policy is accidentally robust): raise strength
  range, or attack at decision-critical times only (e.g. spoof eclipse only near true
  eclipse entry). A timing-targeted attack is also a better story than a constant one.
- **Detector trivially wins** (spoofs are glaring outliers): report it, then tighten the
  attacks (bounded perturbations consistent with sensor noise) — the interesting frontier
  is stealthy-but-damaging, and the grid sweep already produces it.
- **Everything is undetectable** (predictor too weak): fall back to detecting on the
  *consequence* stream (predicted vs actual battery/storage dynamics) rather than raw obs.

## Stretch (only after Phases 1–4): adversarial retraining, const