# Orbit Wars

Observation-spoofing experiments against a satellite imaging planner, with
physics-based and learned telemetry detectors. Built on Basilisk, BSK-RL, and PPO.

![Recorded experiment summary](results/ppo/summary.png)

## Current evidence

The saved experiment compares three attack families against one trained policy
and a rule-based operator, using paired clean/attacked mission seeds. Detector
performance depends on the attack: no single alarm covers all three families.

These are **single-training-seed, fixed-onset results**, not a general guarantee
that harmful attacks are detectable. The historical false-alarm numbers were
measured on threshold-calibration missions. The current pipeline adds separate
clean evaluation missions; historical figures have not been regenerated with
that correction.

The [results and corrections](docs/historical-results.md) contain the original
tables and failure analysis. [Experiment protocol](docs/experiments.md) explains
the new seed/onset grid and provenance requirements.

## Quick check — no cloud account

Python 3.11 and [uv](https://docs.astral.sh/uv/) are recommended.

```bash
# Attack and metric checks; no simulator, GPU, or Modal needed.
uv venv --python 3.11
uv pip install numpy pytest
uv run --no-sync python -m orbit_wars.smoke --offline
uv run --no-sync python -m pytest
```

Simulator-dependent tests skip when BSK-RL is absent. To run a real mission:

```bash
uv pip install -e '.[dev]'
uv run --no-sync python -m orbit_wars.smoke
```

The simulator requires a platform supported by the pinned Basilisk wheels.
The offline check verifies plumbing only; it produces no mission evidence.

## Reproduce or extend an experiment

```bash
# Validate and print the frozen matrix without starting training.
uv run --no-sync python -m orbit_wars.campaign \
  --config configs/multiseed.json --out results/multiseed

# Add --execute to run local training and evaluation after allocating compute.
```

The campaign trains separate policies, varies attack onset, keeps training,
calibration, and evaluation mission seeds disjoint, and saves raw episode
outcomes. Reports include complete config, package/source versions, and policy
hashes. Existing checkpoints are not bundled; training is required for new runs.

## Layout

- `orbit_wars/` — mission, policies, attacks, detectors, metrics, and campaign CLI.
- `configs/` — explicit experiment matrices.
- `tests/` — offline checks and optional simulator integration tests.
- `results/` — recorded metrics and figures.
- `docs/` — protocol and historical analysis.
- `modal_app.py` — optional cloud entry points; local commands are sufficient.

## References

[BSK-RL](https://avslab.github.io/bsk_rl/),
[Telemanom](https://arxiv.org/abs/1802.04431), and
[anomaly-metric pitfalls](https://arxiv.org/abs/2109.05257).
