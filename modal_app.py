"""Modal entrypoints for Orbit Wars.

Phase 0 lives here: build an image with Basilisk + BSK-RL and prove it runs.

Basilisk ships prebuilt manylinux abi3 wheels as of bsk 2.11.1, so this is a
plain pip install with no C++ toolchain. Pinned to Python 3.11: inside the abi3
range (3.9-3.14) and away from the bleeding edge.
"""

import modal

PY_VERSION = "3.11"
BSK_VERSION = "2.11.1"
BSK_RL_VERSION = "1.3.4"

image = (
    modal.Image.debian_slim(python_version=PY_VERSION)
    .pip_install(
        f"bsk=={BSK_VERSION}",
        f"bsk-rl=={BSK_RL_VERSION}",
        "stable-baselines3>=2.3",
        "numpy",
        "matplotlib",
        "imageio",
        "pytest",
    )
    # Basilisk is single-threaded per environment worker; letting each worker
    # spawn a BLAS thread pool makes 16 parallel envs contend badly.
    .env(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            # Python randomizes string hashing per process, so any set or dict
            # iteration over target IDs orders differently in each container.
            # That changed which targets got imaged and therefore the reward,
            # while step count and mission duration stayed identical -- results
            # reproduced within a process but not across containers.
            "PYTHONHASHSEED": "0",
        }
    )
    .add_local_python_source("orbit_wars")
    .add_local_dir("tests", "/root/tests")
)

app = modal.App("orbit-wars", image=image)
volume = modal.Volume.from_name("orbit-wars-results", create_if_missing=True)
RESULTS = "/results"


@app.function(timeout=900)
def probe() -> dict:
    """Introspect the live BSK-RL API.

    The docs index does not name which dynamics model supplies battery, storage
    and reaction-wheel state, so resolve it here rather than guessing class
    names in envs.py.
    """
    import bsk_rl
    from bsk_rl import act, data, obs, sats, scene

    report: dict = {}
    report["bsk_rl_version"] = getattr(bsk_rl, "__version__", "unknown")

    try:
        import Basilisk

        report["basilisk_version"] = getattr(Basilisk, "__version__", "unknown")
    except Exception as exc:  # noqa: BLE001 - surfacing the import failure is the point
        report["basilisk_import_error"] = repr(exc)

    def public(mod):
        return sorted(n for n in dir(mod) if not n.startswith("_"))

    import inspect

    from bsk_rl.utils import orbital

    report["utils.orbital"] = public(orbital)
    for fn_name in ("random_orbit", "walker_delta", "rv2HN", "elevation"):
        fn = getattr(orbital, fn_name, None)
        if fn is not None:
            try:
                report[f"orbital.{fn_name}"] = f"{fn_name}{inspect.signature(fn)}"
            except (TypeError, ValueError):
                pass

    report["top_level"] = public(bsk_rl)
    report["sats"] = public(sats)
    report["obs"] = public(obs)
    report["act"] = public(act)
    report["scene"] = public(scene)
    report["data"] = public(data)

    for mod_name in ("sim", "dyn", "fsw"):
        try:
            mod = __import__(f"bsk_rl.sim.{mod_name}", fromlist=[mod_name])
            report[f"sim.{mod_name}"] = public(mod)
        except Exception as exc:  # noqa: BLE001
            report[f"sim.{mod_name}_error"] = repr(exc)

    # Which dyn/fsw models does the imaging satellite default to, and what
    # sim parameters can we actually set?
    try:
        sat_cls = sats.ImagingSatellite
        report["ImagingSatellite.dyn_type"] = repr(getattr(sat_cls, "dyn_type", None))
        report["ImagingSatellite.fsw_type"] = repr(getattr(sat_cls, "fsw_type", None))
        report["default_sat_args"] = sorted(sat_cls.default_sat_args().keys())
    except Exception as exc:  # noqa: BLE001
        report["sat_args_error"] = repr(exc)

    # SatProperties(prop=...) reads attributes off the dynamics model, so the
    # dyn model's properties are the authoritative list of observable state.
    def properties_of(cls):
        found = []
        for klass in cls.__mro__:
            for name, attr in vars(klass).items():
                if not name.startswith("_") and isinstance(attr, property):
                    found.append(name)
        return sorted(set(found))

    try:
        report["ImagingDynModel.properties"] = properties_of(sats.ImagingSatellite.dyn_type)
        report["ImagingFSWModel.properties"] = properties_of(sats.ImagingSatellite.fsw_type)
    except Exception as exc:  # noqa: BLE001
        report["dyn_properties_error"] = repr(exc)

    return report


@app.function(timeout=900)
def apidoc() -> str:
    """Dump signatures and docstrings for the classes we compose envs from."""
    import inspect

    from bsk_rl import act, data, obs, scene

    targets = [
        obs.SatProperties,
        obs.OpportunityProperties,
        obs.Eclipse,
        obs.Time,
        act.Charge,
        act.Desat,
        act.Downlink,
        act.Image,
        scene.UniformTargets,
        scene.CityTargets,
        data.UniqueImageReward,
        data.ResourceReward,
    ]

    chunks = []
    for target in targets:
        try:
            sig = str(inspect.signature(target.__init__))
        except (TypeError, ValueError) as exc:
            sig = f"<unavailable: {exc}>"
        doc = inspect.getdoc(target.__init__) or inspect.getdoc(target) or ""
        chunks.append(f"===== {target.__name__}{sig}\n{doc}")
    return "\n\n".join(chunks)


@app.function(timeout=1800)
def test() -> int:
    """Run the Phase 0 test suite inside the image."""
    import subprocess

    return subprocess.run(["pytest", "-v", "/root/tests"], check=False).returncode


@app.function(timeout=900)
def diagnose(action: int = 0, max_steps: int = 40) -> dict:
    """Step the env with one fixed action and report why the episode ends."""
    import numpy as np

    from orbit_wars.envs import make_env

    env = make_env(seed=0)
    env.reset(seed=0)
    unwrapped = env.unwrapped
    satellite = unwrapped.satellite
    rng = np.random.default_rng(0)

    trace = []
    for i in range(max_steps):
        chosen = int(rng.integers(env.action_space.n)) if action < 0 else action
        _, reward, terminated, truncated, info = env.step(chosen)
        dynamics = satellite.dynamics
        trace.append(
            {
                "step": i,
                "action": chosen,
                "sim_time_s": round(float(unwrapped.simulator.sim_time), 1),
                "reward": round(float(reward), 4),
                "battery_frac": round(float(dynamics.battery_charge_fraction), 4),
                "storage_frac": round(float(dynamics.storage_level_fraction), 4),
                "wheel_frac": [round(float(w), 3) for w in np.atleast_1d(dynamics.wheel_speeds_fraction)],
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "is_alive": bool(satellite.is_alive()),
                "info": {k: str(v)[:200] for k, v in info.items() if k != "observation"},
            }
        )
        if terminated or truncated:
            break

    return {"action": action, "steps": len(trace), "trace": trace}


@app.function(timeout=1800, volumes={RESULTS: volume})
def smoke(n_steps: int = 100) -> dict:
    """Phase 0 gate: construct an env, step it, time one episode."""
    from orbit_wars.smoke import run_smoke

    result = run_smoke(n_steps=n_steps)
    volume.commit()
    return result


@app.function(cpu=4.0, timeout=1800)
def bench(n_targets: int = 1000) -> dict:
    """Separate reset cost from step cost -- they budget very differently."""
    import json
    import time

    import numpy as np

    from orbit_wars.envs import make_env

    reset_times = []
    env = None
    for i in range(5):
        if env is not None:
            env.close()
        started = time.perf_counter()
        env = make_env(seed=i, n_targets=n_targets)
        env.reset(seed=i)
        reset_times.append(time.perf_counter() - started)

    rng = np.random.default_rng(0)
    step_times = []
    for _ in range(60):
        started = time.perf_counter()
        _, _, terminated, truncated, _ = env.step(int(rng.integers(env.action_space.n)))
        step_times.append(time.perf_counter() - started)
        if terminated or truncated:
            break
    env.close()

    # The eclipse spoof is the headline attack, so confirm eclipses actually
    # occur on these orbits rather than assuming it.
    from orbit_wars.envs import observation_index_map

    index_map = observation_index_map(seed=0)
    eclipse_indices = [i for name, i in index_map["index"].items() if name.startswith("eclipse")]
    eclipse_seen = []
    for seed in range(6):
        probe_env = make_env(seed=seed, n_targets=50)
        observation, _ = probe_env.reset(seed=seed)
        eclipse_seen.append([round(float(np.asarray(observation)[i]), 4) for i in eclipse_indices])
        probe_env.close()

    result = {
        "n_targets": n_targets,
        "mean_reset_s": round(float(np.mean(reset_times)), 3),
        "mean_step_s": round(float(np.mean(step_times)), 4),
        "steps_measured": len(step_times),
        "reset_equivalent_steps": round(float(np.mean(reset_times) / np.mean(step_times)), 1),
        "eclipse_obs_by_seed": eclipse_seen,
    }
    print(json.dumps(result, indent=2))
    return result


@app.function(cpu=4.0, timeout=1800)
def orbit_check(n_seeds: int = 10) -> dict:
    """Confirm eclipses occur on every episode, and find the reset-cost driver.

    Some randomly-drawn orbits are eclipse-free (high beta angle), which would
    silently make the headline eclipse spoof a no-op on those episodes.
    """
    import json
    import time

    import numpy as np

    from orbit_wars.envs import OrbitWarsSatellite, make_env, observation_index_map

    class_defaults = OrbitWarsSatellite.default_sat_args()
    report: dict = {
        "default_utc_init": str(class_defaults.get("utc_init"))[:120],
        "default_oe": str(class_defaults.get("oe"))[:120],
    }

    index_map = observation_index_map(seed=0)
    eclipse_indices = [i for name, i in index_map["index"].items() if name.startswith("eclipse")]

    for label in ("random", "pinned"):
        degenerate = 0
        samples = []
        for seed in range(n_seeds):
            kwargs = {"n_targets": 50}
            if label == "pinned":
                kwargs["sat_args"] = {"oe": _pinned_orbit()}
            env = make_env(seed=seed, **kwargs)
            observation, _ = env.reset(seed=seed)
            values = [float(np.asarray(observation)[i]) for i in eclipse_indices]
            samples.append([round(v, 4) for v in values])
            # Both entries near zero means no eclipse transition was found.
            if max(abs(v) for v in values) < 1e-3:
                degenerate += 1
            env.close()
        report[label] = {"degenerate_episodes": degenerate, "of": n_seeds, "samples": samples}

    # Is scenario target generation what makes reset expensive?
    for n_targets in (1000, 200):
        times = []
        for seed in range(3):
            started = time.perf_counter()
            env = make_env(seed=seed, n_targets=n_targets)
            env.reset(seed=seed)
            times.append(time.perf_counter() - started)
            env.close()
        report[f"reset_s_n_targets_{n_targets}"] = round(float(np.mean(times)), 3)

    print(json.dumps(report, indent=2))
    return report


def _pinned_orbit():
    """Fixed 500 km, 45-degree orbit with only the phase randomized."""
    import numpy as np
    from bsk_rl.utils.orbital import random_orbit

    return lambda: random_orbit(
        i=45.0, alt=500.0, Omega=0.0, omega=0.0, f=float(np.random.uniform(0.0, 360.0))
    )


@app.function(cpu=16.0, memory=32768, timeout=6 * 3600, volumes={RESULTS: volume})
def train(
    total_timesteps: int = 1_000_000,
    n_envs: int = 16,
    seed: int = 0,
    tag: str = "baseline",
) -> dict:
    """Phase 1: train the baseline operator.

    CPU-only by design: Basilisk is CPU-bound and the policy is a small MLP, so
    parallelism belongs in the environment workers rather than a GPU.
    """
    from orbit_wars.train import train as run_train

    summary = run_train(
        f"{RESULTS}/{tag}",
        total_timesteps=total_timesteps,
        n_envs=n_envs,
        seed=seed,
    )
    volume.commit()
    return summary


@app.function(cpu=8.0, memory=16384, timeout=2 * 3600, volumes={RESULTS: volume})
def evaluate_baseline(tag: str = "baseline", n_episodes: int = 20, seed: int = 10_000) -> dict:
    """Compare the trained policy against the heuristic operator on clean rollouts."""
    import json

    from stable_baselines3 import PPO

    from orbit_wars.evaluate import evaluate, sb3_policy
    from orbit_wars.envs import observation_index_map
    from orbit_wars.policies import HeuristicOperator

    seeds = [seed + i for i in range(n_episodes)]
    model = PPO.load(f"{RESULTS}/{tag}/policy", device="cpu")

    results = {
        "ppo": evaluate(sb3_policy(model), seeds),
        "heuristic": evaluate(HeuristicOperator(observation_index_map(seed=0)), seeds),
    }
    with open(f"{RESULTS}/{tag}/baseline_eval.json", "w") as handle:
        json.dump(results, handle, indent=2)
    volume.commit()

    return {
        name: {k: v for k, v in result.items() if k != "episodes"}
        for name, result in results.items()
    }


def _load_policy(tag: str, kind: str = "ppo"):
    """Load an operator and its observation layout.

    ``kind="heuristic"`` runs the whole attack and detection pipeline against
    the rule-based operator, which lets Phases 2 and 3 be validated end to end
    without waiting on training.
    """
    import json

    from orbit_wars.envs import observation_index_map

    if kind == "heuristic":
        from orbit_wars.policies import HeuristicOperator

        index_map = observation_index_map(seed=0)
        return HeuristicOperator(index_map), index_map

    from stable_baselines3 import PPO

    from orbit_wars.evaluate import sb3_policy

    model = PPO.load(f"{RESULTS}/{tag}/policy", device="cpu")
    with open(f"{RESULTS}/{tag}/obs_index_map.json") as handle:
        index_map = json.load(handle)
    # JSON keys are strings; indices must be ints.
    index_map["index"] = {name: int(i) for name, i in index_map["index"].items()}
    return sb3_policy(model), index_map


@app.function(cpu=2.0, timeout=3600, volumes={RESULTS: volume})
def run_attack_cell(cell: dict) -> dict:
    """Evaluate one (attack, strength) cell over a set of episode seeds."""
    from orbit_wars.attacks import build_attack
    from orbit_wars.evaluate import evaluate
    from orbit_wars.grid import cell_label

    policy, index_map = _load_policy(cell["tag"], cell.get("policy", "ppo"))
    seeds = [cell["seed_base"] + i for i in range(cell["n_episodes"])]

    kwargs = {k: v for k, v in cell.items() if k in ("consistent",)}

    def factory():
        return build_attack(
            cell["kind"],
            index_map,
            strength=cell["strength"],
            onset_s=cell["onset_s"],
            **kwargs,
        )

    # The clean baseline is re-run inside this container, against the same
    # seeds, so degradation is a paired within-container comparison.
    #
    # Episodes are bit-stable within a process but not across containers:
    # probing one seed in four containers gave two stable values (23.28 and
    # 24.35), with both global RNGs seeded and PYTHONHASHSEED pinned. That is
    # floating-point variation in Basilisk's C++ numerics across heterogeneous
    # cloud CPUs, which nudges a single imaging decision. It moves reward by a
    # few percent on some seeds and leaves survival unchanged. Pairing makes
    # the comparison immune to it; comparing against a baseline computed in a
    # different container would not be.
    summary = evaluate(policy, seeds, attack_factory=factory)
    baseline = evaluate(policy, seeds, attack_factory=None)

    return {
        "label": cell_label(cell),
        "cell": cell,
        **{k: v for k, v in summary.items() if k != "episodes"},
        "baseline_survival_rate": baseline["survival_rate"],
        "baseline_mean_reward": baseline["mean_reward"],
        "survival_delta": round(summary["survival_rate"] - baseline["survival_rate"], 4),
        "reward_delta": round(summary["mean_reward"] - baseline["mean_reward"], 4),
        "reward_retained": (
            round(summary["mean_reward"] / baseline["mean_reward"], 4)
            if baseline["mean_reward"]
            else None
        ),
        "episodes": summary["episodes"],
    }


@app.function(cpu=2.0, timeout=1800)
def sat_defaults() -> dict:
    """Print the power and data parameters that set the mission's difficulty."""
    import json

    from orbit_wars.envs import OrbitWarsSatellite, default_sat_args

    defaults = OrbitWarsSatellite.default_sat_args()
    interesting = [
        "panelArea",
        "panelEfficiency",
        "basePowerDraw",
        "instrumentPowerDraw",
        "transmitterPowerDraw",
        "rwBasePower",
        "batteryStorageCapacity",
        "storedCharge_Init",
        "instrumentBaudRate",
        "transmitterBaudRate",
        "dataStorageCapacity",
        "storageInit",
        "imageTargetMinimumElevation",
    ]
    report = {
        "class_defaults": {k: str(defaults.get(k))[:80] for k in interesting},
        "our_overrides": {
            k: str(v)[:80] for k, v in default_sat_args().items() if k in interesting
        },
    }
    print(json.dumps(report, indent=2))
    return report


@app.function(cpu=8.0, timeout=3600, volumes={RESULTS: volume})
def policy_report(kind: str = "heuristic", tag: str = "baseline", n_episodes: int = 16) -> dict:
    """Clean-mission report for one operator, with a breakdown of how it fails."""
    import json
    from collections import Counter
    from pathlib import Path

    import numpy as np

    from orbit_wars.evaluate import rollout

    policy, index_map = _load_policy(tag, kind)
    episodes = [rollout(policy, seed=50_000 + i) for i in range(n_episodes)]

    action_totals: Counter = Counter()
    for episode in episodes:
        action_totals.update(episode["action_counts"])

    failures = [e for e in episodes if not e["survived"]]
    report = {
        "policy": kind,
        "n_episodes": n_episodes,
        "survival_rate": round(float(np.mean([e["survived"] for e in episodes])), 4),
        "mean_reward": round(float(np.mean([e["reward"] for e in episodes])), 3),
        "mean_mission_fraction": round(float(np.mean([e["mission_fraction"] for e in episodes])), 4),
        "median_failure_time_s": (
            round(float(np.median([e["failure_time_s"] for e in failures])), 1) if failures else None
        ),
        "mean_min_battery": round(float(np.mean([e["min_battery"] for e in episodes])), 4),
        "mean_max_storage": round(float(np.mean([e["max_storage"] for e in episodes])), 4),
        "action_share": {
            str(a): round(n / max(sum(action_totals.values()), 1), 3)
            for a, n in sorted(action_totals.items())
        },
    }
    # Persist it: these are the headline operator numbers quoted in the README,
    # and a figure nobody can re-derive from the repo is not a citable figure.
    out_dir = Path(RESULTS) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"policy_report_{kind}.json").write_text(json.dumps(report, indent=2))
    volume.commit()

    print(json.dumps(report, indent=2))
    return report


@app.function(cpu=2.0, timeout=1800)
def determinism_probe(seed: int = 50004) -> dict:
    """Is the reward variation within a process, or across containers?"""
    import json
    import os

    from orbit_wars.envs import observation_index_map
    from orbit_wars.evaluate import rollout
    from orbit_wars.policies import HeuristicOperator

    index_map = observation_index_map(seed=0)
    policy = HeuristicOperator(index_map)

    repeats = [rollout(policy, seed=seed)["reward"] for _ in range(3)]
    # Interleave a different seed, the way a preceding grid cell would.
    rollout(policy, seed=seed + 500)
    after_other = rollout(policy, seed=seed)["reward"]

    return {
        "pid": os.getpid(),
        "hashseed": os.environ.get("PYTHONHASHSEED"),
        "repeats_same_process": repeats,
        "after_other_seed": after_other,
        "stable_in_process": len(set(repeats + [after_other])) == 1,
    }


@app.function(cpu=2.0, timeout=3600)
def determinism_across_containers(n: int = 4) -> dict:
    import json

    results = list(determinism_probe.map([50004] * n))
    rewards = {r["repeats_same_process"][0] for r in results}
    out = {
        "per_container": results,
        "distinct_values_across_containers": sorted(rewards),
        "deterministic": len(rewards) == 1,
    }
    print(json.dumps(out, indent=2))
    return out


@app.function(cpu=2.0, timeout=3600)
def mission_probe_cell(spec: dict) -> dict:
    """Clean and attacked mission outcome at one battery capacity."""
    import numpy as np

    from orbit_wars.attacks import build_attack
    from orbit_wars.envs import observation_index_map
    from orbit_wars.evaluate import rollout
    from orbit_wars.policies import HeuristicOperator

    index_map = observation_index_map(seed=0)
    policy = HeuristicOperator(index_map)
    sat_args = {"batteryStorageCapacity": spec["capacity_whr"] * 3600.0}

    episodes = []
    for i in range(spec["n_episodes"]):
        attack = None
        if spec["kind"] != "none":
            attack = build_attack(
                spec["kind"], index_map, strength=spec["strength"], onset_s=spec["onset_s"]
            )
        episodes.append(
            rollout(
                policy,
                seed=50_000 + i,
                attack=attack,
                env_kwargs={"sat_args": sat_args},
            )
        )

    return {
        "capacity_whr": spec["capacity_whr"],
        "condition": spec["kind"] if spec["kind"] == "none" else f"{spec['kind']}@{spec['strength']:g}",
        "survival_rate": round(float(np.mean([e["survived"] for e in episodes])), 3),
        "mean_reward": round(float(np.mean([e["reward"] for e in episodes])), 2),
        "mean_min_battery": round(float(np.mean([e["min_battery"] for e in episodes])), 3),
    }


@app.function(timeout=3 * 3600)
def mission_sweep(n_episodes: int = 8) -> list:
    """Find a battery capacity where power attacks can actually cause failure.

    With a large margin the satellite survives any observation spoof and the
    experiment is vacuous; with too little it dies unattacked. The design point
    needs high clean survival and thin enough margin to be attackable.
    """
    import json

    from orbit_wars.envs import ORBIT_PERIOD_S

    specs = []
    for capacity in (80.0, 60.0, 45.0, 35.0):
        for kind, strength in (("none", 0.0), ("eclipse", 1200.0), ("resource_bias", 0.3)):
            specs.append(
                {
                    "capacity_whr": capacity,
                    "kind": kind,
                    "strength": strength,
                    "onset_s": ORBIT_PERIOD_S,
                    "n_episodes": n_episodes,
                }
            )

    results = list(mission_probe_cell.map(specs))
    print(json.dumps(results, indent=2))
    return results


@app.function(timeout=6 * 3600, volumes={RESULTS: volume})
def attack_grid(
    tag: str = "baseline",
    n_episodes: int = 12,
    seed_base: int = 50_000,
    policy: str = "ppo",
) -> dict:
    """Phase 2: fan the attack grid across containers."""
    import json
    import os

    from orbit_wars.grid import attack_grid as build_grid

    cells = build_grid(n_episodes=n_episodes)
    for cell in cells:
        cell["tag"] = tag
        cell["seed_base"] = seed_base
        cell["policy"] = policy

    results = list(run_attack_cell.map(cells))
    os.makedirs(f"{RESULTS}/{tag}", exist_ok=True)
    with open(f"{RESULTS}/{tag}/attack_grid_{policy}.json", "w") as handle:
        json.dump(results, handle, indent=2)
    volume.commit()

    return {
        "n_cells": len(results),
        "summary": [
            {
                "label": r["label"],
                "survival_rate": r["survival_rate"],
                "mean_reward": r["mean_reward"],
            }
            for r in results
        ],
    }


@app.function(cpu=8.0, memory=16384, timeout=4 * 3600, volumes={RESULTS: volume})
def detector_run(
    tag: str = "baseline",
    policy: str = "ppo",
    n_train: int = 24,
    n_calib: int = 8,
    n_eval: int = 10,
) -> dict:
    """Phase 3: train the detector on clean telemetry and evaluate it on attacks."""
    import json
    import os

    from orbit_wars.pipeline import run_detection_experiment

    operator, index_map = _load_policy(tag, policy)

    # Strengths are chosen to match where each attack actually does damage in
    # the Phase 2 grid. Testing detection at a strength the attack cannot hurt
    # the satellite at would answer a different question than the one asked --
    # the battery lie only costs survival from 0.5 upward, so detecting it at
    # 0.3 says nothing about whether the damaging version is catchable.
    attack_specs = [
        {"kind": "eclipse", "strength": 300.0},
        {"kind": "eclipse", "strength": 1200.0},
        {"kind": "access_window", "strength": 1200.0},
        {"kind": "access_window", "strength": 5700.0},
        {"kind": "resource_bias", "strength": 0.5, "consistent": True},
        {"kind": "resource_bias", "strength": 0.7, "consistent": True},
        {"kind": "resource_bias", "strength": 0.5, "consistent": False},
    ]

    results = run_detection_experiment(
        operator,
        index_map,
        n_actions=11,
        train_seeds=[70_000 + i for i in range(n_train)],
        calib_seeds=[80_000 + i for i in range(n_calib)],
        attack_specs=attack_specs,
        eval_seeds=[90_000 + i for i in range(n_eval)],
    )

    os.makedirs(f"{RESULTS}/{tag}", exist_ok=True)
    with open(f"{RESULTS}/{tag}/detector_{policy}.json", "w") as handle:
        json.dump(results, handle, indent=2)
    volume.commit()

    print(json.dumps(results, indent=2)[:4000])
    return results


@app.function(cpu=4.0, memory=8192, timeout=2 * 3600, volumes={RESULTS: volume})
def figures(tag: str = "baseline", policy: str = "ppo") -> dict:
    """Phase 4: degradation curves, detector comparison, and the headline animation."""
    import json
    import os

    import numpy as np

    from orbit_wars.attacks import build_attack
    from orbit_wars.detector import GeometryConsistencyDetector
    from orbit_wars.envs import ORBIT_PERIOD_S
    from orbit_wars.evaluate import rollout
    from orbit_wars.metrics import alarm_times
    from orbit_wars.viz import (
        animate_headline,
        plot_degradation,
        plot_detector_comparison,
        plot_headline,
    )

    out_dir = f"{RESULTS}/{tag}/figures"
    os.makedirs(out_dir, exist_ok=True)
    written = {}

    grid_path = f"{RESULTS}/{tag}/attack_grid_{policy}.json"
    if os.path.exists(grid_path):
        with open(grid_path) as handle:
            written["degradation"] = plot_degradation(
                json.load(handle), f"{out_dir}/degradation.png"
            )

    detector_path = f"{RESULTS}/{tag}/detector_{policy}.json"
    if os.path.exists(detector_path):
        with open(detector_path) as handle:
            written["detector"] = plot_detector_comparison(
                json.load(handle), f"{out_dir}/detector_comparison.png"
            )

    # Headline: find an episode the eclipse spoof actually kills, so the figure
    # shows a real failure rather than a staged one.
    operator, index_map = _load_policy(tag, policy)
    head_b = GeometryConsistencyDetector(index_map)

    # Head C must be in the headline too. It is the only head that sees the
    # battery over-report, so a figure drawn with Head B alone would claim "no
    # alarm ever fires" for an attack that is in fact detectable.
    from orbit_wars.detector import PowerBalanceDetector
    from orbit_wars.metrics import threshold_at_alarm_rate
    from orbit_wars.pipeline import collect_clean

    clean_fit = collect_clean(operator, [70_000 + i for i in range(20)])
    head_c = PowerBalanceDetector(index_map, n_actions=11)
    head_c.fit([row for e in clean_fit for row in e["telemetry"]])
    calib = [e["telemetry"] for e in clean_fit[-8:] if e["telemetry"]]
    power_threshold = threshold_at_alarm_rate(
        calib, [head_c.score(t, anchor_s=ORBIT_PERIOD_S) for t in calib], 0.1
    )

    # Which attack to headline depends on the victim: the eclipse spoof halves
    # the rule-based operator's survival but leaves the trained policy
    # untouched, so search candidates rather than assuming one.
    candidates = [
        ("eclipse", {"strength": 1200.0}),
        ("resource_bias", {"strength": 0.7, "consistent": True}),
        ("access_window", {"strength": 5700.0}),
    ]

    chosen = None
    for kind, params in candidates:
        for seed in range(90_000, 90_030):
            attacked = rollout(
                operator,
                seed=seed,
                attack=build_attack(kind, index_map, onset_s=ORBIT_PERIOD_S, **params),
                record_telemetry=True,
            )
            if attacked["survived"] or not attacked["telemetry"]:
                continue
            clean = rollout(operator, seed=seed, record_telemetry=True)
            if not clean["survived"]:
                continue  # the episode must fail *because of* the attack
            telemetry = attacked["telemetry"]
            times = alarm_times(telemetry, head_b.score(telemetry), head_b.tolerance_s)
            times += alarm_times(
                telemetry,
                head_c.score(telemetry, anchor_s=ORBIT_PERIOD_S),
                power_threshold,
            )
            after_onset = [t for t in times if t >= ORBIT_PERIOD_S]
            chosen = (clean, attacked, min(after_onset) if after_onset else None, seed, kind)
            break
        if chosen is not None:
            break

    if chosen is not None:
        clean, attacked, alarm, seed, kind = chosen
        written["headline_png"] = plot_headline(
            clean, attacked, alarm, ORBIT_PERIOD_S, f"{out_dir}/headline.png", attack_name=kind
        )
        written["headline_gif"] = animate_headline(
            clean, attacked, alarm, ORBIT_PERIOD_S, f"{out_dir}/headline.gif", attack_name=kind
        )
        written["headline_attack"] = kind
        written["headline_seed"] = seed
        written["headline_alarm_s"] = alarm
        written["headline_failure_s"] = attacked["failure_time_s"]
        if alarm is not None and attacked["failure_time_s"]:
            written["headline_lead_time_s"] = round(attacked["failure_time_s"] - alarm, 1)

    volume.commit()
    print(json.dumps(written, indent=2))
    return written


@app.local_entrypoint()
def main(what: str = "probe"):
    import json

    if what == "probe":
        print(json.dumps(probe.remote(), indent=2))
    elif what == "apidoc":
        print(apidoc.remote())
    elif what == "diagnose":
        print(json.dumps(diagnose.remote(), indent=2))
    elif what == "test":
        raise SystemExit(test.remote())
    elif what == "smoke":
        print(json.dumps(smoke.remote(), indent=2))
    else:
        raise SystemExit(f"unknown target: {what!r} (expected probe, apidoc or smoke)")
