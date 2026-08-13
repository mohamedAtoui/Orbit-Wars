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
