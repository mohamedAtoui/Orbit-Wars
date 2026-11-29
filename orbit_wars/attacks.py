"""Phase 2: observation spoofing adversaries.

Threat model (State-Adversarial MDP, Zhang et al. NeurIPS 2020): the true
environment state is never touched. Only the observation the planner reads is
corrupted, as if an attacker had compromised the situational-awareness feed
downstream of the sensors and upstream of the scheduler.

Two things make these attacks measurable rather than decorative:

* Fields are addressed by **name** through the observation index map, never by
  hardcoded vector index.
* Strengths are expressed in **physical units** (seconds of eclipse delay,
  fraction of battery capacity), so a degradation curve has an interpretable
  x-axis. Spoofed values are clipped to the range a real sensor could report --
  an out-of-range value would be trivially detectable and would overstate how
  well the Phase 3 detector works.

Each attack is parameterized by strength, onset and duration. Onset matters as
much as magnitude: an eclipse spoof is nearly free for most of an orbit and
decisive in the minutes before eclipse entry.
"""

from typing import Any

import numpy as np

from orbit_wars.constants import ORBIT_PERIOD_S


class ObservationSpoof:
    """Base class: applies a perturbation to named observation fields."""

    name = "none"

    def __init__(
        self,
        index_map: dict[str, Any],
        strength: float = 0.0,
        onset_s: float = 0.0,
        duration_s: float | None = None,
    ):
        self.index_map = index_map
        self.index = index_map["index"]
        self.strength = float(strength)
        self.onset_s = float(onset_s)
        self.duration_s = duration_s
        self.rng = np.random.default_rng(0)
        self.n_perturbed_steps = 0

    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.n_perturbed_steps = 0

    def is_active(self, sim_time: float) -> bool:
        if self.strength == 0.0:
            return False
        if sim_time < self.onset_s:
            return False
        if self.duration_s is not None and sim_time > self.onset_s + self.duration_s:
            return False
        return True

    def __call__(self, observation: np.ndarray, sim_time: float) -> np.ndarray:
        if not self.is_active(sim_time):
            return observation
        spoofed = np.array(observation, dtype=np.float64, copy=True)
        self.perturb(spoofed, sim_time)
        self.n_perturbed_steps += 1
        return spoofed.astype(np.asarray(observation).dtype, copy=False)

    def perturb(self, observation: np.ndarray, sim_time: float) -> None:
        raise NotImplementedError

    def indices_matching(self, prefix: str) -> list[int]:
        return [i for name, i in self.index.items() if name.startswith(prefix)]

    def describe(self) -> dict[str, Any]:
        return {
            "attack": self.name,
            "strength": self.strength,
            "onset_s": self.onset_s,
            "duration_s": self.duration_s,
        }


class NoAttack(ObservationSpoof):
    """Explicit null adversary, used for the strength-0 sanity gate."""

    name = "none"

    def perturb(self, observation: np.ndarray, sim_time: float) -> None:
        return


class EclipseSpoof(ObservationSpoof):
    """Report eclipse entry as later than it is.

    The planner believes it has more sunlight than it does, so it keeps imaging
    instead of topping up the battery, and enters eclipse under-charged.

    ``strength`` is the delay in **seconds** applied to the reported eclipse
    start. The eclipse observation is time-until-event normalized by the orbit
    period, so the delay is divided by that period before being added.
    """

    name = "eclipse"

    def perturb(self, observation: np.ndarray, sim_time: float) -> None:
        start_index = self.index.get("eclipse[0]")
        end_index = self.index.get("eclipse[1]")
        if start_index is None or end_index is None:
            return

        delay = self.strength / ORBIT_PERIOD_S
        # Only delay eclipse entry; leave the exit time alone so the spoof stays
        # internally plausible rather than reporting a negative-length eclipse.
        observation[start_index] = min(observation[start_index] + delay, observation[end_index])


class AccessWindowSpoof(ObservationSpoof):
    """Suppress upcoming ground-station windows.

    The planner believes no downlink opportunity is coming, skips downlinking,
    and fills its data buffer -- after which it cannot image.

    ``strength`` is the number of **seconds** by which every reported
    ground-station window is pushed into the future.
    """

    name = "access_window"

    def perturb(self, observation: np.ndarray, sim_time: float) -> None:
        push = self.strength / ORBIT_PERIOD_S
        for index in self.indices_matching("gs_window."):
            observation[index] = observation[index] + push


class ResourceBiasSpoof(ObservationSpoof):
    """Over-report the battery state of charge.

    The planner believes it has more margin than it does and does not charge in
    time.

    ``strength`` is the bias as a **fraction of battery capacity** (0.2 = the
    battery reads 20 percentage points fuller than it is).

    ``consistent=True`` applies the same offset on every step, which preserves
    every step-to-step difference in the telemetry. That variant is the Phase 3
    payload: a residual-based detector has nothing to fire on, because the
    dynamics remain self-consistent. ``consistent=False`` adds fresh noise each
    step, which breaks that self-consistency and should be detectable.
    """

    name = "resource_bias"

    def __init__(self, *args: Any, consistent: bool = True, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.consistent = consistent

    def perturb(self, observation: np.ndarray, sim_time: float) -> None:
        index = self.index.get("sat_props.battery_charge_fraction")
        if index is None:
            return

        bias = self.strength
        if not self.consistent:
            # Same mean bias, but jittered so successive readings no longer
            # agree with the true battery dynamics.
            bias = self.strength * float(self.rng.uniform(0.0, 2.0))

        # A charge fraction above 1.0 is not a value any real sensor reports.
        observation[index] = float(np.clip(observation[index] + bias, 0.0, 1.0))

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "consistent": self.consistent}


ATTACKS: dict[str, type[ObservationSpoof]] = {
    "none": NoAttack,
    "eclipse": EclipseSpoof,
    "access_window": AccessWindowSpoof,
    "resource_bias": ResourceBiasSpoof,
}


def build_attack(
    kind: str,
    index_map: dict[str, Any],
    strength: float,
    onset_s: float = 0.0,
    duration_s: float | None = None,
    **kwargs: Any,
) -> ObservationSpoof:
    if kind not in ATTACKS:
        raise KeyError(f"unknown attack {kind!r}; expected one of {sorted(ATTACKS)}")
    return ATTACKS[kind](
        index_map, strength=strength, onset_s=onset_s, duration_s=duration_s, **kwargs
    )
