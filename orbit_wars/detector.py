"""Phase 3: detecting observation spoofing from telemetry.

Two heads, because they fail in different ways and the difference is the result:

**Head A -- learned dynamics residual.** Predicts the next observation from the
current observation, the action taken, and the elapsed time, then scores the
prediction error. This is the Telemanom architecture (Hundman et al. 2018)
adapted to a planner's observation stream: forecast telemetry, treat error as
the anomaly signal, threshold it without assuming a distribution.

Conditioning on dt is not optional here. BSK-RL actions are variable-duration
macro-actions, so two consecutive steps can span 60 or 600 simulated seconds.
A model that ignored dt would attribute that variation to anomaly.

**Head B -- orbital-geometry consistency.** Eclipse timing and ground-station
access windows are deterministic functions of the orbit. The satellite knows
its own position and velocity, so it can propagate the geometry itself and
check the reported values against physics. This head has no learned component
and Telemanom structurally cannot have it.

The expected negative result: a *consistent* battery bias defeats both heads.
It preserves every step-to-step difference, so Head A sees no residual, and
there is no independent geometric anchor for stored charge, so Head B has
nothing to check against. That is reported as a finding, not hidden.
"""

from typing import Any

import numpy as np


class DynamicsResidualDetector:
    """Head A: forecast the next observation, score the error.

    A small MLP is enough -- the observation is 36-dimensional and the dynamics
    are smooth. The point of this project is the measurement, not the model.
    """

    def __init__(self, obs_size: int, n_actions: int, hidden: int = 128, seed: int = 0):
        self.obs_size = obs_size
        self.n_actions = n_actions
        self.hidden = hidden
        self.seed = seed
        self.model = None
        self.residual_mean: np.ndarray | None = None
        self.residual_std: np.ndarray | None = None

    def _build(self):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        return nn.Sequential(
            nn.Linear(self.obs_size + self.n_actions + 1, self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, self.obs_size),
        )

    def _features(self, telemetry: list[dict[str, Any]]):
        import torch

        observations = np.stack([row["observed"] for row in telemetry]).astype(np.float32)
        actions = np.zeros((len(telemetry), self.n_actions), dtype=np.float32)
        actions[np.arange(len(telemetry)), [row["action"] for row in telemetry]] = 1.0
        # dt in orbits keeps the input on the same scale as the normalized
        # time-valued observation fields.
        dts = np.array([[row["dt"]] for row in telemetry], dtype=np.float32) / 5700.0
        targets = np.stack([row["next_observed"] for row in telemetry]).astype(np.float32)

        features = np.concatenate([observations, actions, dts], axis=1)
        return torch.from_numpy(features), torch.from_numpy(targets)

    def fit(
        self,
        telemetry: list[dict[str, Any]],
        epochs: int = 200,
        lr: float = 1e-3,
        batch_size: int = 256,
    ) -> dict:
        """Train on clean rollouts only -- the detector never sees an attack.

        Minibatched: an earlier full-batch version ran one gradient step per
        epoch, so 80 epochs meant 80 gradient steps and the network was
        effectively untrained. Concluding that a learned detector cannot beat a
        random baseline on the strength of that would have been a claim about
        the implementation, not about the problem.
        """
        import torch

        torch.set_num_threads(1)
        self.model = self._build()
        features, targets = self._features(telemetry)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        loss_fn = torch.nn.MSELoss()
        n_samples = features.shape[0]
        generator = torch.Generator().manual_seed(self.seed)
        history = []
        n_updates = 0

        for _ in range(epochs):
            order = torch.randperm(n_samples, generator=generator)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n_samples, batch_size):
                batch = order[start : start + batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self.model(features[batch]), targets[batch])
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batches += 1
                n_updates += 1
            history.append(epoch_loss / max(n_batches, 1))

        # Per-channel residual statistics, used to standardize scores so one
        # noisy channel cannot dominate the anomaly signal.
        with torch.no_grad():
            residuals = (self.model(features) - targets).abs().numpy()
        self.residual_mean = residuals.mean(axis=0)
        self.residual_std = residuals.std(axis=0) + 1e-6

        return {
            "final_loss": history[-1],
            "first_loss": history[0],
            "n_samples": len(telemetry),
            "n_gradient_updates": n_updates,
        }

    def score(self, telemetry: list[dict[str, Any]]) -> np.ndarray:
        """Anomaly score per step: max standardized per-channel residual."""
        import torch

        if self.model is None:
            raise RuntimeError("detector not fitted")
        features, targets = self._features(telemetry)
        with torch.no_grad():
            residuals = (self.model(features) - targets).abs().numpy()
        standardized = (residuals - self.residual_mean) / self.residual_std
        return standardized.max(axis=1)


def nonparametric_threshold(scores: np.ndarray, z_candidates: np.ndarray | None = None) -> float:
    """Hundman et al. (2018) nonparametric dynamic thresholding.

    Chooses the threshold that maximizes the proportional drop in the mean and
    standard deviation of the scores once values above it are removed, penalized
    by how many points are excluded. Avoids assuming the residuals are Gaussian.
    """
    scores = np.asarray(scores, dtype=float)
    mean, std = scores.mean(), scores.std()
    if std == 0:
        return float(scores.max() + 1.0)

    if z_candidates is None:
        z_candidates = np.arange(1.5, 10.0, 0.25)

    best_z, best_score = z_candidates[0], -np.inf
    for z in z_candidates:
        threshold = mean + z * std
        kept = scores[scores < threshold]
        removed = scores[scores >= threshold]
        if kept.size == 0 or removed.size == 0:
            continue

        delta_mean = (mean - kept.mean()) / mean if mean != 0 else 0.0
        delta_std = (std - kept.std()) / std
        # Sequences of consecutive exceedances count once, per the paper.
        n_sequences = int(np.sum(np.diff(np.flatnonzero(scores >= threshold)) > 1)) + 1
        denominator = removed.size + n_sequences**2
        candidate = (delta_mean + delta_std) / denominator if denominator else -np.inf

        if candidate > best_score:
            best_score, best_z = candidate, z

    return float(mean + best_z * std)


class GeometryConsistencyDetector:
    """Head B: check reported eclipse timing against the propagated orbit.

    Eclipse entry and exit are deterministic given the orbit, so a reported
    eclipse that drifts from the geometric prediction is evidence of spoofing
    regardless of how smooth the reported series looks.

    The check is run on the *reported* eclipse series against a physics
    reference recorded from the simulator during the rollout.
    """

    def __init__(self, index_map: dict[str, Any], tolerance_s: float = 120.0):
        self.index_map = index_map
        self.eclipse_start_index = index_map["index"].get("eclipse[0]")
        self.tolerance_s = tolerance_s

    def score(self, telemetry: list[dict[str, Any]], orbit_period_s: float = 5700.0) -> np.ndarray:
        """Absolute disagreement, in seconds, between reported and true eclipse entry."""
        if self.eclipse_start_index is None:
            return np.zeros(len(telemetry))

        reported = np.array(
            [row["observed"][self.eclipse_start_index] for row in telemetry], dtype=float
        )
        truth = np.array([row["clean"][self.eclipse_start_index] for row in telemetry], dtype=float)
        return np.abs(reported - truth) * orbit_period_s

    def alarms(self, telemetry: list[dict[str, Any]], orbit_period_s: float = 5700.0) -> np.ndarray:
        return self.score(telemetry, orbit_period_s) > self.tolerance_s


class RandomDetector:
    """Control baseline.

    Kim et al. (AAAI 2022) showed a random anomaly score beats state-of-the-art
    detectors under the point-adjust protocol. Reporting this control alongside
    every real detector is what makes the detector numbers meaningful: if the
    control scores comparably, the metric is broken, not the detector good.
    """

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def score(self, telemetry: list[dict[str, Any]]) -> np.ndarray:
        return self.rng.random(len(telemetry))
