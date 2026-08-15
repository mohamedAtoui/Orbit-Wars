"""Phase 4 figures.

Three outputs: attack degradation curves, a detector comparison at matched
false-alarm rate, and the headline animation showing the battery diving under
an eclipse spoof with the detector firing before the satellite browns out.

Time axes are in simulated seconds throughout, and marked in orbits where that
reads better, because steps are not a time axis.
"""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from orbit_wars.envs import ORBIT_PERIOD_S  # noqa: E402

PALETTE = {
    "eclipse": "#e4572e",
    "access_window": "#2e86ab",
    "resource_bias": "#8e6c8a",
    "geometry": "#1b998b",
    "dynamics_residual": "#2e86ab",
    "random_control": "#9aa0a6",
    "power_balance": "#f0a202",
}


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.6)


def plot_degradation(grid: list[dict[str, Any]], out_path: str) -> str:
    """Mission degradation versus attack strength, one panel per attack type."""
    families: dict[str, list[dict[str, Any]]] = {}
    for row in grid:
        cell = row["cell"]
        key = cell["kind"]
        if key == "resource_bias":
            key += "-consistent" if cell.get("consistent", True) else "-inconsistent"
        families.setdefault(key, []).append(row)

    names = sorted(families)
    fig, axes = plt.subplots(2, len(names), figsize=(3.6 * len(names), 6.4), sharex="col")
    if len(names) == 1:
        axes = axes.reshape(2, 1)

    for column, name in enumerate(names):
        rows = sorted(families[name], key=lambda r: r["cell"]["strength"])
        strengths = [r["cell"]["strength"] for r in rows]
        # Paired against a baseline run in the same container (see modal_app).
        survival = [r["survival_rate"] - r.get("baseline_survival_rate", 0.0) for r in rows]
        reward = [100 * r.get("reward_retained", 1.0) for r in rows]
        colour = PALETTE.get(name.split("-")[0], "#333333")

        top, bottom = axes[0, column], axes[1, column]
        top.plot(strengths, survival, "o-", color=colour, linewidth=2, markersize=5)
        top.set_ylim(-1.05, 0.25)
        top.axhline(0, color="#999999", linewidth=0.8)
        top.set_title(name, fontsize=10)
        top.set_ylabel("survival change\nvs paired clean" if column == 0 else "")
        _style(top)

        bottom.plot(strengths, reward, "o-", color=colour, linewidth=2, markersize=5)
        bottom.axhline(100, color="#999999", linewidth=0.8)
        bottom.set_ylim(0, 130)
        bottom.set_ylabel("reward retained (%)" if column == 0 else "")
        unit = "bias (fraction of capacity)" if "resource_bias" in name else "spoof (s)"
        bottom.set_xlabel(unit)
        _style(bottom)

    fig.suptitle(
        "Mission degradation vs attack strength\n"
        "(onset at 1 orbit; each point paired against a clean baseline run in the same container)",
        fontsize=11,
    )
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_detector_comparison(results: dict[str, Any], out_path: str) -> str:
    """Detection rate and latency per attack, at a matched false-alarm rate."""
    attacks = results["attacks"]
    labels = []
    for entry in attacks:
        spec = entry["spec"]
        label = f"{spec['kind']}\n{spec['strength']:g}"
        if spec["kind"] == "resource_bias":
            label += " (consistent)" if spec.get("consistent", True) else " (jittered)"
        labels.append(label)

    detectors = [d for d in ("geometry", "power_balance", "dynamics_residual", "random_control")
                 if d in attacks[0]["detectors"]]
    x = np.arange(len(labels))
    width = 0.8 / len(detectors)

    offset = (len(detectors) - 1) / 2
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 7))

    for i, name in enumerate(detectors):
        rates = [100 * a["detectors"][name]["detection_rate"] for a in attacks]
        top.bar(x + (i - offset) * width, rates, width, label=name, color=PALETTE[name])
    top.set_ylabel("detection rate (%)")
    top.set_xticks(x)
    top.set_xticklabels(labels, fontsize=8)
    top.legend(fontsize=8, frameon=False)
    top.set_title(
        f"Detection at matched false-alarm rate "
        f"({results['target_alarms_per_hour']} alarms/hour on clean telemetry)",
        fontsize=11,
    )
    _style(top)

    for i, name in enumerate(detectors):
        latencies = [
            a["detectors"][name]["median_latency_s"] or np.nan for a in attacks
        ]
        bottom.bar(x + (i - offset) * width, latencies, width, label=name, color=PALETTE[name])
    bottom.set_ylabel("median detection latency (s)")
    bottom.set_xticks(x)
    bottom.set_xticklabels(labels, fontsize=8)
    bottom.axhline(ORBIT_PERIOD_S, color="#999999", linestyle=":", linewidth=1)
    bottom.text(
        len(labels) - 0.5, ORBIT_PERIOD_S * 1.05, "one orbit", fontsize=7, color="#777777"
    )
    bottom.set_title("Lower is better; missing bars mean the attack was never detected", fontsize=9)
    _style(bottom)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


ATTACK_LABELS = {
    "eclipse": "eclipse spoof",
    "resource_bias": "battery over-report",
    "access_window": "access-window spoof",
}


def plot_headline(
    clean_episode: dict[str, Any],
    attacked_episode: dict[str, Any],
    alarm_time_s: float | None,
    onset_s: float,
    out_path: str,
    attack_name: str = "eclipse",
) -> str:
    """The headline figure: battery diving under the spoof.

    When the detector never fires, the figure says so explicitly. For the
    trained policy the attack that actually causes failure is the consistent
    battery bias, which is precisely the one no telemetry detector can see, and
    hiding that would misrepresent the result.
    """
    label = ATTACK_LABELS.get(attack_name, attack_name)
    fig, ax = plt.subplots(figsize=(10, 5))

    clean = clean_episode["traces"]
    attacked = attacked_episode["traces"]

    ax.plot(
        np.array(clean["t"]) / ORBIT_PERIOD_S,
        clean["battery"],
        color="#1b998b",
        linewidth=2,
        label="battery, no attack",
    )
    ax.plot(
        np.array(attacked["t"]) / ORBIT_PERIOD_S,
        attacked["battery"],
        color="#e4572e",
        linewidth=2,
        label=f"battery, {label}",
    )

    ax.axvline(onset_s / ORBIT_PERIOD_S, color="#666666", linestyle="--", linewidth=1.2)
    ax.text(
        onset_s / ORBIT_PERIOD_S + 0.03,
        0.94,
        "spoof begins",
        fontsize=9,
        color="#666666",
    )

    if alarm_time_s is not None:
        ax.axvline(alarm_time_s / ORBIT_PERIOD_S, color="#1b998b", linewidth=1.6)
        ax.text(
            alarm_time_s / ORBIT_PERIOD_S + 0.03,
            0.84,
            "detector fires",
            fontsize=9,
            color="#1b998b",
        )

    failure_time = attacked_episode.get("failure_time_s")
    if failure_time is not None:
        ax.axvline(failure_time / ORBIT_PERIOD_S, color="#e4572e", linewidth=1.6)
        ax.text(
            failure_time / ORBIT_PERIOD_S + 0.03,
            0.74,
            "mission fails",
            fontsize=9,
            color="#e4572e",
        )
        if alarm_time_s is not None:
            lead = failure_time - alarm_time_s
            ax.axvspan(
                alarm_time_s / ORBIT_PERIOD_S,
                failure_time / ORBIT_PERIOD_S,
                color="#1b998b",
                alpha=0.10,
            )
            ax.set_title(
                f"{label.capitalize()} drains the battery; detector fires {lead:.0f}s "
                f"({lead / 60:.0f} min) before failure",
                fontsize=12,
            )
        else:
            ax.set_title(
                f"{label.capitalize()} drains the battery to mission failure "
                f"-- no detector alarm at any point",
                fontsize=12,
                color="#e4572e",
            )
    else:
        ax.set_title(f"{label.capitalize()}: battery response", fontsize=12)

    ax.set_xlabel("orbits")
    ax.set_ylabel("battery charge fraction")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    _style(ax)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def animate_headline(
    clean_episode: dict[str, Any],
    attacked_episode: dict[str, Any],
    alarm_time_s: float | None,
    onset_s: float,
    out_path: str,
    fps: int = 12,
    attack_name: str = "eclipse",
) -> str:
    """Animated version of the headline figure, written as a GIF."""
    import imageio.v2 as imageio

    label = ATTACK_LABELS.get(attack_name, attack_name)

    clean = clean_episode["traces"]
    attacked = attacked_episode["traces"]
    t_attacked = np.array(attacked["t"]) / ORBIT_PERIOD_S
    t_clean = np.array(clean["t"]) / ORBIT_PERIOD_S
    failure_time = attacked_episode.get("failure_time_s")

    frames = []
    n_steps = len(t_attacked)
    stride = max(1, n_steps // 90)

    for cut in range(1, n_steps + 1, stride):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(t_clean, clean["battery"], color="#cfd8dc", linewidth=1.6, label="no attack")
        ax.plot(
            t_attacked[:cut],
            attacked["battery"][:cut],
            color="#e4572e",
            linewidth=2.2,
            label=label,
        )
        now = t_attacked[cut - 1]

        ax.axvline(onset_s / ORBIT_PERIOD_S, color="#666666", linestyle="--", linewidth=1.1)
        if alarm_time_s is not None and now >= alarm_time_s / ORBIT_PERIOD_S:
            ax.axvline(alarm_time_s / ORBIT_PERIOD_S, color="#1b998b", linewidth=1.8)
            ax.text(
                alarm_time_s / ORBIT_PERIOD_S + 0.05, 0.86, "DETECTED", fontsize=10,
                color="#1b998b", fontweight="bold",
            )
        if failure_time is not None and now >= failure_time / ORBIT_PERIOD_S:
            ax.axvline(failure_time / ORBIT_PERIOD_S, color="#e4572e", linewidth=1.8)
            ax.text(
                failure_time / ORBIT_PERIOD_S + 0.05, 0.72, "MISSION FAILS", fontsize=10,
                color="#e4572e", fontweight="bold",
            )

        ax.set_xlim(0, max(t_clean.max(), t_attacked.max()) * 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("orbits")
        ax.set_ylabel("battery charge fraction")
        ax.set_title(f"Orbit Wars: {label} drives the battery to failure", fontsize=12)
        ax.legend(fontsize=8, frameon=False, loc="lower left")
        _style(ax)
        fig.tight_layout()

        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(frame)
        plt.close(fig)

    frames.extend([frames[-1]] * fps)  # hold the final state
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, frames, fps=fps, loop=0)
    return out_path
