"""The one-picture summary of the project.

The other figures each answer a sub-question -- how much damage did attack X do,
how often did alarm Y fire. The actual finding is structural: each attack is
caught by exactly one alarm, and that alarm is blind to the other two. That is a
grid, so it wants a grid, not bars.

Read it as: every row needs a different column. There is no single alarm that
covers the table, which is the whole argument for building three.

Numbers come straight from results/ppo/detector.json (30 missions per attack,
all alarms held to the same false-alarm budget) and the paired damage figures in
results/ppo/attack_grid.json.
"""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FAST = "#1b998b"
SLOW = "#f0a202"
BLIND = "#ebe9e6"
TEXT_DARK = "#2b2b2b"


def plot_summary_matrix(rows: list[dict[str, Any]], out_path: str) -> str:
    """Attacks down the side, alarms across the top.

    Args:
        rows: one dict per attack with ``attack``, ``damage`` (short string),
            and ``cells``: a list of ``(rate, latency_text)`` per alarm, where
            rate is 0-1 and latency_text is None when the alarm never fires.
    """
    alarms = ["Geometry\nalarm", "Pattern\nalarm (AI)", "Power\nalarm"]
    n_rows, n_cols = len(rows), len(alarms)

    fig, ax = plt.subplots(figsize=(10.5, 4.9))

    for r, row in enumerate(rows):
        y = n_rows - 1 - r
        for c, (rate, latency) in enumerate(row["cells"]):
            if rate < 0.5:
                face, label, colour = BLIND, "can't see it", "#9a9a9a"
            else:
                fast = latency is not None and "min" in latency
                face = FAST if fast else SLOW
                label = f"{100 * rate:.0f}%\n{latency}"
                colour = "white"

            ax.add_patch(
                Rectangle((c, y), 0.94, 0.86, facecolor=face, edgecolor="white", linewidth=2)
            )
            ax.text(
                c + 0.47,
                y + 0.43,
                label,
                ha="center",
                va="center",
                fontsize=11 if rate >= 0.5 else 9.5,
                color=colour,
                weight="bold" if rate >= 0.5 else "normal",
                linespacing=1.5,
            )

        ax.text(-0.18, y + 0.52, row["attack"], ha="right", va="center", fontsize=11.5,
                weight="bold", color=TEXT_DARK)
        ax.text(-0.18, y + 0.24, row["damage"], ha="right", va="center", fontsize=9.5,
                color="#7a7a7a", style="italic")

    for c, alarm in enumerate(alarms):
        ax.text(c + 0.47, n_rows + 0.06, alarm, ha="center", va="bottom",
                fontsize=11, weight="bold", color=TEXT_DARK, linespacing=1.4)

    ax.set_xlim(-3.5, n_cols + 0.1)
    ax.set_ylim(-0.55, n_rows + 0.75)
    ax.axis("off")
    ax.text(
        -3.45,
        -0.42,
        "Each attack needs a different alarm. Every alarm is blind to the other two attacks.\n"
        "30 missions per attack; all alarms held to the same false-alarm rate (0.1/hour).",
        fontsize=9.5,
        color="#6a6a6a",
        va="bottom",
        linespacing=1.6,
    )

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    return out_path


def build_from_results(detector_json: str, out_path: str) -> str:
    """Pull the three headline attacks out of a detector result file."""
    import json

    data = json.loads(Path(detector_json).read_text())

    wanted = [
        ("eclipse", 1200.0, None, "Fake eclipse", "does no damage"),
        ("access_window", 5700.0, None, "Hide ground stations", "loses 59% of photos"),
        ("resource_bias", 0.7, True, "Overstate battery", "17% of missions fail"),
    ]

    def latency_text(seconds):
        if seconds is None:
            return None
        return f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} hr"

    rows = []
    for kind, strength, consistent, name, damage in wanted:
        match = next(
            a
            for a in data["attacks"]
            if a["spec"]["kind"] == kind
            and a["spec"]["strength"] == strength
            and a["spec"].get("consistent") == consistent
        )
        cells = []
        for alarm in ("geometry", "dynamics_residual", "power_balance"):
            metric = match["detectors"][alarm]
            cells.append((metric["detection_rate"], latency_text(metric["median_latency_s"])))
        rows.append({"attack": name, "damage": damage, "cells": cells})

    return plot_summary_matrix(rows, out_path)
