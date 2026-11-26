"""Charts for the talk/report from results/compare.json.

  results/charts/leave_rate_headline.png   real vs simulator (both goal conditions), 95% CIs
  results/charts/leave_rate_by_task.png    real vs simulator (full_goal) by task type

Colors: reference palette slots 1-2 (blue = real users, orange = simulator),
pre-validated for CVD separation as an adjacent pair. Text in ink tokens, not
series colors. Static PNGs for slides, so values are direct-labeled.

Usage:
    python src/plot_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = json.loads(Path("results/compare.json").read_text())
OUT = Path("results/charts")
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
REAL, SIM = "#2a78d6", "#eb6834"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 12, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def style(ax, xmax):
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def headline() -> None:
    real = RES["real"]
    full = RES["conditions"]["full_goal"]["all"]
    mini = RES["conditions"]["minimal_goal"]["all"]
    rows = [
        ("Real WildChat users", real["leave_rate"], real["ci95"], REAL),
        ("Simulator · full goal", full["sim"], full["sim_ci95"], SIM),
        ("Simulator · first message only", mini["sim"], mini["sim_ci95"], SIM),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=200)
    y = list(range(len(rows)))[::-1]
    for yi, (label, v, ci, color) in zip(y, rows):
        ax.barh(yi, v, height=0.52, color=color, zorder=2)
        ax.plot(ci, [yi, yi], color=INK, linewidth=1.5, zorder=3, solid_capstyle="butt")
        for c in ci:
            ax.plot([c, c], [yi - 0.09, yi + 0.09], color=INK, linewidth=1.5, zorder=3)
        ax.text(ci[1] + 0.006, yi, pct(v), va="center", ha="left", fontsize=13, fontweight="bold", color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=12.5, color=INK)
    style(ax, 0.30)
    ax.set_xlabel("Share of clarifying questions after which the user left (no reply)", fontsize=11)
    fig.text(0.015, 0.95, "Real users leave after 1 in 5 clarifying questions. CollabLLM's simulator almost never does.",
             fontsize=14.5, fontweight="bold", color=INK, ha="left", va="top")
    gap = RES["conditions"]["full_goal"]["all"]
    fig.text(0.015, 0.875,
             f"Same 300 WildChat moments (writing, coding, math; assistant asked for a missing detail). "
             f"Simulator: gpt-4o, CollabLLM prompt, 3 samples each.\n"
             f"Gap {gap['diff_pp']:+.1f} points (95% CI {gap['diff_ci95_pp'][0]:+.1f} to {gap['diff_ci95_pp'][1]:+.1f}). "
             f"Whiskers: 95% bootstrap CIs over moments.",
             fontsize=10.5, color=INK2, ha="left", va="top", linespacing=1.4)
    fig.subplots_adjust(left=0.25, right=0.97, top=0.72, bottom=0.17)
    fig.savefig(OUT / "leave_rate_headline.png")
    plt.close(fig)


def by_task() -> None:
    full = RES["conditions"]["full_goal"]
    tasks = [t for t in ("writing", "coding", "math") if t in full]
    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=200)
    h = 0.34
    ys = list(range(len(tasks)))[::-1]
    for yi, t in zip(ys, tasks):
        row = full[t]
        for off, v, color in ((h / 2 + 0.02, row["real"], REAL), (-h / 2 - 0.02, row["sim"], SIM)):
            ax.barh(yi + off, v, height=h, color=color, zorder=2)
            ax.text(v + 0.006, yi + off, pct(v), va="center", ha="left", fontsize=11.5, color=INK)
    ax.set_yticks(ys, [f"{t.capitalize()}  (n={full[t]['n']})" for t in tasks], fontsize=12.5, color=INK)
    style(ax, 0.30)
    ax.set_xlabel("Share of clarifying questions after which the user left (no reply)", fontsize=11)
    ax.legend(handles=[matplotlib.patches.Patch(color=REAL, label="Real users"),
                       matplotlib.patches.Patch(color=SIM, label="Simulator (full goal)")],
              loc="lower right", frameon=False, fontsize=11)
    fig.text(0.015, 0.95, "The gap holds in every task type", fontsize=14.5, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.015, 0.88, "Math has only 19 moments, so its interval is wide. The simulator never left a coding moment.",
             fontsize=10.5, color=INK2, ha="left", va="top")
    fig.subplots_adjust(left=0.2, right=0.97, top=0.8, bottom=0.15)
    fig.savefig(OUT / "leave_rate_by_task.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    headline()
    by_task()
    print("saved", *sorted(p.name for p in OUT.glob("*.png")))
