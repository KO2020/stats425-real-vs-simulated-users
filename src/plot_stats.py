"""Report figures explaining the two tests behind the main result.

  results/charts/bootstrap_gap.png   distribution of the simulator-minus-real leave-rate gap
                                     over 10,000 bootstrap resamples of the 300 moments
  results/charts/mcnemar.png         paired 2x2 table (sample 0) and the 56 vs 0 discordant pairs

Same data and method as src/compare.py (full_goal condition). The bootstrap here
draws its own resamples (seed 425), so its percentiles can differ from
results/compare.json in the first decimal; labels use compare.json's numbers.

Usage:
    python src/plot_stats.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from compare import N_BOOT, SEED, load, rates  # noqa: E402

OUT = Path("results/charts")
RES = json.loads(Path("results/compare.json").read_text())
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
REAL, SIM = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def bootstrap_fig(ms, sim) -> None:
    rng = random.Random(SEED)
    diffs = []
    for _ in range(N_BOOT):
        b = [ms[rng.randrange(len(ms))] for _ in range(len(ms))]
        r, s = rates(b, sim)
        diffs.append(100 * (s - r))
    row = RES["conditions"]["full_goal"]["all"]
    lo, hi = row["diff_ci95_pp"]

    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=220)
    ax.axvspan(lo, hi, color=SIM, alpha=0.10, lw=0, zorder=0)
    ax.hist(diffs, bins=[x * 0.5 for x in range(-60, 3)], color=SIM, edgecolor=SURFACE, linewidth=0.6, zorder=2)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)  # headroom for the "observed" label
    ax.axvline(0, color=INK2, ls=(0, (4, 4)), lw=1.2)
    ax.text(-0.4, ax.get_ylim()[1] * 0.93, "0 = no difference", ha="right", va="top", fontsize=10, color=INK2)
    ax.text(hi + 0.6, ax.get_ylim()[1] * 0.72, f"middle 95%\n{lo:.1f} to {hi:.1f} points", ha="left", va="top",
            fontsize=10, color=INK)
    ax.axvline(row["diff_pp"], color=INK, lw=1.2)
    ax.text(row["diff_pp"] + 0.3, ax.get_ylim()[1] * 0.98, f"observed {row['diff_pp']:+.1f}", fontsize=10,
            color=INK, va="top")
    ax.set_xlim(-30, 2)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Simulator leave rate minus real leave rate (percentage points)")
    fig.text(0.015, 0.97, "Bootstrap: the gap across 10,000 resamples of the 300 conversations", fontsize=12.5,
             fontweight="bold", ha="left", va="top")
    fig.text(0.015, 0.89, f"Each resample redraws 300 conversations with replacement and recomputes both rates. "
             f"Closest to zero: {max(diffs):+.1f}.", fontsize=9.5, color=INK2, ha="left", va="top")
    fig.subplots_adjust(left=0.03, right=0.98, top=0.78, bottom=0.17)
    fig.savefig(OUT / "bootstrap_gap.png")
    plt.close(fig)


def mcnemar_fig(ms, sim) -> None:
    s0 = {m["moment_id"]: bool(sim[m["moment_id"]].get(0, False)) for m in ms}
    both = sum(m["left"] and s0[m["moment_id"]] for m in ms)
    real_only = sum(m["left"] and not s0[m["moment_id"]] for m in ms)
    sim_only = sum((not m["left"]) and s0[m["moment_id"]] for m in ms)
    neither = sum((not m["left"]) and not s0[m["moment_id"]] for m in ms)
    p = RES["conditions"]["full_goal"]["all"]["mcnemar"]["p"]

    fig = plt.figure(figsize=(7.5, 3.3), dpi=220)
    # left: 2x2 table
    ax = fig.add_axes([0.02, 0.06, 0.48, 0.72])
    ax.set_xlim(0, 3); ax.set_ylim(0, 3); ax.axis("off")
    cells = {(1, 1): (neither, "agree", "#efeee9", INK), (2, 1): (sim_only, "disagree", SURFACE, INK),
             (1, 0): (real_only, "disagree", REAL, "#ffffff"), (2, 0): (both, "agree", "#efeee9", INK)}
    for (cx, cy), (n, lab, fc, tc) in cells.items():
        ax.add_patch(matplotlib.patches.FancyBboxPatch((cx + 0.04, cy + 0.06), 0.92, 0.88,
                     boxstyle="round,pad=0,rounding_size=0.08", fc=fc,
                     ec=SIM if fc == SURFACE else "none", ls=(0, (3, 2)), lw=1.2))
        ax.text(cx + 0.5, cy + 0.58, str(n), ha="center", va="center", fontsize=16, fontweight="bold", color=tc)
        ax.text(cx + 0.5, cy + 0.27, lab, ha="center", va="center", fontsize=9, color=tc if tc != INK else MUTED)
    ax.text(1.5, 2.1, "Sim stayed", ha="center", fontsize=9.5, color=INK2)
    ax.text(2.5, 2.1, "Sim left", ha="center", fontsize=9.5, color=INK2)
    ax.text(0.95, 1.5, "Real\nstayed", ha="right", va="center", fontsize=9.5, color=INK2)
    ax.text(0.95, 0.5, "Real\nleft", ha="right", va="center", fontsize=9.5, color=INK2)

    # right: discordant pairs vs coin flip
    bx = fig.add_axes([0.6, 0.17, 0.36, 0.6])
    disc = real_only + sim_only
    bx.bar([0, 1], [real_only, sim_only], width=0.6, color=[REAL, SIM])
    bx.axhline(disc / 2, color=INK2, ls=(0, (4, 4)), lw=1.1)
    bx.text(1.45, disc / 2 + 1.2, f"no difference: ~{disc / 2:.0f} each", ha="right", fontsize=9, color=INK2)
    bx.text(0, real_only - 4, str(real_only), ha="center", va="top", color="#ffffff", fontsize=13, fontweight="bold")
    bx.text(1, sim_only + 1, str(sim_only), ha="center", va="bottom", fontsize=13, fontweight="bold")
    bx.set_xticks([0, 1], ["person left,\nsim stayed", "sim left,\nperson stayed"], fontsize=9)
    bx.set_yticks([])
    bx.set_xlim(-0.55, 1.55)
    for s in ("top", "right", "left"):
        bx.spines[s].set_visible(False)
    bx.tick_params(length=0)

    fig.text(0.015, 0.97, "McNemar: only the disagreements count, and all of them go one way", fontsize=12.5,
             fontweight="bold", ha="left", va="top")
    fig.text(0.015, 0.89, f"300 conversations, one simulator run each (sample 0). {real_only} heads in {disc} fair "
             f"coin flips: exact p = {p:.1g}.", fontsize=9.5, color=INK2, ha="left", va="top")
    fig.savefig(OUT / "mcnemar.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    moments, sims = load()
    bootstrap_fig(moments, sims["full_goal"])
    mcnemar_fig(moments, sims["full_goal"])
    print("saved results/charts/bootstrap_gap.png, results/charts/mcnemar.png")
