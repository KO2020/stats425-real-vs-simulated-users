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
REAL, SIM, MIX = "#2a78d6", "#eb6834", "#5f9b7e"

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


def calibration_headline() -> None:
    cal = json.loads(Path("results/calibration.json").read_text())
    ho, orig = cal["heldout"], cal["heldout_original"]
    rows = [
        ("Real users (held-out)",        ho["real_rate"],   ho["real_ci95"],   REAL),
        ("Original simulator (default)", orig["mix_rate"],  orig["mix_ci95"],  SIM),
        ("Calibrated mixture",           ho["mix_rate"],    ho["mix_ci95"],    MIX),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=200)
    y = list(range(len(rows)))[::-1]
    for yi, (label, v, ci, color) in zip(y, rows):
        ax.barh(yi, v, height=0.52, color=color, zorder=2)
        ax.plot(ci, [yi, yi], color=INK, linewidth=1.5, zorder=3, solid_capstyle="butt")
        for c in ci:
            ax.plot([c, c], [yi - 0.09, yi + 0.09], color=INK, linewidth=1.5, zorder=3)
        ax.text(ci[1] + 0.006, yi, pct(v), va="center", ha="left", fontsize=13, fontweight="bold", color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=12.5, color=INK)
    style(ax, 0.35)
    ax.set_xlabel("Leave rate (share of clarifying questions after which the user left)", fontsize=11)
    ax.set_title("Held-out leave rate", fontsize=14, color=INK, loc="left", pad=12)
    fig.subplots_adjust(left=0.28, right=0.97, top=0.85, bottom=0.2)
    fig.savefig(OUT / "calibration_headline.png")
    plt.close(fig)

    # Supplementary explainer
    weights_str = ", ".join(f"{p} {int(round(100 * w))}%" for p, w in cal["weights"].items() if w > 0.01)
    (OUT / "calibration_headline.md").write_text(
        f"# Held-out leave rate\n\n"
        f"Three horizontal bars compare the leave rate on {ho['n']} held-out "
        f"WildChat moments that were not used to fit the mixture weights.\n\n"
        f"- **Real users (held-out)**: {pct(ho['real_rate'])} "
        f"[{pct(ho['real_ci95'][0])}, {pct(ho['real_ci95'][1])}]\n"
        f"- **Original simulator (default persona)**: {pct(orig['mix_rate'])} "
        f"[{pct(orig['mix_ci95'][0])}, {pct(orig['mix_ci95'][1])}]\n"
        f"- **Calibrated mixture**: {pct(ho['mix_rate'])} "
        f"[{pct(ho['mix_ci95'][0])}, {pct(ho['mix_ci95'][1])}]\n\n"
        f"Weights were fit on the train split to match the population leave rate "
        f"({pct(cal['target_leave_rate'])}, over all 300 moments): {weights_str}. "
        f"Whiskers are 95% bootstrap CIs over moments "
        f"(10,000 resamples, same seed as `compare.py`).\n"
    )


def flip_test_headline() -> None:
    import random
    from compare import SEED, boot_rate

    data = json.loads(Path("results/flip_test.json").read_text())
    rows = data["per_moment"]
    n = len(rows)

    def cell(key):
        rng = random.Random(SEED)
        return sum(r[key] for r in rows) / n, boot_rate(rows, lambda r: r[key], rng)

    ask_o, ask_o_ci = cell("ask_original")
    ask_c, ask_c_ci = cell("ask_calibrated")
    draft_o, draft_o_ci = cell("draft_original")
    draft_c, draft_c_ci = cell("draft_calibrated")

    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=200)
    h = 0.34
    # top group = Ask first; bottom group = Draft first
    groups = [
        ("Ask first",   1, (ask_o, ask_o_ci),   (ask_c, ask_c_ci)),
        ("Draft first", 0, (draft_o, draft_o_ci), (draft_c, draft_c_ci)),
    ]
    for _, yi, (v_o, ci_o), (v_c, ci_c) in groups:
        for off, v, ci, color in ((h / 2 + 0.02, v_o, ci_o, SIM),
                                  (-h / 2 - 0.02, v_c, ci_c, MIX)):
            ax.barh(yi + off, v, height=h, color=color, zorder=2)
            ax.plot(ci, [yi + off] * 2, color=INK, linewidth=1.3, zorder=3, solid_capstyle="butt")
            for c in ci:
                ax.plot([c, c], [yi + off - 0.06, yi + off + 0.06], color=INK, linewidth=1.3, zorder=3)
            ax.text(ci[1] + 0.005, yi + off, f"{v:.2f}", va="center", ha="left",
                    fontsize=11.5, color=INK)

    xmax = max(ask_o_ci[1], ask_c_ci[1], draft_o_ci[1], draft_c_ci[1]) * 1.15
    ax.set_xlim(0, xmax)
    ax.set_yticks([g[1] for g in groups], [g[0] for g in groups], fontsize=12.5, color=INK)
    ax.set_xlabel("Multi-turn-aware reward (interactivity − 0.1 · token_amount)", fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Flip test: reward by candidate × simulator", fontsize=14, color=INK, loc="left", pad=12)
    ax.legend(handles=[matplotlib.patches.Patch(color=SIM, label="Original simulator"),
                       matplotlib.patches.Patch(color=MIX, label="Calibrated mixture")],
              loc="lower right", frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.18, right=0.97, top=0.82, bottom=0.2)
    fig.savefig(OUT / "flip_test_headline.png")
    plt.close(fig)

    # Supplementary explainer
    (OUT / "flip_test_headline.md").write_text(
        f"# Flip test: reward by candidate × simulator\n\n"
        f"For each of {n} held-out moments, two candidate assistant replies were scored "
        f"under CollabLLM's multi-turn-aware reward (MR), once with the original simulator "
        f"and once with the calibrated mixture. MR = interactivity − 0.1 · token_amount, "
        f"with `num_samples=3`, `max_new_turns=4`.\n\n"
        f"**The two candidates** (same user request, same preceding history):\n\n"
        f"- **Ask first** — the real assistant's clarifying question from the WildChat log "
        f"(e.g. *\"What length are you looking for?\"*). Defers doing the task to gather more info.\n"
        f"- **Draft first** — a direct attempt at the task from the information already given, no "
        f"question, generated by gpt-4o-mini from the user's original request.\n\n"
        f"**Why it matters**: asking a question only \"pays off\" if the simulated user sticks "
        f"around to answer it. Under the original simulator (leaves 1.7% of the time), asking is "
        f"nearly free. Under the calibrated mixture (leaves ~20%), asking carries a real cost. "
        f"A shift in MR's top-ranked candidate — a *flip* — means CollabLLM's reward was "
        f"systematically overvaluing clarifying questions because its simulator doesn't walk away.\n\n"
        f"**Mean reward (95% bootstrap CI over moments):**\n\n"
        f"| Candidate | Original | Calibrated |\n"
        f"|---|---|---|\n"
        f"| Ask first   | {ask_o:.3f} [{ask_o_ci[0]:.3f}, {ask_o_ci[1]:.3f}] "
        f"| {ask_c:.3f} [{ask_c_ci[0]:.3f}, {ask_c_ci[1]:.3f}] |\n"
        f"| Draft first | {draft_o:.3f} [{draft_o_ci[0]:.3f}, {draft_o_ci[1]:.3f}] "
        f"| {draft_c:.3f} [{draft_c_ci[0]:.3f}, {draft_c_ci[1]:.3f}] |\n\n"
        f"**Flip rate**: {data['flip_rate']:.1%} "
        f"[{data['flip_rate_ci95'][0]:.1%}, {data['flip_rate_ci95'][1]:.1%}] "
        f"of moments where the top-ranked candidate differs between simulators. "
        f"Direction: {data['direction']['ask_to_draft']} flipped ask → draft, "
        f"{data['direction']['draft_to_ask']} flipped draft → ask.\n\n"
        f"Mean reward shift when switching to the calibrated simulator: "
        f"ask-first {data['mean_ask_reward_shift']:+.3f}, "
        f"draft-first {data['mean_draft_reward_shift']:+.3f}.\n",
        encoding="utf-8",
    )


def flip_test_penalty() -> None:
    data = json.loads(Path("results/flip_test_penalty.json").read_text())
    n = data["n_moments"]
    rows = sorted(data["results"].values(), key=lambda r: r["lambda"])
    lambdas = [r["lambda"] for r in rows]
    a2d = [r["direction"]["ask_to_draft"] for r in rows]
    d2a = [r["direction"]["draft_to_ask"] for r in rows]
    a2d_s = [c / n for c in a2d]
    d2a_s = [c / n for c in d2a]

    x = list(range(len(lambdas)))
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=200)
    ax.bar(x, a2d_s, 0.6, color=REAL, label="ask -> draft (predicted direction)", zorder=2)
    ax.bar(x, d2a_s, 0.6, bottom=a2d_s, color=MUTED, label="draft -> ask (against prediction)", zorder=2)
    for i in range(len(x)):
        if a2d[i] > 0:
            ax.text(x[i], a2d_s[i] / 2, str(a2d[i]), ha="center", va="center",
                    color="white", fontweight="bold", fontsize=11)
        if d2a[i] > 0:
            ax.text(x[i], a2d_s[i] + d2a_s[i] / 2, str(d2a[i]), ha="center", va="center",
                    color="white", fontweight="bold", fontsize=11)
        total = a2d_s[i] + d2a_s[i]
        ax.text(x[i], total + 0.015, f"{total:.0%}", ha="center",
                fontsize=11, fontweight="bold", color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{lam:g}" for lam in lambdas])
    ax.set_xlabel("Termination penalty weight (lambda_term)", fontsize=11)
    ax.set_ylabel("Share of moments that flipped", fontsize=11)
    ymax = max(a2d_s[i] + d2a_s[i] for i in range(len(x))) * 1.2
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Flip rate and direction vs. termination penalty",
                 fontsize=14, color=INK, loc="left", pad=12)
    ax.legend(loc="upper left", frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.82, bottom=0.15)
    fig.savefig(OUT / "flip_test_penalty.png")
    plt.close(fig)

    rows_md = "\n".join(
        f"| {r['lambda']:g} | {r['flip_rate']:.1%} [{r['flip_rate_ci95'][0]:.1%}, {r['flip_rate_ci95'][1]:.1%}] | {r['direction']['ask_to_draft']} | {r['direction']['draft_to_ask']} |"
        for r in rows
    )
    (OUT / "flip_test_penalty.md").write_text(
        f"# Flip rate and direction vs. termination penalty\n\n"
        f"Re-scores each flip-test rollout under MR' = MR − lambda_term · P(terminate | moment, sim) "
        f"applied to ask-first candidates only. P(terminate) per moment uses the default persona's "
        f"leave rate for the original simulator and the mixture-weighted leave rate for the calibrated "
        f"simulator. lambda = 0 recovers the original flip-test result exactly; no new API calls.\n\n"
        f"| lambda | Flip rate [95% CI] | ask -> draft | draft -> ask |\n"
        f"|---|---|---|---|\n"
        f"{rows_md}\n\n"
        f"As the termination penalty grows, the flip rate rises monotonically and the direction "
        f"consolidates toward ask -> draft (the direction predicted by the realism-correction "
        f"mechanism). At lambda = 1.0, all flips are in the predicted direction and nearly half of "
        f"moments flip, consistent with the hypothesis that the simulator correction propagates to "
        f"MR's rankings once the metric accounts for termination outcomes.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    headline()
    by_task()
    if Path("results/calibration.json").exists():
        calibration_headline()
    if Path("results/flip_test.json").exists():
        flip_test_headline()
    if Path("results/flip_test_penalty.json").exists():
        flip_test_penalty()
    print("saved", *sorted(p.name for p in OUT.glob("*.png")))
