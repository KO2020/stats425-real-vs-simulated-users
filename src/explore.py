"""Exploratory add-ons to the main result (not headline; see CLAUDE.md decisions).

1. Why the simulator quits: tag each simulator termination as satisfied /
   gave_up / other from its own stated reasoning (`thought`), with
   prompts/term_reason_v1.txt on gpt-4o-mini.
2. Reply mix, real vs simulated: answered / switched / ignored / left.
   - real: `left` from data/moments.jsonl, else the reply labeler v3 label
   - simulated: terminated = left, else reply labeler v3 on the simulator's reply
   Every moment counts once (simulator samples averaged within a moment).
   Reply type has measured reliability ~65% vs a human (kappa 0.31) on this
   population, so this is exploratory.

Writes results/explore.json and results/charts/reply_mix.png.

Usage:
    python src/explore.py
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")
import litellm  # noqa: E402

litellm.suppress_debug_info = True

MODEL = "openai/gpt-4o-mini-2024-07-18"
CONDS = ("full_goal", "minimal_goal")
SIM = "results/sim/openai_gpt-4o-2024-08-06__{c}.jsonl"
LAB = "results/labeler/reply_v3__openai_gpt-4o-mini-2024-07-18__{name}.jsonl"
REASON_PROMPT = Path("prompts/term_reason_v1.txt")
REASON_CACHE = Path("results/term_reason") / f"term_reason_v1__{MODEL.replace('/', '_')}"
OUT = Path("results/explore.json")
CATS = ["answered", "switched", "ignored", "left"]
TO4 = {"answered_fully": "answered", "answered_partly": "answered", "switched": "switched", "ignored": "ignored"}


def reason_for(r: dict) -> dict:
    key = f"{r['moment_id']}__{r['condition']}__s{r['sample']}"
    path = REASON_CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    prompt = REASON_PROMPT.read_text().replace("{thought}", str(r.get("thought") or ""))
    for attempt in range(5):
        try:
            out = litellm.completion(model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=0,
                                     max_tokens=200, response_format={"type": "json_object"})
            d = json.loads(re.search(r"\{[\s\S]*\}", out.choices[0].message.content).group(0))
            if d.get("reason") in ("satisfied", "gave_up", "other"):
                rec = {"key": key, "reason": d["reason"], "why": d.get("why", ""), "thought": r.get("thought")}
                path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
                return rec
        except Exception:
            time.sleep(4 * 2**attempt)
    return {"key": key, "reason": "error"}


def main() -> None:
    moments = [json.loads(l) for l in open("data/moments.jsonl")]
    ids = [m["moment_id"] for m in moments]
    out: dict = {}

    # 1. termination reasons
    REASON_CACHE.mkdir(parents=True, exist_ok=True)
    out["termination_reasons"] = {}
    for c in CONDS:
        terms = [r for r in map(json.loads, open(SIM.format(c=c))) if r.get("terminated")]
        reasons = [reason_for(r) for r in terms]
        cnt = Counter(x["reason"] for x in reasons)
        out["termination_reasons"][c] = {"n": len(terms), **cnt}
        print(f"{c}: {len(terms)} terminations -> {dict(cnt)}")
        for x in reasons:
            if x["reason"] != "satisfied":
                print(f"   {x['reason']}: {str(x.get('thought'))[:160]!r}")

    # 2. reply mix
    real_lab = {r["key"]: TO4[r["reply"]] for r in map(json.loads, open(LAB.format(name="study"))) if "reply" in r}
    real = {m["moment_id"]: {("left" if m["left"] else real_lab[m["moment_id"]]): 1.0} for m in moments}
    mixes = {"real": real}
    for c in CONDS:
        lab = {r["key"]: TO4[r["reply"]] for r in map(json.loads, open(LAB.format(name=f"sim_replies_{c}"))) if "reply" in r}
        per: dict = {}
        for r in map(json.loads, open(SIM.format(c=c))):
            if "error" in r:
                continue
            cat = "left" if r["terminated"] else lab.get(f"{r['moment_id']}__{c}__s{r['sample']}")
            if cat:
                per.setdefault(r["moment_id"], []).append(cat)
        mixes[c] = {mid: {k: v / len(cs) for k, v in Counter(cs).items()} for mid, cs in per.items()}

    out["reply_mix"] = {}
    print("\nreply mix (share of moments; simulator samples averaged within a moment):")
    print(f"  {'':14}" + "".join(f"{k:>10}" for k in CATS))
    for name, mix in mixes.items():
        n = sum(1 for i in ids if i in mix)
        shares = {k: sum(mix[i].get(k, 0) for i in ids if i in mix) / n for k in CATS}
        out["reply_mix"][name] = {"n": n, **{k: round(v, 4) for k, v in shares.items()}}
        print(f"  {name:14}" + "".join(f"{v:>10.1%}" for v in shares.values()))

    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nsaved {OUT}")
    plot(out["reply_mix"])


def plot(mix: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
    # reference palette slots 1-4, fixed order
    COLORS = {"answered": "#2a78d6", "switched": "#eb6834", "ignored": "#1baf7a", "left": "#eda100"}
    LABELS = {"answered": "Answered the question", "switched": "Switched to a different request",
              "ignored": "Ignored it", "left": "Left (no reply / quit)"}
    rows = [("Real WildChat users", "real"), ("Simulator · full goal", "full_goal"),
            ("Simulator · first message only", "minimal_goal")]
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 12,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "text.color": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=200)
    ys = list(range(len(rows)))[::-1]
    for y, (label, key) in zip(ys, rows):
        left = 0.0
        for cat in CATS:
            v = mix[key][cat]
            ax.barh(y, v, left=left, height=0.55, color=COLORS[cat], edgecolor=SURFACE, linewidth=2, zorder=2)
            if v >= 0.06:
                ax.text(left + v / 2, y, f"{100 * v:.0f}%", ha="center", va="center", fontsize=11,
                        color="#ffffff" if cat in ("answered", "switched") else INK, fontweight="bold")
            left += v
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=12.5, color=INK)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(handles=[matplotlib.patches.Patch(color=COLORS[c], label=LABELS[c]) for c in CATS],
              loc="upper center", bbox_to_anchor=(0.42, -0.08), ncol=4, frameon=False, fontsize=10.5)
    fig.text(0.015, 0.95, "What happens after the assistant asks a clarifying question", fontsize=14.5,
             fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.015, 0.885, "Same 300 moments. Exploratory: reply type was coded by an LLM that agrees with a human "
             "about 65% of the time. \"Left\" needs no coding.", fontsize=10.5, color=INK2, ha="left", va="top")
    fig.subplots_adjust(left=0.25, right=0.97, top=0.78, bottom=0.2)
    Path("results/charts").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/charts/reply_mix.png")
    plt.close(fig)
    print("saved results/charts/reply_mix.png")


if __name__ == "__main__":
    main()
