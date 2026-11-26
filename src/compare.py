"""Step 4: real vs simulated users on the same 300 moments.

Headline metric: LEAVE RATE after the clarifying question.
  real       the conversation ends on the question (`left` in data/moments.jsonl)
  simulated  CollabLLM's simulator returns the termination signal; per moment we
             average over its samples (3), so every moment counts once

Design, A/B-test style: the same 300 moments get two "treatments" (real user vs
simulated user), so the comparison is PAIRED:
  - effect size: simulated leave rate - real leave rate, in percentage points
  - 95% CI: bootstrap over moments (10,000 resamples, seed 425), recomputing both
    rates on each resample, so the pairing is kept
  - p-value: McNemar's exact test on sample 0 (one simulated reply per moment):
    only the moments where real and simulated disagree carry information
  - the planned chi-square is also reported, with the caveat that it treats the
    two groups as independent, which overstates the evidence for paired data

Breakdowns by goal condition and task type. Writes results/compare.json.

Usage:
    python src/compare.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from scipy.stats import binomtest, chi2_contingency

SEED = 425
N_BOOT = 10_000
MOMENTS = Path("data/moments.jsonl")
SIM = "results/sim/openai_gpt-4o-2024-08-06__{cond}.jsonl"
CONDITIONS = ("full_goal", "minimal_goal")
OUT = Path("results/compare.json")


def load():
    moments = [json.loads(l) for l in MOMENTS.open()]
    sims = {}
    for c in CONDITIONS:
        per = {}
        for r in map(json.loads, open(SIM.format(cond=c))):
            if "error" in r:
                continue
            per.setdefault(r["moment_id"], {})[r["sample"]] = r["terminated"]
        sims[c] = per
    return moments, sims


def rates(ms, sim):
    real = sum(m["left"] for m in ms) / len(ms)
    s = sum(sum(sim[m["moment_id"]].values()) / len(sim[m["moment_id"]]) for m in ms) / len(ms)
    return real, s


def boot_diff(ms, sim, rng):
    diffs = []
    n = len(ms)
    for _ in range(N_BOOT):
        b = [ms[rng.randrange(n)] for _ in range(n)]
        r, s = rates(b, sim)
        diffs.append(s - r)
    diffs.sort()
    return diffs[int(0.025 * N_BOOT)], diffs[int(0.975 * N_BOOT) - 1]


def boot_rate(ms, f, rng):
    vals = []
    n = len(ms)
    for _ in range(N_BOOT):
        b = [ms[rng.randrange(n)] for _ in range(n)]
        vals.append(sum(f(m) for m in b) / n)
    vals.sort()
    return vals[int(0.025 * N_BOOT)], vals[int(0.975 * N_BOOT) - 1]


def mcnemar(ms, sim):
    """Exact McNemar on sample 0: b = real left & sim stayed, c = real stayed & sim left."""
    b = sum(m["left"] and not sim[m["moment_id"]].get(0, False) for m in ms)
    c = sum((not m["left"]) and sim[m["moment_id"]].get(0, False) for m in ms)
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def chi_square(ms, sim):
    real_left = sum(m["left"] for m in ms)
    sim_left = sum(bool(sim[m["moment_id"]].get(0, False)) for m in ms)
    n = len(ms)
    chi2, p, _, _ = chi2_contingency([[real_left, n - real_left], [sim_left, n - sim_left]])
    return chi2, p


def main() -> None:
    moments, sims = load()
    rng = random.Random(SEED)
    out = {"n_moments": len(moments), "conditions": {}}
    groups = {"all": moments}
    for t in ("writing", "coding", "math"):
        groups[t] = [m for m in moments if m["task_type"] == t]

    lo, hi = boot_rate(moments, lambda m: m["left"], rng)
    real_all = sum(m["left"] for m in moments) / len(moments)
    out["real"] = {"leave_rate": round(real_all, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    print(f"REAL leave rate: {real_all:.1%}  [95% CI {lo:.1%}, {hi:.1%}]  (n={len(moments)})")

    for c in CONDITIONS:
        sim = sims[c]
        missing = [m["moment_id"] for m in moments if m["moment_id"] not in sim]
        if missing:
            print(f"  {c}: {len(missing)} moments without simulator output, skipped")
        res = {}
        print(f"\n== {c}")
        for g, ms in groups.items():
            ms = [m for m in ms if m["moment_id"] in sim]
            if not ms:
                continue
            r, s = rates(ms, sim)
            dlo, dhi = boot_diff(ms, sim, rng)
            slo, shi = boot_rate(ms, lambda m: sum(sim[m["moment_id"]].values()) / len(sim[m["moment_id"]]), rng)
            b, cc, p = mcnemar(ms, sim)
            row = {"n": len(ms), "real": round(r, 4), "sim": round(s, 4), "sim_ci95": [round(slo, 4), round(shi, 4)],
                   "diff_pp": round(100 * (s - r), 2), "diff_ci95_pp": [round(100 * dlo, 2), round(100 * dhi, 2)],
                   "mcnemar": {"real_left_sim_stayed": b, "real_stayed_sim_left": cc, "p": p}}
            if g == "all":
                chi2, pc = chi_square(ms, sim)
                row["chi_square_sample0"] = {"chi2": round(chi2, 3), "p": pc, "caveat": "treats paired groups as independent"}
            res[g] = row
            print(f"  {g:8} n={len(ms):3}  real {r:5.1%}  sim {s:5.1%} [{slo:.1%}, {shi:.1%}]  "
                  f"gap {100 * (s - r):+5.1f} pp [{100 * dlo:+.1f}, {100 * dhi:+.1f}]  "
                  f"McNemar: real-left/sim-stayed {b}, real-stayed/sim-left {cc}, p={p:.2g}")
        out["conditions"][c] = res

    OUT.parent.mkdir(exist_ok=True)
    json.dump(out, OUT.open("w"), indent=2)
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
