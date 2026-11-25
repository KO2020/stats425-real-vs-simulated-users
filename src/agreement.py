"""Step 2: inter-rater agreement (Katya vs Amber) on batch 1 (items 1-50).

Reports percent agreement and Cohen's kappa, with 95% bootstrap CIs
(resampling items, fixed seed), for each labeling decision:

  include   clarifying == yes AND real request  (the decision that decides
            whether a moment enters the study)
  q1        raw answer to "is it clarifying?" (yes / no / unsure / blank)
  kind      confusion vs preference, on items both call clarifying
  reply     answered_fully / answered_partly / ignored, on items both include
            and where the user replied ("left" is filled in automatically, so
            counting it would inflate agreement)

Kappa = agreement corrected for chance: 0 = no better than two people
labeling at random with the same label frequencies, 1 = perfect.
Rough reading: < 0.4 poor, 0.4-0.6 moderate, 0.6-0.8 substantial, > 0.8 strong.

Usage:
    python src/agreement.py            # summary
    python src/agreement.py --disagree # also list disagreements
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

SEED = 425
N_BOOT = 2000

LABELS = Path("data/labels/hand_labels.jsonl")
META = Path("data/labels/handlabel.json")


def kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n**2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def boot_ci(a: list, b: list, stat, rng: random.Random) -> tuple[float, float]:
    n = len(a)
    vals = []
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        v = stat([a[i] for i in idx], [b[i] for i in idx])
        if v == v:  # skip nan
            vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def pct(a: list, b: list) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


def table(a: list, b: list, cats: list[str]) -> str:
    w = max(len(c) for c in cats) + 2
    head = "katya \\ amber".ljust(w + 2) + "".join(c[:w].rjust(w) for c in cats)
    lines = [head]
    for r in cats:
        lines.append(r.ljust(w + 2) + "".join(str(sum(x == r and y == c for x, y in zip(a, b))).rjust(w) for c in cats))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disagree", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in LABELS.open()]
    meta = {m["item"]: m for m in json.load(META.open())}
    by = {(r["labeler"], r["item"]): r for r in rows}
    items = sorted(i for i in meta if meta[i]["batch"] == 1 and ("katya", i) in by and ("amber", i) in by)
    K = {i: by[("katya", i)] for i in items}
    A = {i: by[("amber", i)] for i in items}

    def include(r):
        return "include" if r["clarifying"] == "yes" and not r["no_request"] else "exclude"

    def q1(r):
        return r["clarifying"] or "blank"

    rng = random.Random(SEED)
    out = {}

    def report(name, ids, f, cats):
        a = [f(K[i]) for i in ids]
        b = [f(A[i]) for i in ids]
        k = kappa(a, b)
        lo, hi = boot_ci(a, b, kappa, rng)
        p = pct(a, b)
        out[name] = dict(n=len(ids), pct_agree=round(p, 3), kappa=round(k, 3), kappa_ci95=[round(lo, 3), round(hi, 3)])
        print(f"\n== {name}  (n={len(ids)})")
        print(f"agree {p:.0%}   kappa {k:.2f}  [95% CI {lo:.2f}, {hi:.2f}]")
        print(table(a, b, cats))
        return [i for i, x, y in zip(ids, a, b) if x != y]

    dis = {}
    dis["include"] = report("include (clarifying + real request)", items, include, ["include", "exclude"])
    dis["q1"] = report("q1 raw", items, q1, ["yes", "no", "unsure", "blank"])
    both_yes = [i for i in items if K[i]["clarifying"] == "yes" and A[i]["clarifying"] == "yes"]
    dis["kind"] = report("kind (both said clarifying)", [i for i in both_yes if K[i]["kind"] and A[i]["kind"]],
                         lambda r: r["kind"], ["confusion", "preference"])
    both_in = [i for i in items if include(K[i]) == include(A[i]) == "include" and not meta[i]["left"]]
    dis["reply"] = report("reply (both include, user replied)", both_in, lambda r: r["reply"] or "blank",
                          ["answered_fully", "answered_partly", "ignored", "blank"])

    Path("results").mkdir(exist_ok=True)
    json.dump(out, open("results/agreement.json", "w"), indent=2)
    print("\nsaved results/agreement.json")

    if args.disagree:
        for name, ids in dis.items():
            print(f"\n--- disagreements: {name} ({len(ids)})")
            for i in ids:
                k, a = K[i], A[i]
                print(f"item {i:>2}: katya={k['clarifying']}/{k['kind']}/{k['reply']}/nr={k['no_request']}"
                      f"  amber={a['clarifying']}/{a['kind']}/{a['reply']}/nr={a['no_request']}")


if __name__ == "__main__":
    main()
