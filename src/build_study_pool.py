"""Combine the classifier runs into the study pool.

include  = classifier_v2 (locked): context == task AND clarifying == yes
kind     = kind_v4 (kind-only prompt), on included moments

Writes data/study_pool.jsonl: every v2-pool moment with its classifier labels
and an `included` flag. The ~300 study sample and the hand-label rounds are
drawn from here.

Usage:
    python src/build_study_pool.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

MODEL = "openai_gpt-4o-mini-2024-07-18"
R = Path("results/classifier")
FULL = R / f"classifier_v2__{MODEL}__pool.jsonl"
KIND = R / f"kind_v4__{MODEL}__pool.jsonl"
POOL = Path("data/candidates.jsonl")
OUT = Path("data/study_pool.jsonl")


def main() -> None:
    full = {r["moment_id"]: r for r in map(json.loads, FULL.open())}
    kind = {r["moment_id"]: r for r in map(json.loads, KIND.open()) if "error" not in r}
    rows = []
    for m in map(json.loads, POOL.open()):
        f = full[m["moment_id"]]
        inc = f["context"] == "task" and f["clarifying"] == "yes"
        rows.append({
            **m,
            "clf_context": f["context"],
            "clf_clarifying": f["clarifying"],
            "clf_kind": kind[m["moment_id"]]["kind"] if inc else None,
            "included": inc,
        })
    missing = [r["moment_id"] for r in rows if r["included"] and r["clf_kind"] is None]
    if missing:
        raise SystemExit(f"{len(missing)} included moments have no kind_v4 label; rerun classify --mode kind")
    with OUT.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    inc = [r for r in rows if r["included"]]
    print(f"{len(rows)} moments, {len(inc)} included -> {OUT}")
    for k, n in Counter(r["clf_kind"] for r in inc).most_common():
        left = sum(r["left"] for r in inc if r["clf_kind"] == k)
        print(f"  {k:14} {n:4}  user left after question: {left} ({left / n:.0%})")
    ex = [r for r in rows if not r["included"]]
    print(f"  excluded       {len(ex):4}  user left: {sum(r['left'] for r in ex)} ({sum(r['left'] for r in ex) / len(ex):.0%})")


if __name__ == "__main__":
    main()
