"""Combine the classifier runs into the study pool.

include      = classifier_v2 (locked): context == task AND clarifying == yes
kind         = kind_v4 (kind-only prompt), on included moments
task_type    = task_type_v1 (writing / coding / math / factual_qa / other), on included moments
collab_like  = included AND kind == needs_details AND task_type in {writing, coding, math}
               (CollabLLM's domains: document editing, code, math; clear request,
               something missing). This is the study population (CLAUDE.md, decision
               2026-11-25: narrow scope).

Pools: data/candidates.jsonl (shards 0-2, frozen: hand-label batches 3-4 were
drawn from it) and data/candidates_extra.jsonl (shards 3-5, added for more
CollabLLM-like moments). Classifier results for the main pool are named
__pool.jsonl, for the extra pool __candidates_extra.jsonl.

Writes data/study_pool.jsonl.

Usage:
    python src/build_study_pool.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

MODEL = "openai_gpt-4o-mini-2024-07-18"
R = Path("results/classifier")
POOLS = [(Path("data/candidates.jsonl"), "pool"), (Path("data/candidates_extra.jsonl"), "candidates_extra")]
OUT = Path("data/study_pool.jsonl")
COLLAB_TASKS = {"writing", "coding", "math"}


def load(prefix: str, name: str) -> dict:
    p = R / f"{prefix}__{MODEL}__{name}.jsonl"
    return {r["moment_id"]: r for r in map(json.loads, p.open()) if "error" not in r} if p.exists() else {}


def main() -> None:
    rows = []
    for pool_path, name in POOLS:
        if not pool_path.exists():
            continue
        full, kind, task = load("classifier_v2", name), load("kind_v4", name), load("task_type_v1", name)
        for m in map(json.loads, pool_path.open()):
            f = full.get(m["moment_id"])
            if f is None:
                raise SystemExit(f"{pool_path}: {m['moment_id']} has no classifier_v2 result; run classify --items pool --pool {pool_path}")
            inc = f["context"] == "task" and f["clarifying"] == "yes"
            k = kind.get(m["moment_id"], {}).get("kind") if inc else None
            t = task.get(m["moment_id"], {}).get("task_type") if inc else None
            if inc and (k is None or t is None):
                raise SystemExit(f"{pool_path}: included {m['moment_id']} lacks kind_v4 or task_type_v1; rerun classify --mode kind/task")
            rows.append({
                **m,
                "pool": name,
                "clf_context": f["context"],
                "clf_clarifying": f["clarifying"],
                "clf_kind": k,
                "clf_task": t,
                "included": inc,
                "collab_like": inc and k == "needs_details" and t in COLLAB_TASKS,
            })
    with OUT.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    inc = [r for r in rows if r["included"]]
    cl = [r for r in rows if r["collab_like"]]
    print(f"{len(rows)} moments ({dict(Counter(r['pool'] for r in rows))}), {len(inc)} included, {len(cl)} collab_like -> {OUT}")
    for name, xs in (("collab_like", cl), ("included", inc), ("excluded", [r for r in rows if not r["included"]])):
        print(f"  {name:12} {len(xs):5}  left {sum(r['left'] for r in xs) / max(len(xs), 1):.0%}")
    print("  collab_like by task:", dict(Counter(r["clf_task"] for r in cl)))


if __name__ == "__main__":
    main()
