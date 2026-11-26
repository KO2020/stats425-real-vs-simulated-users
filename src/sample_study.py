"""Step 1 final: draw the study sample (up to 300 moments) from the classified pool.

Population (decision 2026-11-25, narrow scope): `collab_like` moments =
classifier-included (task + clarifying) AND needs_details AND task type in
writing / coding / math. Uniform draw (natural rate, so the left rate isn't
distorted), skipping any conversation that was hand-labeled (batches 1-5), so
the study sample and the labelers' answer keys never overlap.

The re-audit set (20 replied collab_like moments, hand-label batch 6) is drawn
by sample_handlabel.py from what's left after this sample.

Writes data/moments.jsonl in the CLAUDE.md schema plus classifier fields.

Usage:
    python src/sample_study.py
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

SEED = 430
N = 300
POOL = Path("data/study_pool.jsonl")
HANDLABEL = Path("data/labels/handlabel.json")
CANDIDATES_V1 = Path("data/candidates_v1.jsonl")
OUT = Path("data/moments.jsonl")


def main() -> None:
    # batches 1-5 only: batch 6 is drawn AFTER this sample (it excludes the sample),
    # so counting it here would make the study sample depend on it.
    hand_ids = {m.get("source_moment_id", m["moment_id"]) for m in json.load(HANDLABEL.open()) if m["batch"] <= 5}
    # batches 1-2 store moment_ids from the v1 pool; map them to conversations
    v1 = {m["moment_id"]: m["conversation_hash"] for m in map(json.loads, CANDIDATES_V1.open())}
    pool = [json.loads(l) for l in POOL.open()]
    by_id = {m["moment_id"]: m["conversation_hash"] for m in pool}
    hand_convs = {v1.get(i) or by_id.get(i) or i.rsplit("_", 1)[0] for i in hand_ids}

    eligible = [m for m in pool if m["collab_like"] and m["conversation_hash"] not in hand_convs]
    n = min(N, len(eligible))
    sample = random.Random(SEED).sample(eligible, n)

    with OUT.open("w") as f:
        for m in sample:
            f.write(json.dumps({
                "moment_id": m["moment_id"],
                "conversation_hash": m["conversation_hash"],
                "kind": m["clf_kind"],
                "task_type": m["clf_task"],
                "history": m["history"],
                "real_next_user": m["real_next_user"],
                "real_first_user": m["real_first_user"],
                "left": m["left"],
                "turn_index": m["turn_index"],
                "model": m["model"],
                "shard": m["shard"],
            }, ensure_ascii=False) + "\n")

    left = sum(m["left"] for m in sample)
    print(f"eligible {len(eligible)} (collab_like, not hand-labeled) -> sampled {n} -> {OUT}")
    print(f"left: {left} ({left / n:.0%}) | task: {dict(Counter(m['clf_task'] for m in sample))}")
    print(f"pool left rate among eligible: {sum(m['left'] for m in eligible) / len(eligible):.0%}")


if __name__ == "__main__":
    main()
