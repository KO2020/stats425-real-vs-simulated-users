"""Step 1 final: draw the study sample (~300 moments) from the classified pool.

Uniform draw (natural rate, so the left rate isn't distorted) from moments the
classifier included (task + clarifying), skipping any conversation that was
hand-labeled (batches 1-4), so the study sample and the labeler's answer key
never overlap.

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
    hand_ids = {m["moment_id"] for m in json.load(HANDLABEL.open())}
    # batches 1-2 store moment_ids from the v1 pool; map them to conversations
    v1 = {m["moment_id"]: m["conversation_hash"] for m in map(json.loads, CANDIDATES_V1.open())}
    pool = [json.loads(l) for l in POOL.open()]
    by_id = {m["moment_id"]: m["conversation_hash"] for m in pool}
    hand_convs = {v1.get(i) or by_id.get(i) or i.rsplit("_", 1)[0] for i in hand_ids}

    eligible = [m for m in pool if m["included"] and m["conversation_hash"] not in hand_convs]
    sample = random.Random(SEED).sample(eligible, N)

    with OUT.open("w") as f:
        for m in sample:
            f.write(json.dumps({
                "moment_id": m["moment_id"],
                "conversation_hash": m["conversation_hash"],
                "kind": m["clf_kind"],
                "history": m["history"],
                "real_next_user": m["real_next_user"],
                "real_first_user": m["real_first_user"],
                "left": m["left"],
                "turn_index": m["turn_index"],
                "model": m["model"],
                "shard": m["shard"],
            }, ensure_ascii=False) + "\n")

    left = sum(m["left"] for m in sample)
    print(f"eligible {len(eligible)} (included, not hand-labeled) -> sampled {N} -> {OUT}")
    print(f"left: {left} ({left / N:.0%}) | kind: {dict(Counter(m['clf_kind'] for m in sample))}")
    print(f"pool left rate among eligible: {sum(m['left'] for m in eligible) / len(eligible):.0%}")


if __name__ == "__main__":
    main()
