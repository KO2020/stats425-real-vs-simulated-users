"""Draw the moments for blind hand labeling.

Batch 1 (items 1-50): labeled by both Katya and Amber -> Cohen's kappa.
    20 dev / 30 test.
Batch 2 (items 51-100): labeled by Katya only -> more gold labels for
    validating the LLM classifier/labeler. All test: dev (prompt writing)
    already has 20, and the held-out estimate is what needs the sample size.

dev  = used while writing the LLM classifier/labeler prompts
test = held out to measure them

Batch 3 (items 101-130): round 2, labeled by both under the revised codebook
    -> post-revision kappa. All test. Drawn from the v2 pool (filter fixed
    for empty messages + extra phrases), skipping conversations already in
    batches 1-2.

Batches 1-2 are uniform draws from the v1 pool (data/candidates_v1.jsonl,
filter before the round-1 fixes); batch 2 excludes batch 1. Each batch is
drawn exactly as originally, so adding a batch doesn't change earlier ones.

Writes:
  data/labels/handlabel.json   all items, incl. batch and split (for analysis)
  labeling/moments.json        same items with batch, without split (served to the page)

Usage:
    python src/sample_handlabel.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 425
SEED_BATCH2 = 426
N = 50
N_DEV = 20
N_BATCH2 = 50
SEED_BATCH3 = 427
N_BATCH3 = 30

CANDIDATES = Path("data/candidates_v1.jsonl")   # batches 1-2
CANDIDATES_V2 = Path("data/candidates.jsonl")   # batch 3
OUT_FULL = Path("data/labels/handlabel.json")
OUT_PAGE = Path("labeling/moments.json")


def record(item: int, m: dict, batch: int, split: str) -> dict:
    return dict(
        item=item,
        moment_id=m["moment_id"],
        batch=batch,
        split=split,
        left=m["left"],
        turn_index=m["turn_index"],
        history=m["history"],
        real_next_user=m["real_next_user"],
    )


def main() -> None:
    ms = [json.loads(line) for line in CANDIDATES.open()]

    # Batch 1: unchanged from the original draw.
    rng = random.Random(SEED)
    b1 = rng.sample(ms, N)
    order = list(range(N))
    rng.shuffle(order)
    dev = set(order[:N_DEV])
    out = [record(k + 1, m, 1, "dev" if k in dev else "test") for k, m in enumerate(b1)]

    # Batch 2: from the remaining candidates, separate seed.
    taken = {m["moment_id"] for m in b1}
    rest = [m for m in ms if m["moment_id"] not in taken]
    b2 = random.Random(SEED_BATCH2).sample(rest, N_BATCH2)
    out += [record(N + k + 1, m, 2, "test") for k, m in enumerate(b2)]

    # Batch 3: v2 pool, skipping conversations already labeled.
    seen = {m["conversation_hash"] for m in b1 + b2}
    v2 = [json.loads(line) for line in CANDIDATES_V2.open()]
    v2 = [m for m in v2 if m["conversation_hash"] not in seen]
    b3 = random.Random(SEED_BATCH3).sample(v2, N_BATCH3)
    out += [record(N + N_BATCH2 + k + 1, m, 3, "test") for k, m in enumerate(b3)]

    OUT_FULL.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, OUT_FULL.open("w"), ensure_ascii=False)

    # Page copy: one record per line, no split, "<" escaped.
    page = [{k: v for k, v in o.items() if k != "split"} for o in out]
    OUT_PAGE.parent.mkdir(parents=True, exist_ok=True)
    OUT_PAGE.write_text(
        "[\n"
        + ",\n".join(json.dumps(p, ensure_ascii=False).replace("<", "\\u003c") for p in page)
        + "\n]\n"
    )

    for b in (1, 2, 3):
        xs = [o for o in out if o["batch"] == b]
        print(f"batch {b}: {len(xs)} moments ({sum(o['left'] for o in xs)} left), "
              f"{sum(o['split'] == 'dev' for o in xs)} dev / {sum(o['split'] == 'test' for o in xs)} test")


if __name__ == "__main__":
    main()
