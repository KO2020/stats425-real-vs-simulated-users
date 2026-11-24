"""Draw the moments for blind hand labeling.

Batch 1 (items 1-50): labeled by both Katya and Amber -> Cohen's kappa.
    20 dev / 30 test.
Batch 2 (items 51-100): labeled by Katya only -> more gold labels for
    validating the LLM classifier/labeler. All test: dev (prompt writing)
    already has 20, and the held-out estimate is what needs the sample size.

dev  = used while writing the LLM classifier/labeler prompts
test = held out to measure them

Both batches are uniform draws from data/candidates.jsonl (natural leaver
rate); batch 2 excludes batch 1. Batch 1 is drawn exactly as originally, so
adding batch 2 doesn't change it.

Writes:
  data/labels/handlabel.json   all 100, incl. batch and split (for analysis)
  labeling/moments.json        same 100 with batch, without split (served to the page)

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

CANDIDATES = Path("data/candidates.jsonl")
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

    for b in (1, 2):
        xs = [o for o in out if o["batch"] == b]
        print(f"batch {b}: {len(xs)} moments ({sum(o['left'] for o in xs)} left), "
              f"{sum(o['split'] == 'dev' for o in xs)} dev / {sum(o['split'] == 'test' for o in xs)} test")


if __name__ == "__main__":
    main()
