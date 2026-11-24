"""Draw the 50 moments for blind hand labeling, plus a 20 dev / 30 test split.

dev  = used while writing the LLM classifier/labeler prompts
test = held out to measure them

Writes:
  data/labels/handlabel_50.json   all fields incl. split (for analysis)
  labeling/moments.json           same 50 without split (served to the labeling page)

Usage:
    python src/sample_handlabel.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 425
N = 50
N_DEV = 20

CANDIDATES = Path("data/candidates.jsonl")
OUT_FULL = Path("data/labels/handlabel_50.json")
OUT_PAGE = Path("labeling/moments.json")


def main() -> None:
    ms = [json.loads(line) for line in CANDIDATES.open()]
    rng = random.Random(SEED)
    sample = rng.sample(ms, N)  # uniform over candidates: keeps the natural leaver rate
    order = list(range(N))
    rng.shuffle(order)
    dev = set(order[:N_DEV])

    out = [
        dict(
            item=k + 1,
            moment_id=m["moment_id"],
            split="dev" if k in dev else "test",
            left=m["left"],
            turn_index=m["turn_index"],
            history=m["history"],
            real_next_user=m["real_next_user"],
        )
        for k, m in enumerate(sample)
    ]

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

    print(f"{N} moments ({sum(o['left'] for o in out)} left), {N_DEV} dev / {N - N_DEV} test")


if __name__ == "__main__":
    main()
