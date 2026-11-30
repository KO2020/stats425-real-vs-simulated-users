"""Split data/moments.jsonl into stratified train / held-out halves for calibration.

Stratifies by task_type so writing / coding / math proportions are preserved in both splits.

Usage:
    uv run src/split_moments.py
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

SEED = 425
MOMENTS = Path("data/moments.jsonl")
TRAIN = Path("data/train_moments.jsonl")
HELD_OUT = Path("data/held_out_moments.jsonl")


def main() -> None:
    moments = [json.loads(l) for l in MOMENTS.open()]

    groups: dict[str, list] = defaultdict(list)
    for m in moments:
        groups[m["task_type"]].append(m)

    rng = random.Random(SEED)
    train, held_out = [], []
    for task_type, group in sorted(groups.items()):  # sorted for determinism
        rng.shuffle(group)
        n_train = len(group) // 2
        train.extend(group[:n_train])
        held_out.extend(group[n_train:])

    for path, split in ((TRAIN, train), (HELD_OUT, held_out)):
        with path.open("w") as f:
          for m in split:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    print(f"train: {len(train)}, held_out: {len(held_out)}")
    for t in sorted(groups):
        n = len(groups[t])
        n_tr = sum(1 for m in train if m["task_type"] == t)
        print(f"  {t}: {n_tr} train / {n - n_tr} held_out (of {n})")


if __name__ == "__main__":
    main()
