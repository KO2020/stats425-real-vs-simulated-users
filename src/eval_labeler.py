"""Compare the LLM reply labeler with hand reply labels.

Counts an item for a human if that human included it (v2: task + clarifying;
v1: clarifying yes and not no_request) and gave a reply label (user replied).
Reports agreement and kappa on the main outcome (answered / ignored) and on the
3-level labels.

Usage:
    python src/eval_labeler.py results/labeler/<run>__dev.jsonl
    python src/eval_labeler.py results/labeler/<run>__test.jsonl --final [--show]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agreement import kappa, pct
from label_replies import collapse

HANDLABEL = Path("data/labels/handlabel.json")
HAND = Path("data/labels/hand_labels.jsonl")


def included(r: dict) -> bool:
    if r.get("codebook") == "v2":
        return r.get("context") == "task" and r.get("clarifying") == "yes"
    return r.get("clarifying") == "yes" and not r.get("no_request")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    if "__dev" not in args.run.name and not args.final:
        raise SystemExit("Evaluating non-dev items requires --final.")

    meta = {m["moment_id"]: m for m in json.load(HANDLABEL.open())}
    hand = {(r["labeler"], r["item"]): r for r in map(json.loads, HAND.open())}
    preds = {p["key"]: p for p in map(json.loads, args.run.open()) if "error" not in p}

    for lab in ("katya", "amber"):
        rows = []
        for key, p in preds.items():
            m = meta[key]
            h = hand.get((lab, m["item"]))
            if h and included(h) and h.get("reply") in ("answered_fully", "answered_partly", "ignored"):
                rows.append((m["item"], h["reply"], p["reply"], p.get("reason", "")))
        if not rows:
            continue
        a3 = [r[1] for r in rows]
        b3 = [r[2] for r in rows]
        a2 = [collapse(x) for x in a3]
        b2 = [collapse(x) for x in b3]
        print(f"vs {lab} (n={len(rows)}): answered/ignored agree {pct(a2, b2):.0%} kappa {kappa(a2, b2):.2f}"
              f" | 3-level agree {pct(a3, b3):.0%} kappa {kappa(a3, b3):.2f}"
              f" | human ignored {a2.count('ignored')}, LLM ignored {b2.count('ignored')}")
        for item, h, p, why in sorted(rows):
            if args.show or collapse(h) != collapse(p):
                print(f"    item {item}: {lab}={h}  LLM={p}  ({why[:110]})")


if __name__ == "__main__":
    main()
