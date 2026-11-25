"""Compare LLM classifier output with hand labels.

Hand labels come in two codebooks:
  v1 (items 1-100): clarifying yes/no/unsure + "no real request" checkbox.
     "include" = clarifying yes AND not no_request. No separate "not a task"
     (Amber used no_request for roleplay/chat too), so v1 include is the
     closest comparison to the classifier's include = task AND clarifying yes.
  v2 (items 101+): context / clarifying / kind, same as the classifier.

Usage:
    python src/eval_classifier.py results/classifier/<run>__dev.jsonl
    python src/eval_classifier.py results/classifier/<run>__test.jsonl --final
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HANDLABEL = Path("data/labels/handlabel.json")
HAND = Path("data/labels/hand_labels.jsonl")


def hand_view(r: dict) -> dict:
    """Normalize one hand label to: include, clarifying, context (v2 only), kind."""
    if r.get("codebook") == "v2":
        inc = r.get("context") == "task" and r.get("clarifying") == "yes"
        return {"include": inc, "clarifying": r.get("clarifying"), "context": r.get("context"), "kind": r.get("kind")}
    inc = r.get("clarifying") == "yes" and not r.get("no_request")
    kind = {"confusion": "couldnt_parse", "preference": "needs_details"}.get(r.get("kind"))
    return {"include": inc, "clarifying": r.get("clarifying"), "context": None, "kind_v1": kind,
            "no_request": r.get("no_request")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--show", action="store_true", help="print every item, not just disagreements")
    args = ap.parse_args()
    if "__dev" not in args.run.name and not args.final:
        raise SystemExit("Evaluating non-dev items requires --final (prompt must be locked).")

    meta = {m["moment_id"]: m for m in json.load(HANDLABEL.open())}
    hand: dict[tuple, dict] = {}
    for line in HAND.open():
        r = json.loads(line)
        hand[(r["labeler"], r["item"])] = r
    preds = [json.loads(l) for l in args.run.open()]
    preds = [p for p in preds if "error" not in p and p["moment_id"] in meta]

    stats = {}
    rows = []
    for p in preds:
        m = meta[p["moment_id"]]
        pinc = p["context"] == "task" and p["clarifying"] == "yes"
        row = {"item": m["item"], "pred": p, "pinc": pinc, "hand": {}}
        for lab in ("katya", "amber"):
            h = hand.get((lab, m["item"]))
            if not h:
                continue
            hv = hand_view(h)
            row["hand"][lab] = hv
            s = stats.setdefault(lab, {"n": 0, "inc_agree": 0, "tp": 0, "fp": 0, "fn": 0, "clar_n": 0, "clar_agree": 0})
            s["n"] += 1
            s["inc_agree"] += pinc == hv["include"]
            s["tp"] += pinc and hv["include"]
            s["fp"] += pinc and not hv["include"]
            s["fn"] += (not pinc) and hv["include"]
            if hv["clarifying"] in ("yes", "no"):
                s["clar_n"] += 1
                s["clar_agree"] += (p["clarifying"] == "yes") == (hv["clarifying"] == "yes")
        rows.append(row)

    print(f"{args.run.name}: {len(preds)} items with predictions")
    for lab, s in stats.items():
        prec = s["tp"] / max(s["tp"] + s["fp"], 1)
        rec = s["tp"] / max(s["tp"] + s["fn"], 1)
        print(f"  vs {lab:5} (n={s['n']}): include agree {s['inc_agree']}/{s['n']}"
              f"  | precision {prec:.0%} recall {rec:.0%}"
              f"  | clarifying y/n agree {s['clar_agree']}/{s['clar_n']}")

    print("\nitems where the classifier's include differs from at least one labeler:" if not args.show else "\nall items:")
    for r in sorted(rows, key=lambda r: r["item"]):
        differs = any(h["include"] != r["pinc"] for h in r["hand"].values())
        if not (differs or args.show):
            continue
        p = r["pred"]
        hs = "  ".join(f"{lab}={'IN' if h['include'] else 'out'}({h['clarifying']}{',nr' if h.get('no_request') else ''}{','+h['context'] if h.get('context') else ''})"
                       for lab, h in r["hand"].items())
        print(f"  item {r['item']:>3}: LLM={'IN' if r['pinc'] else 'out'}({p['context']},{p['clarifying']},{p['kind']})  {hs}")
        print(f"            reason: {p['reason']}")


if __name__ == "__main__":
    main()
