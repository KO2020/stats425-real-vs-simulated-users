"""Reply audit (batch 5): Katya's blind answered/switched/ignored vs reply labeler v3.

The audit drew items by the labeler's own call (10 switched, 8 ignored,
12 answered), so raw agreement over-represents the rare categories. Two views:
  - per category: of the items the labeler put in each category, how many
    Katya agrees with (precision), and the full 3x3 table
  - reweighted agreement: each stratum weighted by how often the labeler uses
    that category on all held-out items, so it estimates agreement on a
    typical held-out reply

Items whose clarifying question replies to an empty user message are dropped:
the v2 filter excludes those moments from the study.

Usage:
    python src/eval_audit.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from agreement import kappa, pct, table

HANDLABEL = Path("data/labels/handlabel.json")
HAND = Path("data/labels/hand_labels.jsonl")
V3_TEST = Path("results/labeler/reply_v3__openai_gpt-4o-mini-2024-07-18__test.jsonl")
OUT = Path("results/audit_reply_v3.json")
CATS = ["answered", "switched", "ignored"]


def main() -> None:
    meta = {m["item"]: m for m in json.load(HANDLABEL.open()) if m["batch"] == 5}
    hand = {r["item"]: r for r in map(json.loads, HAND.open()) if r["labeler"] == "katya" and r["item"] in meta}
    valid = {i for i, m in meta.items() if len(m["history"]) > 1 and m["history"][-2]["content"].strip()}
    dropped = sorted(set(meta) - valid)
    items = sorted(i for i in valid if hand.get(i, {}).get("audit"))

    llm = [meta[i]["drawn_as"] for i in items]
    kat = [hand[i]["audit"] for i in items]
    print(f"audit items: {len(meta)}; dropped (question replies to an empty message): {dropped}; used: {len(items)}")
    print(f"\nraw agree {pct(kat, llm):.0%}  kappa {kappa(kat, llm):.2f}  (n={len(items)}, stratified sample)")
    print(table(kat, llm, CATS).replace("katya \\ amber", "katya \\ LLM"))

    # precision per LLM category, and reweighting by the LLM's category mix on all held-out items
    mix = Counter({"answered_fully": "answered", "answered_partly": "answered"}.get(r["reply"], r["reply"])
                  for r in map(json.loads, V3_TEST.open()) if "reply" in r)
    total = sum(mix.values())
    out = {"n": len(items), "dropped_empty": dropped, "raw_agree": round(pct(kat, llm), 3),
           "kappa": round(kappa(kat, llm), 3), "per_category": {}}
    weighted = 0.0
    print("\nper LLM category (precision = Katya agrees):")
    for c in CATS:
        idx = [k for k, x in enumerate(llm) if x == c]
        agree = sum(kat[k] == c for k in idx)
        prec = agree / len(idx) if idx else float("nan")
        w = mix[c] / total
        weighted += w * prec
        katya_said = dict(Counter(kat[k] for k in idx))
        print(f"  LLM={c:9} n={len(idx):2}  Katya agrees {agree}/{len(idx)} ({prec:.0%})  Katya said {katya_said}"
              f"  | share of held-out: {w:.0%}")
        out["per_category"][c] = {"n": len(idx), "agree": agree, "precision": round(prec, 3),
                                  "katya_said": katya_said, "heldout_share": round(w, 3)}
    out["reweighted_agree"] = round(weighted, 3)
    print(f"\nreweighted agreement (typical held-out reply): {weighted:.0%}")

    print("\ndisagreements:")
    for k, i in enumerate(items):
        if kat[k] != llm[k]:
            m = meta[i]
            print(f"  item {i} (orig {m['audit_of']}): katya={kat[k]}  LLM={llm[k]}")
            print(f"     Q: ...{m['history'][-1]['content'][-110:]!r}")
            print(f"     REPLY: {(m['real_next_user'] or '')[:130]!r}")
    OUT.parent.mkdir(exist_ok=True)
    json.dump(out, OUT.open("w"), indent=2)
    print(f"\nsaved {OUT}")


AUDIT2_LLM = Path("results/labeler/reply_v3__openai_gpt-4o-mini-2024-07-18__audit2_input.jsonl")
OUT2 = Path("results/audit2_reply_v3.json")


def main_batch6() -> None:
    """Re-audit on the narrowed (collab_like) population: uniform draw, so raw
    agreement estimates reliability directly (no reweighting)."""
    meta = {m["item"]: m for m in json.load(HANDLABEL.open()) if m["batch"] == 6}
    hand = {r["item"]: r for r in map(json.loads, HAND.open()) if r["labeler"] == "katya" and r["item"] in meta}
    to3 = {"answered_fully": "answered", "answered_partly": "answered"}
    llm_by = {r["key"]: to3.get(r["reply"], r["reply"]) for r in map(json.loads, AUDIT2_LLM.open()) if "reply" in r}
    items = sorted(i for i in meta if hand.get(i, {}).get("audit"))
    kat = [hand[i]["audit"] for i in items]
    llm = [llm_by[meta[i]["source_moment_id"]] for i in items]
    bin_k = ["answered" if x == "answered" else "not" for x in kat]
    bin_l = ["answered" if x == "answered" else "not" for x in llm]
    print(f"re-audit (batch 6, collab_like, uniform): n={len(items)}")
    print(f"3-way: agree {pct(kat, llm):.0%}  kappa {kappa(kat, llm):.2f}")
    print(f"answered vs not: agree {pct(bin_k, bin_l):.0%}  kappa {kappa(bin_k, bin_l):.2f}")
    print(table(kat, llm, CATS).replace("katya \\ amber", "katya \\ LLM"))
    print(f"Katya's mix: {dict(Counter(kat))} | LLM's mix: {dict(Counter(llm))}")
    for k, i in enumerate(items):
        if kat[k] != llm[k]:
            m = meta[i]
            print(f"  item {i}: katya={kat[k]}  LLM={llm[k]}")
            print(f"     Q: ...{m['history'][-1]['content'][-110:]!r}")
            print(f"     REPLY: {(m['real_next_user'] or '')[:130]!r}")
    json.dump({"n": len(items), "agree3": round(pct(kat, llm), 3), "kappa3": round(kappa(kat, llm), 3),
               "agree_bin": round(pct(bin_k, bin_l), 3), "kappa_bin": round(kappa(bin_k, bin_l), 3),
               "katya_mix": dict(Counter(kat)), "llm_mix": dict(Counter(llm))}, OUT2.open("w"), indent=2)
    print(f"saved {OUT2}")


if __name__ == "__main__":
    import sys
    main_batch6() if "--batch6" in sys.argv else main()
