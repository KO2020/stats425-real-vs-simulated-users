"""Joint round 2 (batch 4, items 131-162): codebook v2 agreement and classifier check.

1. Katya vs Amber: percent agreement + Cohen's kappa (95% bootstrap CI) on
   include, context, clarifying, kind (both include), reply (both include, user replied).
   Compare with round 1 (src/agreement.py, results/agreement.json).
2. Classifier (classifier_v2 include + kind_v4) vs each labeler on the same items.
3. Hidden rejects: of the 7 items the classifier excluded, how many each labeler
   would include (what the classifier wrongly drops).

Usage:
    python src/agreement_round2.py [--items]   # --items lists every disagreement
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from agreement import boot_ci, kappa, pct, table

SEED = 425
BATCH = 4
HANDLABEL = Path("data/labels/handlabel.json")
HAND = Path("data/labels/hand_labels.jsonl")
POOL = Path("data/study_pool.jsonl")
OUT = Path("results/agreement_round2.json")


def include(r: dict) -> str:
    return "include" if r.get("context") == "task" and r.get("clarifying") == "yes" else "exclude"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", action="store_true")
    args = ap.parse_args()

    meta = {m["item"]: m for m in json.load(HANDLABEL.open()) if m["batch"] == BATCH}
    hand = {(r["labeler"], r["item"]): r for r in map(json.loads, HAND.open())}
    pool = {r["moment_id"]: r for r in map(json.loads, POOL.open())}
    items = sorted(i for i in meta if ("katya", i) in hand and ("amber", i) in hand)
    K = {i: hand["katya", i] for i in items}
    A = {i: hand["amber", i] for i in items}
    C = {}
    for i in items:
        p = pool[meta[i]["moment_id"]]
        C[i] = {"context": p["clf_context"], "clarifying": p["clf_clarifying"], "kind": p["clf_kind"]}
    rng = random.Random(SEED)
    out: dict = {}

    def report(key, title, ids, f, cats, x=K, y=A, xn="katya", yn="amber"):
        a = [f(x[i]) for i in ids]
        b = [f(y[i]) for i in ids]
        k = kappa(a, b)
        lo, hi = boot_ci(a, b, kappa, rng) if len(ids) > 1 else (float("nan"), float("nan"))
        p = pct(a, b)
        out[key] = dict(n=len(ids), pct_agree=round(p, 3), kappa=round(k, 3), kappa_ci95=[round(lo, 3), round(hi, 3)])
        print(f"\n== {title}  (n={len(ids)})")
        print(f"agree {p:.0%}   kappa {k:.2f}  [95% CI {lo:.2f}, {hi:.2f}]")
        print(table(a, b, cats).replace("katya \\ amber", f"{xn} \\ {yn}"))
        return [i for i, u, v in zip(ids, a, b) if u != v]

    print("######## 1. Katya vs Amber (codebook v2)")
    dis = {}
    dis["include"] = report("human_include", "include (task + clarifying)", items, include, ["include", "exclude"])
    dis["context"] = report("human_context", "context", items, lambda r: r.get("context") or "blank",
                            ["task", "not_task", "no_request"])
    both_task = [i for i in items if K[i]["context"] == A[i]["context"] == "task"]
    dis["clarifying"] = report("human_clarifying", "clarifying (both said task)", both_task,
                               lambda r: r.get("clarifying") or "blank", ["yes", "no", "unsure"])
    both_in = [i for i in items if include(K[i]) == include(A[i]) == "include"]
    dis["kind"] = report("human_kind", "kind (both include)", [i for i in both_in if K[i]["kind"] and A[i]["kind"]],
                         lambda r: r["kind"], ["couldnt_parse", "needs_details"])
    replied = [i for i in both_in if not meta[i]["left"]]
    dis["reply"] = report("human_reply", "reply (both include, user replied)", replied,
                          lambda r: r.get("reply") or "blank", ["answered_fully", "answered_partly", "ignored"])

    print("\n######## 2. Classifier vs each labeler")
    for lab, H in (("katya", K), ("amber", A)):
        report(f"clf_include_{lab}", f"include: {lab} vs classifier", items, include, ["include", "exclude"],
               x=H, y=C, xn=lab, yn="clf")
        ids = [i for i in items if include(H[i]) == "include" and C[i]["kind"] and H[i].get("kind")]
        report(f"clf_kind_{lab}", f"kind_v4: {lab} vs classifier (both include)", ids, lambda r: r["kind"],
               ["couldnt_parse", "needs_details"], x=H, y=C, xn=lab, yn="clf")

    print("\n######## 3. Hidden rejects (classifier excluded; labelers didn't know)")
    rej = [i for i in items if meta[i]["drawn_as"] == "excluded"]
    kept = [i for i in items if meta[i]["drawn_as"] == "included"]
    for lab, H in (("katya", K), ("amber", A)):
        n_in = sum(include(H[i]) == "include" for i in rej)
        n_kept_bad = sum(include(H[i]) == "exclude" for i in kept)
        print(f"  {lab}: would include {n_in}/{len(rej)} of the hidden rejects | "
              f"would exclude {n_kept_bad}/{len(kept)} of what the classifier kept")
        out[f"rejects_{lab}"] = {"wrongly_dropped": n_in, "n_rejects": len(rej),
                                 "junk_kept": n_kept_bad, "n_kept": len(kept)}

    notes = [(lab, i, H[i]["note"]) for lab, H in (("katya", K), ("amber", A)) for i in items if H[i].get("note")]
    if notes:
        print("\nnotes:")
        for lab, i, n in notes:
            print(f"  {lab} item {i}: {n[:160]}")

    OUT.parent.mkdir(exist_ok=True)
    json.dump(out, OUT.open("w"), indent=2)
    print(f"\nsaved {OUT}")

    if args.items:
        for name, ids in dis.items():
            print(f"\n--- Katya/Amber disagreements: {name} ({len(ids)})")
            for i in ids:
                k, a, c = K[i], A[i], C[i]
                print(f"  item {i} [{meta[i]['drawn_as']}]: katya={k['context']}/{k['clarifying']}/{k['kind']}/{k['reply']}"
                      f"  amber={a['context']}/{a['clarifying']}/{a['kind']}/{a['reply']}  clf={c['context']}/{c['clarifying']}/{c['kind']}")


if __name__ == "__main__":
    main()
