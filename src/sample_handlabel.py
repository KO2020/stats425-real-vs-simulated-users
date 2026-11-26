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

Batch 4 (items 131-162): the joint round (Katya + Amber), codebook v2.
    Drawn from data/study_pool.jsonl after the classifier: 25 moments it
    included + 7 it excluded, shuffled together so labelers can't tell which
    is which (`drawn_as` is kept in handlabel.json only, never on the page).
    Included items -> kappa and a fresh classifier check (incl. kind_v4);
    hidden rejects -> what the classifier wrongly drops. All test. Skips
    conversations in batches 1-3. Batch 3 (Katya only, in the end) stays as
    answer-key data.

Batch 5 (items 163-192): reply audit, Katya only, one question ("did the user
    answer what was asked, switch to a different request, or neither?").
    Re-shows held-out moments from batches 1-4 that have a real reply, chosen
    by the reply labeler v3's label so every category is checked: 10 switched,
    8 ignored, 12 answered (fully or partly), shuffled. The LLM label is kept
    in `drawn_as` (handlabel.json only, never on the page). moment_id gets a
    "#audit" suffix (`source_moment_id` / `audit_of` point to the original) and
    split is "audit", so scripts that look up the original items or load
    dev/test never pick these up.

Batch 6 (items 193-212): reply re-audit on the narrowed population, Katya only,
    same one question as batch 5. 20 replied `collab_like` moments drawn
    uniformly (not stratified, so agreement directly estimates reliability in
    the study population), skipping hand-labeled conversations and the study
    sample (data/moments.jsonl). split "audit"; "#audit" moment_id suffix.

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
SEED_BATCH4 = 428
N_BATCH4_IN = 25
N_BATCH4_OUT = 7

SEED_BATCH5 = 431
N_BATCH5 = {"switched": 10, "ignored": 8, "answered": 12}
REPLY_V3_TEST = Path("results/labeler/reply_v3__openai_gpt-4o-mini-2024-07-18__test.jsonl")
SEED_BATCH6 = 432
N_BATCH6 = 20
STUDY = Path("data/moments.jsonl")

CANDIDATES = Path("data/candidates_v1.jsonl")   # batches 1-2
CANDIDATES_V2 = Path("data/candidates.jsonl")   # batch 3
STUDY_POOL = Path("data/study_pool.jsonl")      # batch 4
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

    # Batch 4: joint round from the classified study pool, hidden rejects mixed in.
    seen |= {m["conversation_hash"] for m in b3}
    pool = [json.loads(line) for line in STUDY_POOL.open()]
    # only the original pool (shards 0-2): rows from later pools must not change this draw
    pool = [m for m in pool if m.get("pool", "pool") == "pool" and m["conversation_hash"] not in seen]
    rng4 = random.Random(SEED_BATCH4)
    b4 = rng4.sample([m for m in pool if m["included"]], N_BATCH4_IN) \
        + rng4.sample([m for m in pool if not m["included"]], N_BATCH4_OUT)
    rng4.shuffle(b4)
    start = len(out)
    out += [dict(record(start + k + 1, m, 4, "test"), drawn_as="included" if m["included"] else "excluded")
            for k, m in enumerate(b4)]

    # Batch 5: reply audit of held-out items, stratified by the v3 labeler's call.
    llm = {r["key"]: r["reply"] for r in map(json.loads, REPLY_V3_TEST.open()) if "reply" in r}
    by_id = {o["moment_id"]: o for o in out if o["split"] == "test" and not o["left"]}
    groups: dict[str, list] = {"switched": [], "ignored": [], "answered": []}
    for mid in sorted(llm):
        if mid in by_id:
            g = llm[mid] if llm[mid] in ("switched", "ignored") else "answered"
            groups[g].append(by_id[mid])
    rng5 = random.Random(SEED_BATCH5)
    b5 = []
    for g, n in N_BATCH5.items():
        b5 += [(g, o) for o in rng5.sample(groups[g], n)]
    rng5.shuffle(b5)
    start = len(out)
    for k, (g, o) in enumerate(b5):
        rec = record(start + k + 1, o, 5, "audit")
        rec.update(moment_id=o["moment_id"] + "#audit", source_moment_id=o["moment_id"],
                   audit_of=o["item"], drawn_as=g)
        out.append(rec)

    # Batch 6: re-audit on the narrowed (collab_like) population, uniform draw.
    seen |= {m["conversation_hash"] for m in b4}
    study = {json.loads(l)["conversation_hash"] for l in STUDY.open()}
    full_pool = [json.loads(line) for line in STUDY_POOL.open()]
    cand6 = [m for m in full_pool if m["collab_like"] and not m["left"]
             and m["conversation_hash"] not in seen and m["conversation_hash"] not in study]
    b6 = random.Random(SEED_BATCH6).sample(cand6, N_BATCH6)
    start = len(out)
    for k, m in enumerate(b6):
        rec = record(start + k + 1, m, 6, "audit")
        rec.update(moment_id=m["moment_id"] + "#audit", source_moment_id=m["moment_id"])
        out.append(rec)

    OUT_FULL.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, OUT_FULL.open("w"), ensure_ascii=False)

    # Page copy: one record per line, no split or drawn_as, "<" escaped.
    page = [{k: v for k, v in o.items() if k not in ("split", "drawn_as", "audit_of", "source_moment_id")}
            for o in out]
    OUT_PAGE.parent.mkdir(parents=True, exist_ok=True)
    OUT_PAGE.write_text(
        "[\n"
        + ",\n".join(json.dumps(p, ensure_ascii=False).replace("<", "\\u003c") for p in page)
        + "\n]\n"
    )

    for b in (1, 2, 3, 4, 5, 6):
        xs = [o for o in out if o["batch"] == b]
        print(f"batch {b}: {len(xs)} moments ({sum(o['left'] for o in xs)} left), "
              f"{sum(o['split'] == 'dev' for o in xs)} dev / {sum(o['split'] == 'test' for o in xs)} test")


if __name__ == "__main__":
    main()
