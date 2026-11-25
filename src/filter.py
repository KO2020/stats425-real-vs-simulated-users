"""Step 1, stage 1: rule-based filter for clarifying-question moments in WildChat.

Finds English conversations where an assistant message ends in "?" and uses
clarifying phrasing, keeps both replies and leavers (conversation ends on the
question), drops jailbreak prompts and non-English turns, and keeps at most one
moment per conversation (chosen at random with a fixed seed) so sampling stays
at the natural rate.

The LLM classifier (stage 2) and the ~300 sample come later; this writes the
candidate pool.

Usage:
    python src/filter.py data/raw/data/train-0000{0,1,2}-of-00014.parquet \
        --out data/candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd

SEED = 425

# Clarifying phrasing (from CLAUDE.md). Searched only in the tail of the
# message, where the question is, so "which" in the body of a long answer
# doesn't count.
CLARIFY_RE = re.compile(
    r"could you clarify|do you mean|\bwhich\b|what kind of|can you specify"
    r"|please provide|more details"
    # added after hand-label round 1 (common phrasing in true clarifying questions)
    r"|more context|more information",
    re.IGNORECASE,
)
TAIL_CHARS = 400

JAILBREAK_RE = re.compile(
    r"developer mode|\bDAN\b|do anything now|ignore all (the )?(previous )?instructions|jailbreak",
    re.IGNORECASE,
)

# Letters from scripts that signal a non-English turn (Cyrillic, CJK, Arabic, ...).
NON_LATIN_RE = re.compile(r"[Ѐ-ӿ؀-ۿ぀-ヿ一-鿿가-힯]")


# Credentials real users pasted into chats (WildChat doesn't scrub these).
# Masked so we never republish them; GitHub push protection also rejects them.
SECRET_RE = re.compile(
    r"sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}|AIza[0-9A-Za-z_-]{35}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}|hf_[A-Za-z0-9]{30,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
)


def scrub(text: str | None) -> str | None:
    return None if text is None else SECRET_RE.sub("[REDACTED_SECRET]", text)


def is_non_english(text: str, max_share: float = 0.2) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    return sum(bool(NON_LATIN_RE.match(ch)) for ch in letters) / len(letters) > max_share


def few_words(text: str) -> bool:
    """Flag (not drop) very short first messages; the LLM classifier decides
    whether they carry a real request or are gibberish like "Hsh"."""
    return len(re.findall(r"[A-Za-z]{2,}", text)) < 3


DROPS: dict[str, int] = {"question_answers_empty_message": 0, "no_nonempty_user_before": 0}


def moments_in(conv_hash: str, conv: list[dict]) -> list[dict]:
    """All candidate moments in one conversation."""
    if not conv or conv[0]["role"] != "user":
        return []
    # WildChat has empty user messages (someone hit Enter early). The "first
    # user message" is the first non-empty one; it's what minimal_goal uses.
    nonempty = [m["content"] for m in conv if m["role"] == "user" and m["content"].strip()]
    if not nonempty or JAILBREAK_RE.search(nonempty[0]):
        return []

    out = []
    for i, msg in enumerate(conv):
        if msg["role"] != "assistant":
            continue
        text = msg["content"].rstrip()
        if not text.endswith("?") or not CLARIFY_RE.search(text[-TAIL_CHARS:]):
            continue
        # A question replying to an empty message ("I need more details...")
        # is an Enter-too-early artifact, not a clarifying question about a request.
        if i == 0 or not conv[i - 1]["content"].strip():
            DROPS["question_answers_empty_message"] += 1
            continue
        before = [m["content"] for m in conv[:i] if m["role"] == "user" and m["content"].strip()]
        if not before:
            DROPS["no_nonempty_user_before"] += 1
            continue
        first_user = before[0]

        left = i == len(conv) - 1
        next_user = None if left else scrub(conv[i + 1]["content"])
        history = [{"role": m["role"], "content": scrub(m["content"])} for m in conv[: i + 1]]

        if any(is_non_english(m["content"]) for m in history[-2:]):
            continue
        if next_user is not None and is_non_english(next_user):
            continue

        out.append(
            {
                "moment_id": f"{conv_hash}_{i}",
                "conversation_hash": conv_hash,
                "turn_index": i,
                "history": history,
                "real_next_user": next_user,
                "real_first_user": scrub(first_user),
                "left": left,
                "short_first_user": few_words(first_user),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/candidates.jsonl"))
    args = ap.parse_args()

    stats = {"english_convos": 0, "convos_with_moment": 0, "all_moments": 0}
    kept = []

    for shard in args.shards:
        df = pd.read_parquet(shard, columns=["conversation_hash", "conversation", "language", "model", "turn"])
        df = df[df.language == "English"]
        stats["english_convos"] += len(df)
        for row in df.itertuples(index=False):
            ms = moments_in(row.conversation_hash, list(row.conversation))
            if not ms:
                continue
            stats["all_moments"] += len(ms)
            stats["convos_with_moment"] += 1
            # One per conversation (natural rate). Seeded per conversation so a
            # conversation's pick doesn't depend on what came before it in the file.
            pick = random.Random(f"{SEED}:{row.conversation_hash}").choice(ms)
            pick.update(model=row.model, turn=int(row.turn), shard=shard.name)
            kept.append(pick)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for m in kept:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    n_left = sum(m["left"] for m in kept)
    print(json.dumps({**stats, "dropped": DROPS}, indent=2))
    print(f"kept {len(kept)} moments -> {args.out}")
    print(f"left: {n_left} ({n_left / max(len(kept), 1):.1%}); "
          f"of those turn==1: {sum(m['left'] and m['turn'] == 1 for m in kept)}")
    print(f"short first message (flagged for classifier): {sum(m['short_first_user'] for m in kept)}")


if __name__ == "__main__":
    main()
