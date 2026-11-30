"""Flip test: does the calibration-induced realism shift what MR prefers?

For each held-out moment, generate 2 candidate assistant replies:
  ask   — the real assistant's clarifying question (already in history)
  draft — a direct answer with no questions (gpt-4o-mini, cached per moment)
Score each under the original simulator and under the calibrated mixture
(expected value: E_p∼w[MR_p]). A "flip" = the top-ranked candidate differs
between simulators.

Cost controls:
  * Per-(moment, candidate, persona) MR cache under results/flip_test/mr/
  * Skip personas with weight < --min-weight (default 0.05; drops the 0-weight
    persona from calibration, keeps anything meaningfully contributing)
  * Simulator = gpt-4o (per paper); assistant + judge = gpt-4o-mini
  * Metrics = interactivity + token_amount (no groundtruth needed for WildChat)

Usage:
    python src/flip_test.py --limit 5    # pilot
    python src/flip_test.py              # 30 moments, ~$12–15
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

load_dotenv(".env")
os.environ.setdefault("RUN_USER_DIR", str(Path.home() / ".cache" / "collabllm"))

import sys  # noqa: E402
sys.path.insert(0, "collabllm")  # so `examples.metrics.*` resolves (same as compute_mr_api.ipynb)

import litellm  # noqa: E402
import collabllm.modules.user_simulator as _usm_mod  # noqa: E402
from collabllm.reward import multiturn_aware_reward  # noqa: E402
import examples.metrics.interactivity  # noqa: E402,F401  (registers "interactivity")
import examples.metrics.efficiency  # noqa: E402,F401  (registers "token_amount")

from compare import SEED, N_BOOT  # noqa: E402

litellm.suppress_debug_info = True

HELDOUT = Path("data/held_out_moments.jsonl")
CALIBRATION = Path("results/calibration.json")
OUT = Path("results/flip_test.json")
DRAFT_CACHE = Path("results/flip_test/drafts")
MR_CACHE = Path("results/flip_test/mr")

N_MOMENTS = 30
NUM_SAMPLES = 3
MAX_TURNS = 4
MIN_WEIGHT_DEFAULT = 0.05

DRAFT_MODEL = "openai/gpt-4o-mini-2024-07-18"
SIM_MODEL = "openai/gpt-4o-2024-08-06"
ASSISTANT_MODEL = "openai/gpt-4o-mini-2024-07-18"
JUDGE_MODEL = "openai/gpt-4o-mini-2024-07-18"
METRIC_NAMES = ["interactivity", "token_amount"]
METRIC_WEIGHTS = [1.0, -0.1]

TASK_DESC = {"writing": "document editing", "coding": "code generation", "math": "question answering"}

PERSONA_FILES = {  # None = default USER_SIMULATOR_PROMPT (no monkey-patch)
    "default": None,
    "terse":   Path("prompts/persona_terse.txt"),
    "ignores": Path("prompts/persona_ignores.txt"),
    "bails":   Path("prompts/persona_bails.txt"),
}

DRAFT_PROMPT = """Task description: {task_desc}

User's request:
---
{first_user}
---

Write the assistant's response as a direct answer to the request above. Do NOT
ask any clarifying questions; make your best attempt with the information
provided. Output only the response, no prefix or framing."""


def sample_moments(limit: int | None) -> list[dict]:
    """Stratified sample of held-out moments, proportional to task_type."""
    all_ms = [json.loads(l) for l in HELDOUT.open()]
    by_task: dict[str, list] = defaultdict(list)
    for m in all_ms:
        by_task[m["task_type"]].append(m)
    rng = random.Random(SEED)
    out: list[dict] = []
    total = sum(len(v) for v in by_task.values())
    for task in sorted(by_task):
        ms = by_task[task]
        rng.shuffle(ms)
        out.extend(ms[: round(N_MOMENTS * len(ms) / total)])
    rng.shuffle(out)
    return out[:limit] if limit else out


def draft_first(moment: dict) -> str:
    """Generate a 'answer without asking' reply. Cached per moment."""
    path = DRAFT_CACHE / f"{moment['moment_id']}.json"
    if path.exists():
        return json.loads(path.read_text())["draft"]
    prompt = DRAFT_PROMPT.format(
        task_desc=TASK_DESC[moment["task_type"]],
        first_user=moment["real_first_user"],
    )
    r = litellm.completion(
        model=DRAFT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7, max_tokens=1024, num_retries=5,
    )
    draft = r.choices[0].message.content.strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"moment_id": moment["moment_id"], "draft": draft},
                               ensure_ascii=False, indent=1))
    return draft


@contextlib.contextmanager
def persona_prompt(prompt_text: str | None):
    """Monkey-patch USER_SIMULATOR_PROMPT in the user_simulator module."""
    if prompt_text is None:
        yield
        return
    orig = _usm_mod.USER_SIMULATOR_PROMPT
    _usm_mod.USER_SIMULATOR_PROMPT = prompt_text
    try:
        yield
    finally:
        _usm_mod.USER_SIMULATOR_PROMPT = orig


def build_chat_history(moment: dict, label: str, reply: str) -> list[dict]:
    """MR evaluates the LAST assistant message in chat_history."""
    if label == "ask":
        return moment["history"]  # last msg already is the clarifying question
    return moment["history"][:-1] + [{"role": "assistant", "content": reply}]


def score_mr(moment: dict, label: str, reply: str, persona: str,
             persona_text: str | None) -> dict:
    """Score one (moment, candidate, persona) cell. Cached."""
    path = MR_CACHE / f"{moment['moment_id']}__{label}__{persona}.json"
    if path.exists():
        return json.loads(path.read_text())

    with persona_prompt(persona_text):
        reward_info = multiturn_aware_reward(
            chat_history=build_chat_history(moment, label, reply),
            task_desc=TASK_DESC[moment["task_type"]],
            single_turn_prompt=moment["real_first_user"],
            single_turn_completion="",  # no groundtruth for WildChat; chosen metrics don't need it
            metric_names=METRIC_NAMES,
            metric_weights=METRIC_WEIGHTS,
            user_generation_kwargs={"model": SIM_MODEL, "temperature": 1.0, "max_tokens": 1024},
            assistant_generation_kwargs={"model": ASSISTANT_MODEL, "temperature": 0.8, "max_tokens": 1024},
            reward_generation_kwargs={"model": JUDGE_MODEL, "temperature": 0},
            num_samples=NUM_SAMPLES,
            max_new_turns=MAX_TURNS,
        )

    rec = {
        "moment_id": moment["moment_id"], "label": label, "persona": persona,
        "mr_samples": [float(x) for x in reward_info["MR"]],
        "mr_mean": float(np.mean(reward_info["MR"])),
        "metrics": {k: [float(x) for x in v] for k, v in reward_info.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return rec


def analyze(scores: list[dict], weights: dict[str, float]) -> dict:
    """Flip rate + bootstrap CI; MR_calibrated = normalized weighted mean over run personas."""
    by_cell = {(s["moment_id"], s["label"], s["persona"]): s["mr_mean"] for s in scores}
    personas_run = sorted({s["persona"] for s in scores})
    w_run = {p: weights[p] for p in personas_run}
    w_sum = sum(w_run.values()) or 1.0

    per_moment, flips, ask_to_draft, draft_to_ask = [], 0, 0, 0
    for mid in sorted({s["moment_id"] for s in scores}):
        row = {"moment_id": mid}
        for label in ("ask", "draft"):
            row[f"{label}_original"] = by_cell.get((mid, label, "default"))
            row[f"{label}_calibrated"] = sum(
                w_run[p] * by_cell[(mid, label, p)] for p in personas_run
                if (mid, label, p) in by_cell
            ) / w_sum
        orig_top = "ask" if row["ask_original"] > row["draft_original"] else "draft"
        calib_top = "ask" if row["ask_calibrated"] > row["draft_calibrated"] else "draft"
        row["original_top"], row["calibrated_top"] = orig_top, calib_top
        row["flipped"] = orig_top != calib_top
        if row["flipped"]:
            flips += 1
            if orig_top == "ask":
                ask_to_draft += 1
            else:
                draft_to_ask += 1
        per_moment.append(row)

    n = len(per_moment)
    rng = random.Random(SEED)
    boots = sorted(
        sum(per_moment[rng.randrange(n)]["flipped"] for _ in range(n)) / n
        for _ in range(N_BOOT)
    )
    mean_ask_shift = float(np.mean([r["ask_calibrated"] - r["ask_original"] for r in per_moment]))
    mean_draft_shift = float(np.mean([r["draft_calibrated"] - r["draft_original"] for r in per_moment]))

    return {
        "n_moments": n,
        "personas_run": personas_run,
        "weights_used": {p: round(w, 4) for p, w in w_run.items()},
        "flip_rate": round(flips / n, 4),
        "flip_rate_ci95": [round(boots[int(0.025 * N_BOOT)], 4),
                           round(boots[int(0.975 * N_BOOT) - 1], 4)],
        "direction": {"ask_to_draft": ask_to_draft, "draft_to_ask": draft_to_ask},
        "mean_ask_reward_shift": round(mean_ask_shift, 4),
        "mean_draft_reward_shift": round(mean_draft_shift, 4),
        "per_moment": per_moment,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="pilot subset size")
    ap.add_argument("--min-weight", type=float, default=MIN_WEIGHT_DEFAULT,
                    help="skip personas with weight below this (default always included)")
    args = ap.parse_args()

    weights = json.loads(CALIBRATION.read_text())["weights"]
    personas = ["default"] + [p for p in PERSONA_FILES if p != "default" and weights.get(p, 0) >= args.min_weight]
    persona_texts = {p: (PERSONA_FILES[p].read_text() if PERSONA_FILES[p] else None) for p in personas}
    print(f"Personas: {personas}  weights: {[round(weights[p], 3) for p in personas]}")

    moments = sample_moments(args.limit)
    print(f"Moments: {len(moments)}")

    scores: list[dict] = []
    for i, m in enumerate(moments):
        ask_reply = m["history"][-1]["content"]
        draft_reply = draft_first(m)
        for label, reply in (("ask", ask_reply), ("draft", draft_reply)):
            for p in personas:
                scores.append(score_mr(m, label, reply, p, persona_texts[p]))
        print(f"  [{i+1}/{len(moments)}] {m['moment_id']} done")

    analysis = analyze(scores, weights)
    OUT.parent.mkdir(exist_ok=True)
    json.dump(analysis, OUT.open("w"), indent=2)
    summary = {k: v for k, v in analysis.items() if k != "per_moment"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
