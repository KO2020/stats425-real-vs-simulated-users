"""Step 3: run CollabLLM's user simulator on the study moments.

For each moment in data/moments.jsonl, the simulator sees the real history up to
and including the assistant's clarifying question, and produces the next user
message (or CollabLLM's termination signal). Two conditions:

  full_goal     single_turn_prompt = the complete request, reconstructed by an
                LLM (prompts/goal_v1.txt) from the WHOLE real conversation
                (close to the paper, where the simulator knows the full request)
  minimal_goal  single_turn_prompt = the real first (non-empty) user message

Fidelity: uses CollabLLM's own prompt (USER_SIMULATOR_PROMPT), message
formatter (parse_messages), JSON extraction and termination signal, with its
defaults (temperature 1.0, max_tokens 1024). The only difference from
collabllm.modules.UserSimulator is that we keep the whole JSON (thought,
current_answer) instead of only `response`. task_desc follows CollabLLM's
dataset settings: writing -> "document editing", coding -> "code generation",
math -> "question answering".

Caches (never re-pay): results/goals/<prompt>__<model>/<moment>.json and
results/sim/<model>/<condition>/<moment>__s<k>.json. Writes one jsonl per
condition: results/sim/<model>__<condition>.jsonl.

Usage:
    python src/simulate.py --limit 10            # pilot: 10 moments x 2 conditions x 3 samples
    python src/simulate.py                       # all moments
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")
os.environ.setdefault("RUN_USER_DIR", str(Path.home() / ".cache" / "collabllm"))
import litellm  # noqa: E402
from collabllm.prompts import COLLABLLM_TERMINATION_SIGNAL, USER_SIMULATOR_PROMPT  # noqa: E402
from collabllm.utils.extract_json_reliable import extract_json  # noqa: E402
from collabllm.utils.template import parse_messages  # noqa: E402

from classify import clip  # noqa: E402

litellm.suppress_debug_info = True

# Module-level constants; centralized defaults
SIM_MODEL = "openai/gpt-4o-2024-08-06"
GOAL_MODEL = "openai/gpt-4o-mini-2024-07-18"
GOAL_PROMPT = Path("prompts/goal_v2.txt")
AFTER_MSGS = 4  # goal writer sees the conversation up to the question + this many later messages
MOMENTS = Path("data/moments.jsonl")
FULL = Path("data/full_conversations.jsonl")
RAW = sorted(Path("data/raw/data").glob("train-*.parquet"))
TASK_DESC = {"writing": "document editing", "coding": "code generation", "math": "question answering"}
CONDITIONS = ("full_goal", "minimal_goal")
NUM_RETRIES = 10


# ---------- full conversations (for goal reconstruction) ----------
def full_conversations(moments: list[dict]) -> dict[str, list[dict]]:
    """conversation_hash -> full conversation (role, content), scrubbed. Built once from raw shards."""
    need = {m["conversation_hash"] for m in moments}
    have = {}
    if FULL.exists():
        have = {r["conversation_hash"]: r["conversation"] for r in map(json.loads, FULL.open())}
    missing = need - set(have)
    if missing:
        import pandas as pd
        from filter import scrub
        for shard in RAW:
            df = pd.read_parquet(shard, columns=["conversation_hash", "conversation"])
            df = df[df.conversation_hash.isin(missing)]
            for row in df.itertuples(index=False):
                have[row.conversation_hash] = [{"role": m["role"], "content": scrub(m["content"])} for m in row.conversation]
            missing -= set(df.conversation_hash)
            if not missing:
                break
        if missing:
            raise SystemExit(f"{len(missing)} conversations not found in {len(RAW)} shards")
        with FULL.open("w") as f:
            for h, conv in have.items():
                f.write(json.dumps({"conversation_hash": h, "conversation": conv}, ensure_ascii=False) + "\n")
    return have


def render_full(conv: list[dict], question_index: int) -> str:
    """Up to the question plus AFTER_MSGS later messages: long WildChat
    conversations switch tasks, and the whole thing made the goal drift (goal_v1)."""
    out = []
    for i, m in enumerate(conv[: question_index + 1 + AFTER_MSGS]):
        out.append(f"--- {m['role'].upper()} ---\n{clip(m['content'].strip() or '[empty message]', 1500)}")
        if i == question_index:
            out.append("=== POINT OF INTEREST === (the assistant's clarifying question above)")
    return "\n\n".join(out)


def goal_for(m: dict, conv: list[dict], tmpl: str, cache: Path) -> dict:
    path = cache / f"{m['moment_id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    prompt = tmpl.replace("{conversation}", render_full(conv, m["turn_index"]))
    r = litellm.completion(model=GOAL_MODEL, messages=[{"role": "user", "content": prompt}],
                           temperature=0, max_tokens=1500, num_retries=5)
    rec = {"moment_id": m["moment_id"], "goal": r.choices[0].message.content.strip(),
           "usage": {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}}
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return rec


# ---------- simulator ----------
def cond_dir(condition: str) -> str:
    """full_goal results depend on the goal prompt version, so it's part of the cache path."""
    return f"{condition}__{GOAL_PROMPT.stem}" if condition == "full_goal" else condition


def simulate_one(m: dict, condition: str, k: int, single_turn_prompt: str, cache: Path, sim_prompt: str) -> dict:
    path = cache / cond_dir(condition) / f"{m['moment_id']}__s{k}.json"
    if path.exists():
        return json.loads(path.read_text())
    prompt = sim_prompt.format(
        task_desc=TASK_DESC[m["task_type"]],
        single_turn_prompt=single_turn_prompt,
        chat_history=parse_messages(m["history"], strip_sys_prompt=True),
        terminal_signal=COLLABLLM_TERMINATION_SIGNAL,
    )
    usage = {"in": 0, "out": 0}
    parsed, err = None, None
    for _ in range(NUM_RETRIES):  # same loop as collabllm UserSimulator.__call__
        try:
            r = litellm.completion(model=SIM_MODEL, messages=[{"role": "user", "content": prompt}],
                                   temperature=1.0, max_tokens=1024, num_retries=NUM_RETRIES)
        except Exception as e:  # rate limit / transient: back off
            err = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(10)
            continue
        usage["in"] += r.usage.prompt_tokens
        usage["out"] += r.usage.completion_tokens
        raw = r.choices[0].message.content
        try:
            d = extract_json(raw) if isinstance(raw, str) else raw
        except Exception as e:
            err = f"json: {e}"
            continue
        if isinstance(d, dict) and {"current_answer", "thought", "response"} <= d.keys():
            parsed = d
            break
        err = f"keys: {list(d) if isinstance(d, dict) else type(d)}"
    if parsed is None:
        return {"moment_id": m["moment_id"], "condition": condition, "sample": k, "error": err, "usage": usage}
    response = str(parsed["response"]).strip()
    rec = {
        "moment_id": m["moment_id"], "condition": condition, "sample": k, "model": SIM_MODEL,
        "task_type": m["task_type"],
        "response": response,
        "terminated": COLLABLLM_TERMINATION_SIGNAL in response,
        "thought": parsed.get("thought"), "current_answer": parsed.get("current_answer"),
        "usage": usage,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--sim-prompt", type=Path, default=None, help="persona prompt file; defaults to CollabLLM's USER_SIMULATOR_PROMPT")
    ap.add_argument("--moments", type=Path, default=MOMENTS, help="moments file to simulate on; defaults to the defined default in MOMENTS")
    args = ap.parse_args()

    sim_prompt = args.sim_prompt.read_text() if args.sim_prompt else USER_SIMULATOR_PROMPT
    persona_stem = args.sim_prompt.stem if args.sim_prompt else "default"

    moments = [json.loads(l) for l in args.moments.open()][: args.limit]
    run = f"{SIM_MODEL.replace('/', '_')}__{persona_stem}"
    sim_cache = Path("results/sim") / run
    goal_cache = Path("results/goals") / f"{GOAL_PROMPT.stem}__{GOAL_MODEL.replace('/', '_')}"
    goal_cache.mkdir(parents=True, exist_ok=True)

    goals = {}
    if "full_goal" in args.conditions:
        missing = [m for m in moments if not (goal_cache /
    f"{m['moment_id']}.json").exists()]
        convs = full_conversations(missing) if missing else {}
        tmpl = GOAL_PROMPT.read_text()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(goal_for, m,
    convs.get(m["conversation_hash"]), tmpl, goal_cache): m for m in
    moments}
            for f in as_completed(futs):
                g = f.result()
                goals[g["moment_id"]] = g["goal"]
        print(f"goals: {len(goals)}")

    for cond in args.conditions:
        jobs = []
        for m in moments:
            stp = goals[m["moment_id"]] if cond == "full_goal" else m["real_first_user"]
            jobs += [(m, cond, k, stp) for k in range(args.samples)]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            res = [f.result() for f in as_completed([ex.submit(simulate_one, *j, sim_cache, sim_prompt) for j in jobs])]
        order = {(m["moment_id"]): i for i, m in enumerate(moments)}
        res.sort(key=lambda r: (order[r["moment_id"]], r["sample"]))
        out = Path("results/sim") / f"{run}__{cond}.jsonl"
        with out.open("w") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ok = [r for r in res if "error" not in r]
        term = sum(r["terminated"] for r in ok)
        print(f"{cond}: {len(ok)}/{len(res)} ok, terminated {term}/{len(ok)} ({term / max(len(ok), 1):.0%}) -> {out}")
        tin = sum(r["usage"]["in"] for r in res)
        tout = sum(r["usage"]["out"] for r in res)
        print(f"  tokens (new calls only): {tin} in / {tout} out")
        for r in [r for r in res if "error" in r][:3]:
            print("  error:", r["moment_id"], r["error"])


if __name__ == "__main__":
    main()
