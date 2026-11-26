"""Step 1, stage 2: LLM classifier for candidate moments (codebook v2).

For each moment, asks the model: context (task / not_task / no_request),
is the last assistant message a clarifying question, and if so which kind
(couldnt_parse / needs_details).

The model sees the conversation up to and including the assistant's question,
NOT the user's reply. Selecting moments on the reply would bias the reply
distribution we're trying to measure (e.g. dropping moments whose reply looks
like gibberish would understate "ignored").

Every response is cached at results/classifier/<prompt>__<model>/<moment_id>.json,
so reruns never re-pay and a changed prompt gets its own cache.

Usage:
    python src/classify.py --items dev                 # 20 dev items (prompt writing)
    python src/classify.py --items dev --limit 3       # pilot
    python src/classify.py --items test --final        # held-out, once the prompt is locked
    python src/classify.py --items pool --final        # all of data/candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")
import litellm  # noqa: E402  (after env is loaded)

litellm.suppress_debug_info = True

# Gemini free tier is 20 requests/model/day, too few; see CLAUDE.md.
DEFAULT_MODEL = "openai/gpt-4o-mini-2024-07-18"
DEFAULT_PROMPT = Path("prompts/classifier_v1.txt")
HANDLABEL = Path("data/labels/handlabel.json")
POOL = Path("data/candidates.jsonl")
OUT_ROOT = Path("results/classifier")

CONTEXTS = {"task", "not_task", "no_request"}
CLARIFYING = {"yes", "no", "unsure"}
KINDS = {"couldnt_parse", "needs_details", None}

MAX_MSG = 1500          # chars per message before eliding the middle
MAX_LAST = 2000         # assistant question: keep its end, where the question is
KEEP_TAIL_MSGS = 6      # long conversations: first user msg + last N messages


def clip(text: str, n: int) -> str:
    if len(text) <= n:
        return text
    half = n // 2
    return f"{text[:half]}\n[... {len(text) - n} characters omitted ...]\n{text[-half:]}"


def clip_end(text: str, n: int) -> str:
    if len(text) <= n:
        return text
    return f"[... {len(text) - n} characters omitted ...]\n{text[-n:]}"


def render(history: list[dict]) -> str:
    """Conversation text the model sees. Up to the assistant's question only."""
    msgs = list(enumerate(history))
    if len(history) > KEEP_TAIL_MSGS + 1:
        first = next(((i, m) for i, m in msgs if m["role"] == "user" and m["content"].strip()), msgs[0])
        tail = msgs[-KEEP_TAIL_MSGS:]
        omitted = len(history) - KEEP_TAIL_MSGS - 1
        msgs = [first, (None, {"role": "note", "content": f"[{omitted} earlier messages omitted]"})] + tail
    lines = []
    for i, m in msgs:
        if m["role"] == "note":
            lines.append(m["content"])
            continue
        last = i == len(history) - 1
        text = m["content"].strip() or "[empty message]"
        text = clip_end(text, MAX_LAST) if last else clip(text, MAX_MSG)
        who = "ASSISTANT (last message, the one to judge)" if last else m["role"].upper()
        lines.append(f"--- {who} ---\n{text}")
    return "\n\n".join(lines)


def parse(raw: str) -> dict:
    m = re.search(r"\{[\s\S]*\}", raw or "")
    if not m:
        raise ValueError("no JSON object in response")
    d = json.loads(m.group(0))
    ctx, clar, kind = d.get("context"), d.get("clarifying"), d.get("kind")
    if kind in ("null", ""):
        kind = None
    if ctx not in CONTEXTS or clar not in CLARIFYING or kind not in KINDS:
        raise ValueError(f"invalid labels: {d}")
    if clar != "yes":
        kind = None
    return {"context": ctx, "clarifying": clar, "kind": kind, "reason": d.get("reason", "")}


def parse_kind(raw: str) -> dict:
    """Kind-only prompts (prompts/kind_*.txt): include/exclude stays with the locked full prompt."""
    m = re.search(r"\{[\s\S]*\}", raw or "")
    if not m:
        raise ValueError("no JSON object in response")
    d = json.loads(m.group(0))
    if d.get("kind") not in ("couldnt_parse", "needs_details"):
        raise ValueError(f"invalid kind: {d}")
    return {"kind": d["kind"], "reason": d.get("reason", "")}


TASK_TYPES = {"writing", "coding", "math", "factual_qa", "other"}


def parse_task(raw: str) -> dict:
    """Task-type prompts (prompts/task_type_*.txt)."""
    m = re.search(r"\{[\s\S]*\}", raw or "")
    if not m:
        raise ValueError("no JSON object in response")
    d = json.loads(m.group(0))
    if d.get("task_type") not in TASK_TYPES:
        raise ValueError(f"invalid task_type: {d}")
    return {"task_type": d["task_type"], "reason": d.get("reason", "")}


PARSERS = {"full": parse, "kind": parse_kind, "task": parse_task}


def classify_one(moment: dict, prompt_tmpl: str, model: str, cache_dir: Path, mode: str = "full") -> dict:
    path = cache_dir / f"{moment['moment_id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    prompt = prompt_tmpl.replace("{conversation}", render(moment["history"]))
    last_err = None
    for attempt in range(5):
        try:
            r = litellm.completion(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=4096,  # Flash spends output tokens on thinking
                response_format={"type": "json_object"},
            )
            raw = r.choices[0].message.content
            rec = {
                "moment_id": moment["moment_id"],
                "model": model,
                "prompt": cache_dir.name.split("__")[0],
                **PARSERS[mode](raw),
                "raw": raw,
                "usage": {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens},
            }
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
            return rec
        except Exception as e:  # rate limits, overload, bad JSON: back off and retry
            last_err = e
            time.sleep(min(60, 4 * 2**attempt))
    return {"moment_id": moment["moment_id"], "error": f"{type(last_err).__name__}: {str(last_err)[:200]}"}


def load_items(which: str, pool: Path = POOL) -> list[dict]:
    if which == "pool":
        return [json.loads(l) for l in pool.open()]
    items = json.load(HANDLABEL.open())
    if which == "dev":
        return [x for x in items if x["split"] == "dev"]
    if which == "test":
        return [x for x in items if x["split"] == "test"]
    raise SystemExit(f"unknown --items {which}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", choices=["dev", "test", "pool"], required=True)
    ap.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--final", action="store_true",
                    help="required for test/pool: the prompt must be locked first")
    ap.add_argument("--mode", choices=["full", "kind", "task"], default="full",
                    help="kind / task: kind-only or task-type prompt, run on moments a full run already included")
    ap.add_argument("--only-included", type=Path,
                    help="full-run results file; keep only moments it included (task + clarifying)")
    ap.add_argument("--ids", type=Path, help="file of moment_ids (one per line) to restrict to")
    ap.add_argument("--pool", type=Path, default=POOL,
                    help="candidate file for --items pool (default data/candidates.jsonl; "
                         "other files get their own output name, e.g. __candidates_extra.jsonl)")
    args = ap.parse_args()
    if args.items != "dev" and not args.final:
        raise SystemExit("Refusing to run on test/pool without --final: lock the prompt on dev first.")
    need = {"gemini/": "GEMINI_API_KEY", "openai/": "OPENAI_API_KEY"}
    for prefix, var in need.items():
        if args.model.startswith(prefix) and var not in os.environ:
            raise SystemExit(f"{var} missing: put it in .env at the project root.")

    items = load_items(args.items, args.pool)
    if args.only_included:
        keep = {r["moment_id"] for r in map(json.loads, args.only_included.open())
                if r.get("context") == "task" and r.get("clarifying") == "yes"}
        items = [m for m in items if m["moment_id"] in keep]
    if args.ids:
        keep = {l.strip() for l in args.ids.open() if l.strip()}
        items = [m for m in items if m["moment_id"] in keep]
    items = items[: args.limit]
    tmpl = args.prompt.read_text()
    run = f"{args.prompt.stem}__{args.model.replace('/', '_')}"
    cache_dir = OUT_ROOT / run
    cache_dir.mkdir(parents=True, exist_ok=True)

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(classify_one, m, tmpl, args.model, cache_dir, args.mode) for m in items]
        for i, f in enumerate(as_completed(futs), 1):
            results.append(f.result())
            if i % 25 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)}", flush=True)

    order = {m["moment_id"]: k for k, m in enumerate(items)}
    results.sort(key=lambda r: order[r["moment_id"]])
    name = args.items if (args.items != "pool" or args.pool == POOL) else args.pool.stem
    out = OUT_ROOT / f"{run}__{name}.jsonl"
    with out.open("w") as f:
        for r in results:
            f.write(json.dumps({k: v for k, v in r.items() if k != "raw"}, ensure_ascii=False) + "\n")

    errs = [r for r in results if "error" in r]
    tok_in = sum(r.get("usage", {}).get("in", 0) for r in results)
    tok_out = sum(r.get("usage", {}).get("out", 0) for r in results)
    print(f"done: {len(results) - len(errs)} ok, {len(errs)} errors -> {out}")
    print(f"tokens this run (uncached only count once): {tok_in} in / {tok_out} out")
    for r in errs[:5]:
        print("  error:", r["moment_id"], r["error"])


if __name__ == "__main__":
    main()
