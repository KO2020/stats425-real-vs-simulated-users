"""Step 2: LLM reply labeler (answered_fully / answered_partly / switched / ignored).

The main outcome merges answered_fully + answered_partly into `answered`:
answered / switched / ignored / left (see CLAUDE.md decisions); `left`
(no reply) is never sent to the model.
The same labeler, unchanged, labels the real replies and the simulator replies.

Inputs (--items):
  dev / test  hand-labeled moments (data/labels/handlabel.json) with a reply,
              for checking the labeler against Katya's and Amber's labels
  study       real replies in data/moments.jsonl (non-left)
  --input F   any jsonl of {"key", "history", "reply"} (e.g. simulator output)

Cached at results/labeler/<prompt>__<model>/<key>.json.

Usage:
    python src/label_replies.py --items dev
    python src/label_replies.py --items test --final
    python src/label_replies.py --items study --final
    python src/label_replies.py --input results/sim/....jsonl --final
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")
import litellm  # noqa: E402

from classify import render  # same conversation rendering as the classifier

litellm.suppress_debug_info = True

DEFAULT_MODEL = "openai/gpt-4o-mini-2024-07-18"
DEFAULT_PROMPT = Path("prompts/reply_v3.txt")
HANDLABEL = Path("data/labels/handlabel.json")
MOMENTS = Path("data/moments.jsonl")
OUT_ROOT = Path("results/labeler")
# v1/v2 prompts: fully / partly / ignored. v3 adds "switched" (dropped the
# question for a different request): main outcome answered / switched / ignored / left.
REPLIES = {"answered_fully", "answered_partly", "switched", "ignored"}
MAX_REPLY = 2500


def collapse(r: str | None) -> str | None:
    return {"answered_fully": "answered", "answered_partly": "answered"}.get(r, r)


def parse(raw: str) -> dict:
    m = re.search(r"\{[\s\S]*\}", raw or "")
    if not m:
        raise ValueError("no JSON object in response")
    d = json.loads(m.group(0))
    if d.get("reply") not in REPLIES:
        raise ValueError(f"invalid reply label: {d}")
    return {"reply": d["reply"], "reason": d.get("reason", "")}


def label_one(rec: dict, tmpl: str, model: str, cache_dir: Path) -> dict:
    path = cache_dir / f"{rec['key']}.json"
    if path.exists():
        return json.loads(path.read_text())
    reply = rec["reply"].strip() or "[empty message]"
    if len(reply) > MAX_REPLY:
        reply = reply[: MAX_REPLY // 2] + f"\n[... {len(reply) - MAX_REPLY} characters omitted ...]\n" + reply[-MAX_REPLY // 2:]
    prompt = tmpl.replace("{conversation}", render(rec["history"])).replace("{reply}", reply)
    err = None
    for attempt in range(5):
        try:
            r = litellm.completion(model=model, messages=[{"role": "user", "content": prompt}],
                                   temperature=0, max_tokens=400, response_format={"type": "json_object"})
            raw = r.choices[0].message.content
            out = {"key": rec["key"], "model": model, **parse(raw),
                   "usage": {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}}
            path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
            return out
        except Exception as e:
            err = e
            time.sleep(min(60, 4 * 2**attempt))
    return {"key": rec["key"], "error": f"{type(err).__name__}: {str(err)[:200]}"}


def load(items: str | None, input_path: Path | None) -> list[dict]:
    if input_path:
        return [json.loads(l) for l in input_path.open()]
    if items == "study":
        return [{"key": m["moment_id"], "history": m["history"], "reply": m["real_next_user"]}
                for m in map(json.loads, MOMENTS.open()) if not m["left"]]
    hl = [m for m in json.load(HANDLABEL.open()) if m["split"] == items and not m["left"]]
    return [{"key": m["moment_id"], "item": m["item"], "history": m["history"], "reply": m["real_next_user"]} for m in hl]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", choices=["dev", "test", "study"])
    ap.add_argument("--input", type=Path)
    ap.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    if not (args.items or args.input):
        raise SystemExit("pass --items or --input")
    if (args.input or args.items != "dev") and not args.final:
        raise SystemExit("Refusing to run beyond dev without --final: lock the prompt on dev first.")

    recs = load(args.items, args.input)
    tmpl = args.prompt.read_text()
    run = f"{args.prompt.stem}__{args.model.replace('/', '_')}"
    cache_dir = OUT_ROOT / run
    cache_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        res = [f.result() for f in as_completed([ex.submit(label_one, r, tmpl, args.model, cache_dir) for r in recs])]
    order = {r["key"]: k for k, r in enumerate(recs)}
    res.sort(key=lambda r: order[r["key"]])
    name = args.input.stem if args.input else args.items
    out = OUT_ROOT / f"{run}__{name}.jsonl"
    with out.open("w") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    errs = [r for r in res if "error" in r]
    print(f"done: {len(res) - len(errs)} ok, {len(errs)} errors -> {out}")
    for r in errs[:5]:
        print("  error:", r["key"], r["error"])


if __name__ == "__main__":
    main()
