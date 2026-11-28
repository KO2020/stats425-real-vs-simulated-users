"""OpenAI Batch API variant of simulate.py — 50% off, up to 24h turnaround.

Writes outputs to the SAME cache paths as simulate.py (per-call JSONs and the
summary jsonl per condition), so compare.py / calibrate.py / explore.py see
identical artifacts.

Requires goals to be pre-cached. If any moment lacks a cached goal under
results/goals/<prompt>__<model>/, run simulate.py on that moments file first
(it will build the missing goals and leave the sim cache untouched when
--conditions is empty of new work, or you can just abort after the goal step).

Usage:
    python src/simulate_batch.py submit --moments data/train_moments.jsonl \\
        --sim-prompt prompts/persona_terse.txt --conditions full_goal
    python src/simulate_batch.py collect --batch-id <id>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")
os.environ.setdefault("RUN_USER_DIR", str(Path.home() / ".cache" / "collabllm"))

from openai import OpenAI  # noqa: E402
from collabllm.prompts import USER_SIMULATOR_PROMPT  # noqa: E402

from sim_core import (  # noqa: E402
    CONDITIONS, SIM_MODEL,
    build_sim_prompt, build_sim_record, cond_dir, goal_cache_path,
    parse_sim_response, run_id, sim_cache_path,
)

BATCH_DIR = Path("results/batch")
BATCH_MODEL = SIM_MODEL.split("/", 1)[1]  # strip "openai/" prefix for the raw API

client = OpenAI()


def load_goal(moment_id: str) -> str | None:
    p = goal_cache_path() / f"{moment_id}.json"
    return json.loads(p.read_text())["goal"] if p.exists() else None


# ---------- submit ----------
def cmd_submit(args: argparse.Namespace) -> None:
    sim_prompt = args.sim_prompt.read_text() if args.sim_prompt else USER_SIMULATOR_PROMPT
    persona_stem = args.sim_prompt.stem if args.sim_prompt else "default"
    run = run_id(persona_stem)
    sim_cache = Path("results/sim") / run

    moments = [json.loads(l) for l in args.moments.open(encoding="utf-8")][: args.limit]

    tasks: list[tuple[dict, str, int, str]] = []
    missing_goals: list[str] = []
    for cond in args.conditions:
        for m in moments:
            if cond == "full_goal":
                goal = load_goal(m["moment_id"])
                if goal is None:
                    missing_goals.append(m["moment_id"])
                    continue
                stp = goal
            else:
                stp = m["real_first_user"]
            for k in range(args.samples):
                if sim_cache_path(sim_cache, cond, m["moment_id"], k).exists():
                    continue
                tasks.append((m, cond, k, stp))

    if missing_goals:
        sys.exit(f"error: {len(missing_goals)} moments without cached goals. "
                 f"Run simulate.py on this moments file first. First few: {missing_goals[:3]}")
    if not tasks:
        print("nothing to submit — all outputs already cached")
        return

    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    conds_tag = "_".join(sorted(args.conditions))
    input_path = BATCH_DIR / f"{run}__{conds_tag}__input.jsonl"
    with input_path.open("w", encoding="utf-8") as f:
        for m, cond, k, stp in tasks:
            prompt = build_sim_prompt(m, stp, sim_prompt)
            f.write(json.dumps({
                "custom_id": f"{m['moment_id']}::{cond}::{k}",
                "method": "POST", "url": "/v1/chat/completions",
                "body": {"model": BATCH_MODEL, "temperature": 1.0, "max_tokens": 1024,
                         "messages": [{"role": "user", "content": prompt}]},
            }, ensure_ascii=False) + "\n")

    with input_path.open("rb") as fh:
        uploaded = client.files.create(file=fh, purpose="batch")
    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"run": run, "conditions": conds_tag},
    )

    meta = {
        "batch_id": batch.id, "input_file_id": uploaded.id,
        "run": run, "conditions": list(args.conditions),
        "moments_path": str(args.moments), "n_tasks": len(tasks),
        "submitted_at": batch.created_at,
    }
    (BATCH_DIR / f"{batch.id}.json").write_text(json.dumps(meta, indent=1))

    print(f"submitted {len(tasks)} tasks as batch {batch.id}")
    print(f"collect with: python src/simulate_batch.py collect --batch-id {batch.id}")


# ---------- collect ----------
def cmd_collect(args: argparse.Namespace) -> None:
    meta_path = BATCH_DIR / f"{args.batch_id}.json"
    if not meta_path.exists():
        sys.exit(f"no meta file at {meta_path}")
    meta = json.loads(meta_path.read_text())

    batch = client.batches.retrieve(args.batch_id)
    rc = batch.request_counts
    print(f"batch {args.batch_id}: {batch.status}  ({rc.completed}/{rc.total} done, {rc.failed} failed)")
    if batch.status == "failed":
        print(f"errors: {batch.errors}")
        print(f"error_file_id: {batch.error_file_id}")
        sys.exit("batch validation failed")
    if batch.status != "completed":
        sys.exit("not ready; rerun collect when status is 'completed'")

    output = client.files.content(batch.output_file_id).text
    results: dict[tuple[str, str, int], dict] = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        moment_id, cond, k = d["custom_id"].rsplit("::", 2)
        results[(moment_id, cond, int(k))] = d

    moments_by_id = {m["moment_id"]: m for m in
                     (json.loads(l) for l in Path(meta["moments_path"]).open(encoding="utf-8"))}

    run = meta["run"]
    sim_cache = Path("results/sim") / run
    written_conds: set[str] = set()
    for (moment_id, cond, k), d in results.items():
        m = moments_by_id.get(moment_id)
        if m is None:
            print(f"warning: moment {moment_id} not in {meta['moments_path']}, skipping")
            continue
        path = sim_cache_path(sim_cache, cond, moment_id, k)
        if path.exists():
            continue
        if d.get("error"):
            rec = {"moment_id": moment_id, "condition": cond, "sample": k,
                   "error": str(d["error"])[:200], "usage": {"in": 0, "out": 0}}
        else:
            body = d["response"]["body"]
            usage = {"in": body["usage"]["prompt_tokens"],
                     "out": body["usage"]["completion_tokens"]}
            parsed, err = parse_sim_response(body["choices"][0]["message"]["content"])
            rec = (build_sim_record(m, cond, k, parsed, usage) if parsed
                   else {"moment_id": moment_id, "condition": cond, "sample": k,
                         "error": err, "usage": usage})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        written_conds.add(cond)

    # rebuild per-condition summary from the cache so pilot + batch results merge cleanly
    for cond in meta["conditions"]:
        if cond not in written_conds:
            continue
        rows = [json.loads(p.read_text())
                for p in sorted((sim_cache / cond_dir(cond)).glob("*__s*.json"))]
        out = Path("results/sim") / f"{run}__{cond}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ok = [r for r in rows if "error" not in r]
        term = sum(r["terminated"] for r in ok)
        print(f"{cond}: {len(ok)}/{len(rows)} ok, terminated {term}/{len(ok)} "
              f"({term / max(len(ok), 1):.0%}) -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("submit")
    sp.add_argument("--moments", type=Path, required=True)
    sp.add_argument("--sim-prompt", type=Path, default=None)
    sp.add_argument("--conditions", nargs="+", default=["full_goal"], choices=list(CONDITIONS))
    sp.add_argument("--samples", type=int, default=3)
    sp.add_argument("--limit", type=int)
    sp.set_defaults(func=cmd_submit)

    cp = sub.add_parser("collect")
    cp.add_argument("--batch-id", required=True)
    cp.set_defaults(func=cmd_collect)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
