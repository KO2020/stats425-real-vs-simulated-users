"""Shared helpers for simulate.py and simulate_batch.py.

Centralizes model configuration, prompt formatting, response parsing, and cache
path conventions so the live (simulate.py) and batch (simulate_batch.py) paths
produce identical outputs.
"""

from __future__ import annotations

from pathlib import Path

from collabllm.prompts import COLLABLLM_TERMINATION_SIGNAL
from collabllm.utils.extract_json_reliable import extract_json
from collabllm.utils.template import parse_messages

SIM_MODEL = "openai/gpt-4o-2024-08-06"
GOAL_MODEL = "openai/gpt-4o-mini-2024-07-18"
GOAL_PROMPT = Path("prompts/goal_v2.txt")
TASK_DESC = {"writing": "document editing", "coding": "code generation", "math": "question answering"}
CONDITIONS = ("full_goal", "minimal_goal")
NUM_RETRIES = 10
REQUIRED_KEYS = {"current_answer", "thought", "response"}


def run_id(persona_stem: str) -> str:
    """Cache run folder / jsonl prefix: <model>__<persona>."""
    return f"{SIM_MODEL.replace('/', '_')}__{persona_stem}"


def cond_dir(condition: str) -> str:
    """full_goal results depend on the goal prompt version, so it's part of the cache path."""
    return f"{condition}__{GOAL_PROMPT.stem}" if condition == "full_goal" else condition


def sim_cache_path(cache: Path, condition: str, moment_id: str, sample: int) -> Path:
    return cache / cond_dir(condition) / f"{moment_id}__s{sample}.json"


def goal_cache_path() -> Path:
    return Path("results/goals") / f"{GOAL_PROMPT.stem}__{GOAL_MODEL.replace('/', '_')}"


def build_sim_prompt(m: dict, single_turn_prompt: str, sim_prompt: str) -> str:
    return sim_prompt.format(
        task_desc=TASK_DESC[m["task_type"]],
        single_turn_prompt=single_turn_prompt,
        chat_history=parse_messages(m["history"], strip_sys_prompt=True),
        terminal_signal=COLLABLLM_TERMINATION_SIGNAL,
    )


def parse_sim_response(raw) -> tuple[dict | None, str | None]:
    """Returns (parsed_dict, error). Exactly one is None."""
    try:
        d = extract_json(raw) if isinstance(raw, str) else raw
    except Exception as e:
        return None, f"json: {e}"
    if isinstance(d, dict) and REQUIRED_KEYS <= d.keys():
        return d, None
    return None, f"keys: {list(d) if isinstance(d, dict) else type(d)}"


def build_sim_record(m: dict, condition: str, k: int, parsed: dict, usage: dict) -> dict:
    response = str(parsed["response"]).strip()
    return {
        "moment_id": m["moment_id"], "condition": condition, "sample": k, "model": SIM_MODEL,
        "task_type": m["task_type"],
        "response": response,
        "terminated": COLLABLLM_TERMINATION_SIGNAL in response,
        "thought": parsed.get("thought"),
        "current_answer": parsed.get("current_answer"),
        "usage": usage,
    }
