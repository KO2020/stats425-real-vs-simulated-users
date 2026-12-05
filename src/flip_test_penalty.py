"""Robustness check: re-evaluate the flip rate under a termination-aware MR.

The original MR (interactivity − 0.1 · token_amount) rewards clarifying questions
at the moment of asking, independent of whether the simulator subsequently
terminates. This script adds a penalty to ask-first candidates equal to
λ · P(terminate | moment, simulator), using the per-moment simulator leave
probabilities already computed for calibration.

  MR_realistic(ask, sim)   = MR(ask, sim) − λ · P(terminate | moment, sim)
  MR_realistic(draft, sim) = MR(draft, sim)

The penalty differentially affects ask-first under the original simulator (low
leave rate) vs the calibrated mixture (higher leave rate), surfacing the
mechanism the original metric partially obscures. Draft-first candidates are
not penalized — they do not ask, so they do not risk losing the user through
a clarifying question.

Uses only cached data. No API calls.

Usage:
    python src/flip_test_penalty.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from calibrate import PERSONAS, per_moment_rates
from compare import N_BOOT, SEED

HELDOUT_MOMENTS = Path("data/held_out_moments.jsonl")
FLIP_JSON = Path("results/flip_test.json")
CAL_JSON = Path("results/calibration.json")
OUT = Path("results/flip_test_penalty.json")

LAMBDAS = [0.0, 0.1, 0.3, 0.5, 1.0]


def main() -> None:
    flip = json.loads(FLIP_JSON.read_text())
    cal = json.loads(CAL_JSON.read_text())
    weights = cal["weights"]

    heldout_ids = {json.loads(l)["moment_id"] for l in HELDOUT_MOMENTS.open(encoding="utf-8")}
    rates = {p: per_moment_rates(path, heldout_ids) for p, path in PERSONAS.items()}

    def p_terminate(mid: str, simulator: str) -> float:
        if simulator == "original":
            return rates["default"].get(mid, 0.0)
        return sum(weights[p] * rates[p].get(mid, 0.0) for p in weights)

    rows = flip["per_moment"]
    results = {}
    for lam in LAMBDAS:
        rng = random.Random(SEED)
        rescored = []
        for r in rows:
            mid = r["moment_id"]
            ask_o = r["ask_original"] - lam * p_terminate(mid, "original")
            ask_c = r["ask_calibrated"] - lam * p_terminate(mid, "calibrated")
            draft_o, draft_c = r["draft_original"], r["draft_calibrated"]
            orig_top = "ask" if ask_o > draft_o else "draft"
            calib_top = "ask" if ask_c > draft_c else "draft"
            rescored.append({
                "moment_id": mid, "orig_top": orig_top, "calib_top": calib_top,
                "flipped": orig_top != calib_top,
                "ask_orig": ask_o, "ask_calib": ask_c,
                "draft_orig": draft_o, "draft_calib": draft_c,
            })

        flips = sum(r["flipped"] for r in rescored)
        a2d = sum(r["orig_top"] == "ask" and r["flipped"] for r in rescored)
        d2a = sum(r["orig_top"] == "draft" and r["flipped"] for r in rescored)
        n = len(rescored)
        boots = sorted(
            sum(rescored[rng.randrange(n)]["flipped"] for _ in range(n)) / n
            for _ in range(N_BOOT)
        )
        ask_mean_orig = float(np.mean([r["ask_orig"] for r in rescored]))
        ask_mean_calib = float(np.mean([r["ask_calib"] for r in rescored]))

        results[f"lambda_{lam}"] = {
            "lambda": lam,
            "flip_rate": round(flips / n, 4),
            "flip_rate_ci95": [round(boots[int(0.025 * N_BOOT)], 4),
                               round(boots[int(0.975 * N_BOOT) - 1], 4)],
            "flips": flips,
            "direction": {"ask_to_draft": a2d, "draft_to_ask": d2a},
            "ask_mean_original": round(ask_mean_orig, 4),
            "ask_mean_calibrated": round(ask_mean_calib, 4),
            "ask_calib_vs_orig_shift": round(ask_mean_calib - ask_mean_orig, 4),
        }

    out = {
        "n_moments": len(rows),
        "metric": "MR_realistic = MR − λ · P(terminate | moment, sim) · I[candidate = ask]",
        "notes": "P(terminate) per moment: original = default persona; calibrated = weighted mean across personas.",
        "results": results,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    print(f"\n{'lambda':>6}  {'flip rate':>14}  {'ask->draft':>10}  {'draft->ask':>10}  {'ask shift':>10}")
    for r in results.values():
        ci = r["flip_rate_ci95"]
        print(f"{r['lambda']:>6.2f}  "
              f"{r['flip_rate']:>6.1%} [{ci[0]:.1%}, {ci[1]:.1%}]  "
              f"{r['direction']['ask_to_draft']:>10}  "
              f"{r['direction']['draft_to_ask']:>10}  "
              f"{r['ask_calib_vs_orig_shift']:>+10.3f}")


if __name__ == "__main__":
    main()
