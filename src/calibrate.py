"""Fit mixture weights over simulator personas to match real leave rate (train),
then evaluate the fitted mixture on held-out moments.

Fit (train):
  argmin_w   Σ_i (real_i − Σ_p w_p · r_p(i))²      (tie-breaker: paired LS)
  s.t.       Σ_p w_p · mean(r_p) = mean(real)      (primary: overall rate)
             Σ_p w_p = 1,  0 ≤ w_p ≤ 1

Held-out: apply the fitted weights, compare mixture rate to real rate with
bootstrap 95% CIs (compare.py's boot_rate, 10,000 resamples, seed 425).

Success criterion from the plan: held-out mixture rate inside the real 95% CI.

Writes results/calibration.json.

Usage:
    python src/calibrate.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from compare import SEED, boot_rate

ALL_MOMENTS = Path("data/moments.jsonl")  # full 300; target comes from here, not the train subset
TRAIN_MOMENTS = Path("data/train_moments.jsonl")
HELDOUT_MOMENTS = Path("data/held_out_moments.jsonl")
OUT = Path("results/calibration.json")

# "default" lives at the pre-persona cache (covers all 300 moments);
# the three persona files were run on train and held-out.
PERSONAS = {
    "default": "results/sim/openai_gpt-4o-2024-08-06__full_goal.jsonl",
    "terse":   "results/sim/openai_gpt-4o-2024-08-06__persona_terse__full_goal.jsonl",
    "ignores": "results/sim/openai_gpt-4o-2024-08-06__persona_ignores__full_goal.jsonl",
    "bails":   "results/sim/openai_gpt-4o-2024-08-06__persona_bails__full_goal.jsonl",
}


def per_moment_rates(path: str, keep: set[str]) -> dict[str, float]:
    """moment_id -> fraction of samples that terminated. Filtered to `keep`; errors dropped."""
    by_moment: dict[str, list] = {}
    for line in Path(path).open(encoding="utf-8"):
        r = json.loads(line)
        if r["moment_id"] not in keep or "error" in r:
            continue
        by_moment.setdefault(r["moment_id"], []).append(r["terminated"])
    return {mid: sum(v) / len(v) for mid, v in by_moment.items()}


def align(moments: list[dict], real: dict[str, int], rates: dict[str, dict[str, float]]):
    """Keep moments present in every persona; return (ids, y, X)."""
    ids = sorted(set(real) & set.intersection(*(set(r) for r in rates.values())))
    y = np.array([real[i] for i in ids], dtype=float)
    X = np.array([[rates[p][i] for p in PERSONAS] for i in ids])
    return ids, y, X


def fit_weights(X: np.ndarray, y: np.ndarray, r_vec: np.ndarray, target: float):
    """Paired LS with overall-rate match as equality constraint."""
    n = len(PERSONAS)
    return minimize(
        lambda w: np.sum((X @ w - y) ** 2),
        x0=np.ones(n) / n,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "eq", "fun": lambda w: float(np.dot(w, r_vec) - target)},
        ],
    )


def eval_split(moments: list[dict], rates: dict[str, dict[str, float]], w: np.ndarray) -> dict:
    """Metrics for applying weights `w` to one split's per-persona rates."""
    real = {m["moment_id"]: int(m["left"]) for m in moments}
    ids, y, X = align(moments, real, rates)
    pred = X @ w
    pred_by_id = dict(zip(ids, pred.tolist()))
    kept = [m for m in moments if m["moment_id"] in pred_by_id]
    rng = random.Random(SEED)
    real_lo, real_hi = boot_rate(kept, lambda m: m["left"], rng)
    mix_lo, mix_hi = boot_rate(kept, lambda m: pred_by_id[m["moment_id"]], rng)
    real_mean = float(np.mean(y))
    mix_mean = float(np.mean(pred))
    return {
        "n": len(kept),
        "real_rate": round(real_mean, 4),
        "real_ci95": [round(real_lo, 4), round(real_hi, 4)],
        "mix_rate": round(mix_mean, 4),
        "mix_ci95": [round(mix_lo, 4), round(mix_hi, 4)],
        "gap_pp": round(100 * (mix_mean - real_mean), 2),
        "mix_in_real_ci": bool(real_lo <= mix_mean <= real_hi),
        "paired_mse": round(float(np.mean((pred - y) ** 2)), 4),
    }


def main() -> None:
    train_ms = [json.loads(l) for l in TRAIN_MOMENTS.open()]
    heldout_ms = [json.loads(l) for l in HELDOUT_MOMENTS.open()]
    train_ids = {m["moment_id"] for m in train_ms}
    heldout_ids = {m["moment_id"] for m in heldout_ms}

    rates_tr = {name: per_moment_rates(path, train_ids) for name, path in PERSONAS.items()}
    rates_ho = {name: per_moment_rates(path, heldout_ids) for name, path in PERSONAS.items()}

    overall_tr = {p: float(np.mean(list(rates_tr[p].values()))) for p in PERSONAS}
    overall_ho = {p: float(np.mean(list(rates_ho[p].values()))) for p in PERSONAS}

    train_real = {m["moment_id"]: int(m["left"]) for m in train_ms}
    _, y_tr, X_tr = align(train_ms, train_real, rates_tr)

    # Target is the population leave rate from the full 300-moment study, not
    # the train subset — the split isn't stratified on `left`, so the train
    # rate is a noisy subsample of the real target.
    target = float(np.mean([m["left"] for m in (json.loads(l) for l in ALL_MOMENTS.open())]))
    result = fit_weights(X_tr, y_tr,
                         np.array([overall_tr[p] for p in PERSONAS]),
                         target)
    w = result.x

    out = {
        "target_leave_rate": round(target, 4),
        "weights": {p: round(float(w[j]), 4) for j, p in enumerate(PERSONAS)},
        "persona_leave_rates_train": {p: round(v, 4) for p, v in overall_tr.items()},
        "persona_leave_rates_heldout": {p: round(v, 4) for p, v in overall_ho.items()},
        "optimizer_success": bool(result.success),
        "train": eval_split(train_ms, rates_tr, w),
        "heldout": eval_split(heldout_ms, rates_ho, w),
    }

    # Comparison point for the headline chart: the original simulator (default
    # persona, one-hot weight) on the same held-out set.
    original_w = np.array([1.0 if p == "default" else 0.0 for p in PERSONAS])
    out["heldout_original"] = eval_split(heldout_ms, rates_ho, original_w)

    OUT.parent.mkdir(exist_ok=True)
    json.dump(out, OUT.open("w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
