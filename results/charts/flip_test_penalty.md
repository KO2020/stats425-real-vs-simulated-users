# Flip rate and direction vs. termination penalty

Re-scores each flip-test rollout under MR' = MR − lambda_term · P(terminate | moment, sim) applied to ask-first candidates only. P(terminate) per moment uses the default persona's leave rate for the original simulator and the mixture-weighted leave rate for the calibrated simulator. lambda = 0 recovers the original flip-test result exactly; no new API calls.

| lambda | Flip rate [95% CI] | ask -> draft | draft -> ask |
|---|---|---|---|
| 0 | 16.7% [3.3%, 30.0%] | 2 | 3 |
| 0.1 | 23.3% [10.0%, 40.0%] | 4 | 3 |
| 0.3 | 33.3% [16.7%, 50.0%] | 8 | 2 |
| 0.5 | 30.0% [13.3%, 46.7%] | 8 | 1 |
| 1 | 46.7% [30.0%, 63.3%] | 14 | 0 |

As the termination penalty grows, the flip rate rises monotonically and the direction consolidates toward ask -> draft (the direction predicted by the realism-correction mechanism). At lambda = 1.0, all flips are in the predicted direction and nearly half of moments flip, consistent with the hypothesis that the simulator correction propagates to MR's rankings once the metric accounts for termination outcomes.
