# Held-out leave rate

Three horizontal bars compare the leave rate on 151 held-out WildChat moments that were not used to fit the mixture weights.

- **Real users (held-out)**: 23.8% [17.2%, 31.1%]
- **Original simulator (default persona)**: 2.0% [0.7%, 3.5%]
- **Calibrated mixture**: 20.6% [19.5%, 22.0%]

Weights were fit on the train split to match the population leave rate (19.7%, over all 300 moments): default 72%, ignores 9%, bails 19%. Whiskers are 95% bootstrap CIs over moments (10,000 resamples, same seed as `compare.py`).
