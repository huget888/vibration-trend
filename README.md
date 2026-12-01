# vibration-trend

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/huget888/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/huget888/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Vibration trend classification and onset estimation: given an irregularly
sampled vibration series (`timestamps` and `values`), it classifies the
trend and estimates when the change began.

## How it works

1. **Floor cut** — inactive floor readings are cut at the largest log-value
   gap, with a cluster-median-ratio plus two-blocks guard so a genuine
   pre-step baseline is never cut as floor.
2. **Rules A/B** — fewer than 15 active readings, or an active span under
   14 days, means `insufficient_data`, regardless of shape.
3. **Robust models** — the active level is tracked with a rolling upper
   quantile (robust to floor readings, glitches and recurring levels), then
   four models (flat / step / rise / spike) are compared by L1 loss in log
   space, with a trimmed-loss significance bar.
4. **Rule C tail check** — a departure only at the very end with 2–5
   elevated readings is `insufficient_data`, not a change.
5. **Confirmation** — a change needs at least 6 readings spanning 10 days
   before onset and at least 7 spanning 14 days after it; otherwise
   `insufficient_data`.
6. **Model-aware onset refine** — rise: value-space line; step: two-median
   scan; spike: first reading past the midpoint between pre-spike and spike
   levels.

Public examples: **8/8** with the kit's real checker (onsets well inside
the ±4-day tolerance), plus 50/50 on a synthetic stress set. Runs in
46–62 ms per case, well inside the 1.2 s cap; deterministic, byte-identical
across runs. Python 3.13 standard library only, no network.

## Run it

```sh
python3 main.py
```

With no arguments it reads the single `.in` file in `MAKEFUN_INPUT_DIR`
(default `/input`) and writes the matching `.out` in `MAKEFUN_OUTPUT_DIR`
(default `/output`).

---

<sub>Entered on [make.fun](https://make.fun/?ref=gqgfzrgn&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
