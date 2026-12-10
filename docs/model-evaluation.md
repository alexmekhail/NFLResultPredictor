# Historical model evaluation

## Design

Experiments fit on earlier seasons and score decisive regular-season and playoff
games in the next evaluation season. The common sample includes both market
inputs and nonzero spreads. Coverage was 282 games in 2022, 285 in 2023, 285 in
2024, and 284 in 2025, for 1,136 games. The new comparison treats those years as
development evidence because the previous feature search had already examined
them. A completed 2027 or later season can serve as the reserved confirmatory
period if its results are kept out of model selection. No confirmatory result is
currently available.

Football and spread models use expanding training from 2013. The dashboard
recipe is refitted on the previous three seasons with the historical starter IDs.
It approximates the model specification, while the weekly archive captures the
predictions actually used by the app. Hard-rule baselines are scored on their classifications. The other methods
estimate home-win probabilities. Evaluation clips probabilities at 0.000001
and 0.999999 for log loss. Calibration error is expected absolute calibration error across
ten equal-width bins.

## Results

| Model | Accuracy | ROC-AUC | Log loss | Brier | Calibration error |
|---|---:|---:|---:|---:|---:|
| logistic spread | 67.5% | 0.7245 | 0.6058 | 0.2096 | 0.0177 |
| moneyline no vig | 67.3% | 0.7244 | 0.6070 | 0.2100 | 0.0198 |
| combined calibration raw | 67.9% | 0.7222 | 0.6075 | 0.2103 | 0.0308 |
| logistic combined tuned | 67.9% | 0.7224 | 0.6078 | 0.2104 | 0.0298 |
| logistic combined | 67.9% | 0.7222 | 0.6079 | 0.2104 | 0.0284 |
| production recipe replay | 68.1% | 0.7175 | 0.6117 | 0.2120 | 0.0415 |
| combined platt | 68.0% | 0.7155 | 0.6131 | 0.2126 | 0.0415 |
| random forest | 65.7% | 0.7134 | 0.6155 | 0.2136 | 0.0177 |
| gradient boosting | 65.0% | 0.7004 | 0.6224 | 0.2171 | 0.0232 |
| xgboost | 64.6% | 0.7007 | 0.6233 | 0.2172 | 0.0223 |
| lightgbm | 64.3% | 0.6935 | 0.6280 | 0.2192 | 0.0334 |
| logistic football team stats | 64.4% | 0.6883 | 0.6326 | 0.2214 | 0.0208 |
| logistic football | 63.7% | 0.6861 | 0.6344 | 0.2222 | 0.0223 |
| elo | 64.2% | 0.6871 | 0.6351 | 0.2223 | 0.0342 |
| combined isotonic | 66.8% | 0.7085 | 0.6645 | 0.2156 | 0.0538 |
| spread favorite | 67.5% | — | — | — | — |
| historical win pct | 57.3% | — | — | — | — |
| always home | 55.4% | — | — | — | — |

Spread-only logistic regression led in log loss and Brier score. Its log-loss
difference versus margin-adjusted moneylines was −0.00124, with an approximate
95% paired block bootstrap interval of [−0.00305, +0.00061]. The bootstrap
resamples four-week blocks within each season. The combined model's interval
was [−0.00266, +0.00429], which leaves an incremental football signal uncertain.
The football-only ablation improved from 0.6344 to 0.6326 log loss with EPA and
turnovers. Elo recorded 0.6351. These estimates describe the available snapshot.

The dashboard recipe replay’s winner accuracy was highest at 68.1%. Spread
logistic achieved 67.5% and performed better on the probability metrics.
Random forest, histogram gradient boosting, XGBoost and LightGBM trailed
spread logistic in log loss. The chronological regularization grid produced
0.607849 log loss, essentially the same as fixed combined logistic (0.607857).
The grid selects regularization on the season before each evaluation fold.

Platt and isotonic calibration each fit on the season before evaluation, with
their shared base model trained on even earlier seasons. Raw log loss was 0.6075
and ECE was 0.0308. Platt produced 0.6131 and 0.0415. Isotonic produced 0.6645 and
0.0538. The experiments do not support adding either calibration step.

The stored 2026 dashboard picks graded 110 of 167 correctly through the
November 27 schedule snapshot (65.9%, 0.6146 log loss). The CSV rows did not
contain generation timestamps at the time of measurement. The archive monitor
reports these rows in its timestamp-unknown group.

## Frozen challenger and training-window comparison

The comparison uses three inner validation seasons before each outer
development season. Each inner fold fits only on earlier years. The outer
comparison scores both window policies on the same decisive market-covered
games. The selected policy at each fold uses its inner log loss.

| Outer season | Games | Inner selection | Expanding log loss | Three-season log loss |
|---|---:|---|---:|---:|
| 2022 | 282 | Three-season | 0.60427 | 0.60896 |
| 2023 | 285 | Expanding | 0.62319 | 0.62461 |
| 2024 | 285 | Expanding | 0.58835 | 0.59100 |
| 2025 | 284 | Expanding | 0.60739 | 0.60808 |

We froze the expanding model through 2025 for shadow use. It had lower log
loss in all four outer development folds. The fold results describe development
evidence. The true forecast-cutoff comparison uses the
[shadow archive protocol](champion-challenger.md).

The legacy extras sweep reproduced 3,213 combinations. On the exploratory
2020–2025 reporting split, the dashboard recipe scored 67.1% and the spread
favorite scored 66.6%. The original 2025 baseline trainer reproduced 66.7%
on 57 games. The current date-based split on the same checked-in schedule
scores 62.1% on 58 games. These are distinct experiments.

## Reproduction

Use Python 3.11 with `Season26/requirements.txt`. Provide an nflverse schedule
CSV covering 2013–2025 and a writable stats cache. The measured run used
`schedules_2002_2025.csv` with SHA-256
`ab8119c1a24724748377d2635a96cf117d74e2cc6e182cfbdf4cf63b2e32994a`
and the corresponding team and player CSVs in the existing local nflverse
cache. If versions drift, use the generated manifests to compare fingerprints.
The source cache may contain historical revisions.

```bash
python Season26/scripts/evaluate.py \
  --schedule Season26/data/interim/feature_lab/schedules_2002_2025.csv \
  --cache Season26/data/interim/feature_lab \
  --output /tmp/nfl-evaluation --save-models --optional-boosters
```

The evaluator writes `experiment.json` with dataset fingerprints, run time,
Git revision and dirty state, package versions, parameters, seeds, fold
definitions, metrics, confidence and favorite breakdowns, calibration bins,
paired intervals and optional model paths. `predictions.csv` records each
out-of-sample probability and outcome. `performance.json` is the compact
dashboard view, copied into `public/` after review. The snapshot identifier for
this run is `a5f44abe9e79`. The experiment identifier is `de67d9beff59`. Experimental artifacts live in the selected output
directory. Load only artifacts you trust.

For a future reserved-period benchmark use `--holdout YEAR` after freezing the candidate
and data policy. To compare optional boosters, install compatible XGBoost and
LightGBM builds in a separate environment and add `--optional-boosters`. The run used XGBoost 3.1.3 and LightGBM 4.6.0. The tree configurations were fixed in advance.
