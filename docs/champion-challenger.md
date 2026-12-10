# Champion and challenger

The official 2026 champion continues to use the Season26 weekly updater and its
existing logistic regression with spread, turnovers, quarterback features and
home-site status. It refits on 2023–2025. The dashboard still grades its existing
CSV files at the selected threshold. Weeks 1–5 retain their original baseline
picks. The official workflow, schedule and stored probabilities are independent
of the shadow workflow.

The shadow challenger is **spread-logistic-v1**, an expanding-window, uncalibrated
logistic model trained on decisive 2013–2025 games. Its frozen coefficients,
configuration, dependencies, training-data cutoff and input hashes are recorded
in [the artifact](../Season26/experiments/spread-logistic-v1.json).
The cutoff describes which season results are eligible for training. The
underlying historical lines are snapshot values and can include revisions.

## Forecast protocol

1. A read-only job reads a committed version of the production CSVs and schedule
   from GitHub main. It checks the next regular-season week that has a verified
   kickoff and has yet to reach its cutoff. The challenger uses the posted spread
   recorded in that exact official CSV. It skips missing and projected spreads.
2. A comparable champion record requires the official recipe, a model hash and
   a UTC generation timestamp no more than six hours before observation.
   Observation of the committed CSV supplies an upper bound on the champion's
   publication time on GitHub. Vercel deployment completion is outside the timing
   proof. Forecasts without comparable champion timing can still be archived as
   experimental forecasts.
3. The capture is uploaded as an immutable GitHub Actions artifact. The server's
   artifact creation time provides evidence that the forecast existed before the
   cutoff. The cutoff is **10 minutes before the first kickoff of the week**.
   Any capture published at or after this deadline is excluded and counted.
   Official publication on GitHub and artifact publication are the two
   availability events used for this comparison.
4. The publisher appends one revision file per artifact ID to the
   `nfl-forecast-archive` branch and regenerates its Model Lab report. Each
   forecast records scheduled kickoff, generation, publication, model version,
   training cutoff, features, snapshot and official file hashes, and home win
   probability. Away win probability is its complement. An archive revision
   retains the previously observed champion probability when comparable.
5. Once the official schedule has decisive results, both models are graded on
   the same games. The scorer requires the captured kickoff and the final
   official CSV fingerprint to match. When the official CSV has a newer revision
   without a comparable capture, those games remain unmatched. If multiple
   captures match the final official revision, the latest comparable one before
   cutoff is used. Ties are excluded from probability scoring.

The public Model Lab displays the report date, coverage, matched performance,
calibration bins, and unplayed experimental forecasts. The archive retains
revisions independently of the transient Actions artifacts. Historical replay,
official archives and matched prospective scores are displayed separately. A
small matched sample can yield unstable estimates, particularly for calibration
bins or ROC-AUC.

## Operations and recovery

- The shadow workflow is scheduled at 15:23 and 19:23 UTC Tuesday through
  Saturday. It leaves the official Tuesday and Saturday refresh untouched. These
  are scheduled observation opportunities. A delayed run can miss the six-hour
  observation window or the kickoff cutoff.
- Manual runs on main default to capture only. Future publication requires
  deliberate setup of the `NFL_SHADOW_ARCHIVE_ENABLED=true` repository variable
  and selection of **Publish to the isolated forecast archive** for a manual
  run. Before enabling it, verify that the archive branch is excluded from
  Vercel builds and protected against deletion and force pushes. The first
  archive commit includes a branch-local Vercel opt-out. Confirm that the
  workflow can fast-forward only the intended archive branch without a force
  push. The asset is a public JSON summary because the repository and Model Lab
  are public.
- If capture fails, inspect the job log and try another capture before the cutoff.
  If publication fails after upload, rerun **failed jobs** for the same run while
  the capture artifact remains available. The publisher uses the original artifact
  ID and publication timestamp. A duplicate ID with identical bytes is idempotent.
  A conflicting ID or non-fast-forward push fails. A previous report remains
  available until a successful fast-forward push. For disablement, remove the
  enablement variable and retain the archive branch.
- Use Python 3.11 and the [shadow requirements](../Season26/experiments/requirements.txt).
  Use a temporary output directory for local capture. For live prospective
  claims, use GitHub Actions artifact metadata from the same run. A local
  simulation can exercise the code and should be labeled as a fixture.

```bash
shadow_tmp="$(mktemp -d)"
python Season26/scripts/shadow_forecasts.py capture --output "$shadow_tmp/capture.json"
python Season26/scripts/evaluate_challenger.py \
  --schedule Season26/data/interim/feature_lab/schedules_2002_2025.csv \
  --output "$shadow_tmp/research"
cmp Season26/experiments/spread-logistic-v1.json "$shadow_tmp/research/spread-logistic-v1.json"
```
