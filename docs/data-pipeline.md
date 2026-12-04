# Data pipeline and monitoring

## Inputs and feature timing

| Input | Timing rule | Limitation |
|---|---|---|
| Schedules and results | Final scores update team state for subsequent games. Current-game scores are labels. | The snapshot has game dates and scheduled kickoff times. It has limited revision history. |
| Season and historical win rate | Half-win for a tie in team history. Season totals update across prior dates only. | Early-season estimates use a neutral prior. |
| Recent margin and team stats | Team rolling windows use earlier games. The new benchmark uses eight-game form and earlier dated, per-team EPA and turnover records. | Upstream publication delays and revisions cannot be reconstructed from these CSVs. |
| Elo | Pregame rating from earlier results, regressed between seasons. Neutral sites omit home advantage. | Fixed parameters and assumed historical result availability. |
| Rest and home field | Derived from schedule dates and site designation. | The historical snapshot reflects later schedule corrections. |
| Market lines | Snapshot spread and two-sided American moneylines. Normalize both implied probabilities to remove the overround. | Exact observation timestamps and source book are unavailable. Market comparisons are retrospective. |
| Quarterbacks | Dashboard replay uses snapshot starter IDs and only prior-week performance. Live inference may assume the most recent starter. | The replay cannot prove that the starter was known at the weekly publication cutoff. |
| Injuries and snap counts | Existing feature lab joins final injury status and prior-week snap history. | Report timestamp and completeness are unverified. Injury groups were excluded from the new benchmark and the dashboard recipe. |

The benchmark excludes ties as targets. No current-game box score, weather,
actual starter ID or injury feature enters the football-only model.
Cross-season windows are chronological. Scaling and median imputation fit on
the fold's training rows. Hypothetical travel, head-to-head, detailed yards per
play, success rate and injury-burden features were left out of this iteration.
The historical dashboard replay has its own explicitly identified provenance.

Sources include the [nflverse schedule release](https://github.com/nflverse/nflverse-data/releases/tag/schedules),
[nflverse team statistics](https://github.com/nflverse/nflverse-data/releases/tag/stats_team),
[nflverse player statistics](https://github.com/nflverse/nflverse-data/releases/tag/stats_player)
and the [schedule dictionary](https://nflreadr.nflverse.com/articles/dictionary_schedules.html).

## Publication

The workflow runs the Season26 updater, which validates the schedule's schema,
game IDs, teams, date and week ranges, score pairs, season coverage, and
previously recorded results. The 2026 regular season is expected to contain
272 schedule rows across 18 weeks. The updater interprets nflverse's scheduled
kickoff clock in US Eastern time. A week locks if any kickoff falls within 10
minutes of the current time, its kickoff is unknown, or it has a recorded
score. Both the incoming and previous schedule inform the initial lock.

The updater trains and generates complete week files in a temporary staging
directory. A failure before publication leaves the tracked files intact.
The workflow rechecks kickoff before committing. Each published file is
replaced by a same-filesystem rename, and the scheduled workflow publishes
the batch in one Git commit. An interruption during local replacement can
leave a partial local batch. GitHub Actions serializes the scheduled updater.
Direct concurrent local runs should be avoided. Direct prediction commands
apply their own kickoff checks. Previously stored CSVs without a generation
timestamp remain readable.

New prediction rows include generation time and the SHA-256 of the producing
model. Run the monitor using the snapshot that the dashboard currently uses.

```bash
python Season26/scripts/monitor.py \
  --schedule Season26/data/raw/schedule_2026.csv \
  --predictions Season26/data/processed \
  --model-metadata Season26/models/artifacts/lab_model.json > /tmp/nfl-monitor.json
```

The monitor emits accuracy, four-week rolling Brier score and log loss,
confidence distribution, prediction coverage, projected or missing spread
rates, and observed spread and probability means. It reports the latest
results date and available generation timestamp. The benchmark reports missing
team-derived features by year. The monitor's weekly input summaries cover
stored prediction columns. Newly written model metadata also reports missing
rates and standardized mean shifts for each production input, comparing the
latest inference weeks with the training distribution. Automatic drift alerts
and historical retention of these feature summaries are future work.

Use the same forecast horizon and model version when comparing archived
results over time. A late data source or a projected spread can change both
coverage and predictive difficulty. The timestamps record model generation,
while Git history records the checked-in publication. The existing Vercel
Git integration deploys a pushed main-branch update. Run local tests and
preview before merging changes to deployment configuration.

The separate [shadow workflow](champion-challenger.md) checks official input
fingerprints and archive timing. It reads committed production data through
its own GitHub checkout and does not consume the production download cache.
Model Lab surfaces the latest experimental report time and coverage gaps.
