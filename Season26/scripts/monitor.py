"""Grade stored picks against schedule results without regenerating predictions."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.evaluation import metrics, reliability
from src.schedule_validation import kickoff_times, validate_schedule


def monitor(schedule, predictions):
    validate_schedule(schedule)
    if predictions.game_id.duplicated().any():
        raise ValueError("Duplicate prediction game IDs")
    schedule = schedule.assign(kickoff=kickoff_times(schedule))
    matched = schedule.merge(
        predictions, on="game_id", how="left", validate="one_to_one"
    )
    stamp = pd.to_datetime(
        matched.get("generated_at_utc", pd.Series(index=matched.index, dtype=str)),
        utc=True,
        errors="coerce",
    )
    matched["timing"] = np.select(
        [stamp.lt(matched.kickoff), stamp.ge(matched.kickoff)],
        ["timestamp_before_kickoff", "timestamp_at_or_after_kickoff"],
        default="timestamp_unknown",
    )
    matched["picked"] = matched.home_win_prob.notna()
    matched["home_win"] = matched.home_score.gt(matched.away_score).astype(int)
    decisive = (
        matched.home_score.notna()
        & matched.away_score.notna()
        & matched.home_score.ne(matched.away_score)
    )
    finals = matched.loc[decisive & matched.picked]
    reports = {}
    for timing, group in finals.groupby("timing"):
        by_week = {}
        for week in sorted(group.week.unique()):
            current = group[group.week.eq(week)]
            rolling = group[group.week.between(week - 3, week)]
            confidence = np.maximum(current.home_win_prob, 1 - current.home_win_prob)
            by_week[str(week)] = {
                "weekly": metrics(current.home_win, current.home_win_prob),
                "rolling_four_weeks": metrics(rolling.home_win, rolling.home_win_prob),
                "confidence_counts": np.histogram(
                    confidence, bins=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
                )[0].tolist(),
            }
        reports[timing] = {
            "overall": metrics(group.home_win, group.home_win_prob),
            "by_week": by_week,
            "reliability": reliability(group.home_win, group.home_win_prob),
        }
    through = matched.loc[matched.home_score.notna(), "gameday"].max()
    distributions = {}
    for week, games in matched[matched.picked].groupby("week"):
        distributions[str(week)] = {
            "mean_home_probability": float(games.home_win_prob.mean()),
            "mean_home_spread": float(games.spread_home.mean())
            if games.spread_home.notna().any()
            else None,
            "missing_spread_rate": float(games.spread_home.isna().mean()),
            "projected_spread_rate": float(games.spread_source.eq("projected").mean())
            if "spread_source" in games
            else None,
        }
    return {
        "season": int(schedule.season.iloc[0]),
        "results_through_game_date": through if pd.notna(through) else None,
        "latest_prediction_timestamp": stamp.max().isoformat()
        if stamp.notna().any()
        else None,
        "prediction_coverage_by_week": {
            str(w): {"scheduled": len(g), "picked": int(g.picked.sum())}
            for w, g in matched.groupby("week")
        },
        "input_distributions_by_week": distributions,
        "stored_predictions": reports,
    }


def feature_drift(metadata):
    """Summarize the latest staged inference matrix against its training distribution."""
    training = metadata["training_features"]
    return {
        week: {
            name: {
                "mean": mean,
                "missing_rate": summary["missing_rate"][name],
                "mean_shift_in_training_std": (
                    (mean - training["mean"][name]) / std
                    if (std := training["standard_deviation"][name])
                    else None
                ),
            }
            for name, mean in summary["mean"].items()
        }
        for week, summary in metadata["prediction_features_by_week"].items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument(
        "--model-metadata",
        type=Path,
        help="Include latest production feature summaries",
    )
    args = parser.parse_args()
    schedule = pd.read_csv(args.schedule)
    if schedule.season.nunique() != 1:
        parser.error("--schedule must contain one season")
    season = schedule.season.iloc[0]
    files = sorted(args.predictions.glob(f"predictions_{season}_wk*.csv"))
    if not files:
        parser.error("No matching prediction CSVs")
    columns = [
        "game_id",
        "home_win_prob",
        "generated_at_utc",
        "spread_home",
        "spread_source",
    ]
    predictions = pd.concat(
        [pd.read_csv(p, usecols=lambda c: c in columns) for p in files]
    )
    report = monitor(schedule, predictions)
    if args.model_metadata:
        metadata = json.loads(args.model_metadata.read_text())
        if "training_features" in metadata:
            report["latest_model_feature_drift"] = feature_drift(metadata)
    print(json.dumps(report, indent=2, allow_nan=False))
