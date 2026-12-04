"""Reproduce the frozen artifact and compare training windows on development folds."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.challenger import (
    FEATURE, FIRST_YEAR, FROZEN_SEASON, MODEL_VERSION, digest, fit_spread,
    frozen_parameters, training_games,
)
from src.evaluation import common_market_games, metrics
from src.schedule_validation import validate_schedule

DISCOVERY = (2022, 2023, 2024, 2025)


def select_training(games, season, window):
    start = FIRST_YEAR if window == "expanding" else season - 3
    return games[games.season.between(start, season - 1)]


def compare_windows(games, schedule):
    results = []
    for season in DISCOVERY:
        # Three historical validation folds, each with its own strictly earlier training.
        inner_years = range(season - 3, season)
        losses = {}
        for window in ("expanding", "rolling_three"):
            labels, predictions = [], []
            for year in inner_years:
                validation = games[games.season.eq(year) & games[FEATURE].notna()]
                train = select_training(games, year, window)
                labels.extend(validation.home_win)
                predictions.extend(fit_spread(train).predict_proba(validation[[FEATURE]])[:, 1])
            losses[window] = metrics(labels, predictions)["log_loss"]
        selected = min(losses, key=losses.__getitem__)
        test = games[games.game_id.isin(common_market_games(schedule[schedule.season.eq(season)]).game_id)]
        scores = {}
        for window in losses:
            model = fit_spread(select_training(games, season, window))
            scores[window] = metrics(test.home_win, model.predict_proba(test[[FEATURE]])[:, 1])
        results.append({
            "evaluation_season": season,
            "selection_seasons": list(inner_years),
            "selection_log_loss": losses,
            "selected": selected,
            "results": scores,
        })
    return results


def build_artifact(schedule, games):
    model = fit_spread(games)
    training_rows = games[["game_id", FEATURE, "home_win"]].to_csv(index=False).encode()
    return {
        "model_version": MODEL_VERSION,
        "features": [FEATURE],
        "training_window": "expanding",
        "training_seasons": [FIRST_YEAR, FROZEN_SEASON - 1],
        "training_data_cutoff_utc": f"{FROZEN_SEASON}-03-01T00:00:00+00:00",
        "training_games": len(games),
        "training_rows_sha256": digest(training_rows),
        "schedule_sha256": digest(schedule),
        "calibration": "none",
        "configuration": {"imputation": "median", "scaler": "standard", "C": 1, "max_iter": 1000},
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
        "parameters": frozen_parameters(model),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    schedule = pd.read_csv(args.schedule)
    schedule = schedule[schedule.season.between(FIRST_YEAR, FROZEN_SEASON - 1)]
    validate_schedule(schedule)
    finals = schedule[schedule.game_type.eq("SB") & schedule.home_score.notna()]
    if set(finals.season) != set(range(FIRST_YEAR, FROZEN_SEASON)):
        raise ValueError("Training snapshot must cover thirteen completed seasons")
    games = training_games(schedule)
    args.output.mkdir(parents=True, exist_ok=True)
    reports = {
        f"{MODEL_VERSION}.json": build_artifact(args.schedule.read_bytes(), games),
        "window-comparison.json": {"evaluation": "retrospective development", "folds": compare_windows(games, schedule)},
    }
    for name, report in reports.items():
        (args.output / name).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
