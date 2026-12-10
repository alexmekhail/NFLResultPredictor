"""Rebuild the historical benchmark from an explicit nflverse schedule snapshot."""

import argparse
from importlib.metadata import version
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.challenger import logistic
from src.evaluation import (
    DETERMINISTIC,
    EPSILON,
    SEED,
    baselines,
    common_market_games,
    metrics,
    reliability,
    schedule_features,
)
from src.feature_lab import RELOCATED, game_matrix, load_team_stats
from src.qb_injury_features import load_qb_stats, qb_features
from src.schedule_validation import validate_schedule

FIRST_YEAR = 2013
DISCOVERY = (2022, 2023, 2024, 2025)
FOOTBALL = [
    "home_field",
    "elo_diff",
    "win_rate_diff",
    "season_win_rate_diff",
    "recent_margin_diff",
    "rest_diff",
]
TEAM_STATS = ["off_epa_diff", "def_epa_diff", "giveaways_diff", "takeaways_diff"]
MARKET = ["spread_line"]
PRODUCTION = [
    "home_field",
    "spread_line",
    "giveaways_diff",
    "takeaways_diff",
    "qb_epa_diff",
    "qb_vs_team_diff",
    "qb_change_diff",
]


def configurations(optional_boosters=False):
    combined = FOOTBALL + TEAM_STATS + MARKET
    models = {
        "logistic_football": (FOOTBALL, logistic()),
        "logistic_football_team_stats": (FOOTBALL + TEAM_STATS, logistic()),
        "logistic_spread": (MARKET, logistic()),
        "logistic_combined": (combined, logistic()),
        "random_forest": (
            combined,
            make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=4,
                    min_samples_leaf=25,
                    random_state=SEED,
                ),
            ),
        ),
        "gradient_boosting": (
            combined,
            HistGradientBoostingClassifier(
                max_iter=80, max_leaf_nodes=7, l2_regularization=5, random_state=SEED
            ),
        ),
    }

    if optional_boosters:
        from lightgbm import LGBMClassifier
        from xgboost import XGBClassifier

        models["xgboost"] = (
            combined,
            XGBClassifier(
                n_estimators=150,
                max_depth=3,
                learning_rate=0.05,
                random_state=SEED,
                n_jobs=1,
            ),
        )
        models["lightgbm"] = (
            combined,
            LGBMClassifier(
                n_estimators=150,
                num_leaves=8,
                learning_rate=0.05,
                random_state=SEED,
                n_jobs=1,
                verbosity=-1,
            ),
        )
    return models


def production_replay(schedule, stats, cache, season, evaluation):
    """Refit the dashboard recipe on each original three-season lookback."""
    years = list(range(season - 3, season + 1))
    games = schedule[schedule.season.isin(years)]
    features = game_matrix(games, stats[stats.season.isin(years)])
    qb = qb_features(
        games.dropna(subset=["home_score", "away_score"]), load_qb_stats(years, cache)
    )
    for side in ("home", "away"):
        features = features.merge(
            qb.add_prefix(side + "_"),
            left_on=["game_id", side + "_team"],
            right_on=[side + "_game_id", side + "_team"],
            validate="one_to_one",
        )
    for col in ("qb_epa", "qb_vs_team", "qb_change"):
        features[f"{col}_diff"] = features[f"home_{col}"] - features[f"away_{col}"]
    train = features[features.season.lt(season)].dropna(subset=PRODUCTION)
    test = features.set_index("game_id").reindex(evaluation.game_id)
    if test[PRODUCTION].isna().any().any():
        return None
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[PRODUCTION], train.home_win)
    return model.predict_proba(test[PRODUCTION])[:, 1]


def model_predictions(
    train, validation, test, artifact_dir, season, optional_boosters=False
):
    output = {}
    models = {}
    for name, (columns, model) in configurations(optional_boosters).items():
        fit = pd.concat([train, validation])
        model.fit(fit[columns], fit.home_win)
        output[name] = model.predict_proba(test[columns])[:, 1]
        models[name] = {
            "columns": columns,
            "parameters": {
                k: ("NaN" if isinstance(v, float) and np.isnan(v) else v)
                for k, v in model.get_params().items()
                if isinstance(v, (int, float, str, bool, type(None)))
            },
        }
        if artifact_dir:
            path = artifact_dir / f"{season}-{name}.joblib"
            joblib.dump({"columns": columns, "estimator": model}, path)
            models[name]["artifact"] = str(path.relative_to(artifact_dir.parent))

    columns, model = configurations()["logistic_combined"]
    model.fit(train[columns], train.home_win)
    val_score = model.decision_function(validation[columns])
    score = model.decision_function(test[columns])
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(
        val_score[:, None], validation.home_win
    )
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(
        val_score, validation.home_win
    )
    # Tune regularization on the prior season, then refit using every eligible year.
    grid = (0.001, 0.01, 0.1, 1.0, 10.0)
    validation_loss = {}
    for c in grid:
        candidate = logistic(c).fit(train[columns], train.home_win)
        probability = candidate.predict_proba(validation[columns])[:, 1]
        validation_loss[c] = metrics(validation.home_win, probability)["log_loss"]
    best_c = min(grid, key=validation_loss.__getitem__)
    refit = pd.concat([train, validation])
    tuned = logistic(best_c).fit(refit[columns], refit.home_win)
    tuned_name = "logistic_combined_tuned"
    output[tuned_name] = tuned.predict_proba(test[columns])[:, 1]
    models[tuned_name] = {
        "columns": columns,
        "selected_c": best_c,
        "selection_season": season - 1,
        "validation_log_loss": validation_loss,
    }
    if artifact_dir:
        path = artifact_dir / f"{season}-{tuned_name}.joblib"
        joblib.dump({"columns": columns, "estimator": tuned}, path)
        models[tuned_name]["artifact"] = str(path.relative_to(artifact_dir.parent))

    output["combined_calibration_raw"] = model.predict_proba(test[columns])[:, 1]
    models["combined_calibration_raw"] = {
        "columns": columns,
        "base": "logistic_combined",
        "training_end": season - 2,
    }
    if artifact_dir:
        path = artifact_dir / f"{season}-combined-calibration-raw.joblib"
        joblib.dump({"columns": columns, "estimator": model}, path)
        models["combined_calibration_raw"]["artifact"] = str(
            path.relative_to(artifact_dir.parent)
        )
    output["combined_platt"] = platt.predict_proba(score[:, None])[:, 1]
    output["combined_isotonic"] = isotonic.predict(score)
    for name, calibrator, parameters in (
        ("combined_platt", platt, {"C": 1e6, "max_iter": 1000}),
        ("combined_isotonic", isotonic, {"out_of_bounds": "clip"}),
    ):
        models[name] = {
            "columns": columns,
            "base": "combined_calibration_raw",
            "parameters": parameters,
        }
        if artifact_dir:
            path = artifact_dir / f"{season}-{name}.joblib"
            joblib.dump(
                {"columns": columns, "estimator": model, "calibrator": calibrator}, path
            )
            models[name]["artifact"] = str(path.relative_to(artifact_dir.parent))
    return output, models


def paired_loss_intervals(predictions):
    """Resample contiguous four-week blocks within seasons, paired by game."""
    wide = predictions.pivot(
        index=["season", "week", "game_id", "home_win"],
        columns="model",
        values="probability",
    )
    y = wide.index.get_level_values("home_win").to_numpy()[:, None]
    p = wide.clip(EPSILON, 1 - EPSILON)
    loss = -(y * np.log(p) + (1 - y) * np.log1p(-p))
    delta = loss.sub(loss.moneyline_no_vig, axis=0).drop(columns=sorted(DETERMINISTIC))
    rng = np.random.default_rng(SEED)
    totals = np.zeros((2000, len(delta.columns)))
    counts = np.zeros(2000)
    for _, season in delta.groupby(level="season"):
        weeks = season.index.get_level_values("week")
        blocks = season.groupby((weeks - 1) // 4)
        indices = rng.integers(len(blocks), size=(len(totals), len(blocks)))
        totals += blocks.sum().to_numpy()[indices].sum(axis=1)
        counts += blocks.size().to_numpy()[indices].sum(axis=1)
    bounds = np.quantile(totals / counts[:, None], [0.025, 0.975], axis=0)
    return {
        name: {
            "difference": float(delta[name].mean()),
            "low": float(low),
            "high": float(high),
        }
        for name, low, high in zip(delta.columns, *bounds)
    }


def summarize(predictions):
    groups = ["season", "game_type", "pick_side", "pick_vs_spread", "confidence_bin"]
    summary = {}
    for name, model in predictions.groupby("model"):
        def score(group):
            return metrics(group.home_win, group.probability, deterministic=name in DETERMINISTIC)

        summary[name] = {
            "overall": score(model),
            "reliability": [] if name in DETERMINISTIC else reliability(model.home_win, model.probability),
            "breakdowns": {
                key: {
                    str(value): score(group)
                    for value, group in model.groupby(key, observed=True)
                }
                for key in groups
            },
            "by_week": {
                f"{s}-{w:02d}": score(group)
                for (s, w), group in model.groupby(["season", "week"])
            },
        }
    return summary


def main(args):
    years = (args.holdout,) if args.holdout else DISCOVERY
    if args.holdout and args.holdout < 2027:
        raise ValueError(
            "Use a completed season from 2027 onward for confirmatory evaluation"
        )
    start = FIRST_YEAR
    end = max(years)
    source = pd.read_csv(args.schedule)
    source = source[source.season.between(start, end)].copy()
    validate_schedule(source)
    missing = set(range(start, end + 1)).difference(source.season)
    if missing:
        raise ValueError(f"Snapshot is missing seasons: {sorted(missing)}")
    super_bowls = source[source.game_type.eq("SB") & source.home_score.notna()]
    if set(range(start, end + 1)).difference(super_bowls.season):
        raise ValueError(
            "Snapshot needs completed seasons through the requested evaluation year"
        )
    history = source.copy()
    for col in ("home_team", "away_team"):
        history[col] = history[col].replace(RELOCATED)
    team_days = pd.concat(
        [
            history[["gameday", side]].rename(columns={side: "team"})
            for side in ("home_team", "away_team")
        ]
    )
    if team_days.duplicated(["gameday", "team"]).any():
        raise ValueError("Schedule includes multiple games for one team on one day")
    stats = load_team_stats(range(start, end + 1), args.cache)
    if stats.duplicated(["game_id", "team"]).any():
        raise ValueError("Duplicate team statistics")
    games = schedule_features(history).merge(
        game_matrix(source, stats)[["game_id"] + TEAM_STATS],
        on="game_id",
        validate="one_to_one",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    artifact_dir = args.output / "artifacts" if args.save_models else None
    if artifact_dir:
        artifact_dir.mkdir(exist_ok=True)

    predictions = []
    folds = []
    for season in years:
        all_test = games[games.season.eq(season)]
        test = common_market_games(all_test)
        if test.empty:
            raise ValueError(f"No common market evaluation games in {season}")
        train = games[games.season.lt(season - 1)]
        val = games[games.season.eq(season - 1)]
        probabilities = baselines(test)
        trained, models = model_predictions(
            train, val, test, artifact_dir, season, args.optional_boosters
        )
        probabilities.update(trained)
        replay = production_replay(source, stats, args.cache, season, test)
        if replay is not None:
            probabilities["production_recipe_replay"] = replay
        folds.append(
            {
                "season": season,
                "training_start": start,
                "training_end": season - 1,
                "calibration_season": season - 1,
                "calibration_base_training_end": season - 2,
                "decisive_games": len(all_test),
                "common_games": len(test),
                "models": models,
                "team_stats_missing_rates": all_test[TEAM_STATS]
                .isna()
                .mean()
                .to_dict(),
                "market_excluded": len(all_test) - len(test),
            }
        )
        for name, p in probabilities.items():
            rows = test[["game_id", "season", "week", "game_type", "home_win"]].copy()
            rows["model"] = name
            rows["probability"] = np.asarray(p)
            home_pick = rows.probability.ge(0.5)
            rows["pick_side"] = np.where(home_pick, "home", "away")
            rows["pick_vs_spread"] = np.where(
                home_pick == test.spread_line.gt(0), "favorite", "underdog"
            )
            rows["confidence_bin"] = pd.cut(
                np.maximum(p, 1 - p),
                [0.5, 0.6, 0.7, 0.8, 0.9, 1],
                include_lowest=True,
                labels=["50–60%", "60–70%", "70–80%", "80–90%", "90–100%"],
            )
            predictions.append(rows)

    results = pd.concat(predictions, ignore_index=True)
    coverage = results.groupby("model").size()
    incomplete = coverage[
        coverage.ne(sum(fold["common_games"] for fold in folds))
    ].index.tolist()
    results = results[~results.model.isin(incomplete)]
    results.to_csv(args.output / "predictions.csv", index=False)
    summary = summarize(results)
    inputs = [
        args.schedule,
        *(args.cache / f"stats_team_week_{s}.csv" for s in range(start, end + 1)),
        *(
            args.cache / f"stats_player_week_{s}.csv"
            for s in sorted({s for year in years for s in range(year - 3, year + 1)})
        ),
    ]
    snapshots = {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs}
    snapshot_id = sha256(json.dumps(snapshots, sort_keys=True).encode()).hexdigest()[
        :12
    ]
    experiment_inputs = {
        "snapshot": snapshot_id,
        "seasons": years,
        "seed": SEED,
        "models": sorted(results.model.unique().tolist()),
    }
    experiment_id = sha256(
        json.dumps(experiment_inputs, sort_keys=True).encode()
    ).hexdigest()[:12]
    versions = {
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }
    if args.optional_boosters:
        versions.update({name: version(name) for name in ("xgboost", "lightgbm")})
    report = {
        "experiment_id": experiment_id,
        "snapshot_id": snapshot_id,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            cwd=Path(__file__).resolve().parents[2],
        ).strip(),
        "working_tree_dirty": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=Path(__file__).resolve().parents[2],
            )
        ),
        "versions": versions,
        "seed": SEED,
        "evaluation": "reserved-period benchmark"
        if args.holdout
        else "retrospective development benchmark",
        "snapshots_sha256": snapshots,
        "folds": folds,
        "excluded_incomplete_models": incomplete,
        "results": summary,
        "paired_log_loss_vs_moneyline": paired_loss_intervals(results),
    }
    (args.output / "experiment.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    dashboard = {
        "experiment_id": report["experiment_id"],
        "seasons": list(years),
        "results": {
            name: {
                "overall": entry["overall"],
                "season": entry["breakdowns"]["season"],
                "reliability": entry["reliability"],
            }
            for name, entry in summary.items()
        },
    }
    (args.output / "performance.json").write_text(
        json.dumps(dashboard, separators=(",", ":")) + "\n"
    )
    print(
        pd.DataFrame(
            {name: model["overall"] for name, model in summary.items()}
        ).T.to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument(
        "--optional-boosters",
        action="store_true",
        help="Include XGBoost and LightGBM when separately installed",
    )
    parser.add_argument("--holdout", type=int)
    main(parser.parse_args())
