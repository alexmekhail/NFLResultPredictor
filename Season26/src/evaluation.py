"""Expanding-season evaluation of home wins conditional on a decisive result."""

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.feature_lab import elo_ratings

SEED = 42
EPSILON = 1e-6
DETERMINISTIC = {"always_home", "historical_win_pct", "spread_favorite"}


def schedule_features(schedule):
    """Read the day's features before updating state with that day's results."""
    wins = defaultdict(float)
    counts = defaultdict(int)
    current_wins = defaultdict(float)
    current_counts = defaultdict(int)
    form = defaultdict(list)
    rows = []
    for _, day in schedule.sort_values(["gameday", "game_id"]).groupby(
        "gameday", sort=False
    ):
        for r in day.itertuples():
            home, away = r.home_team, r.away_team
            home_season, away_season = (r.season, home), (r.season, away)
            rows.append(
                {
                    "game_id": r.game_id,
                    "win_rate_diff": (wins[home] + 2) / (counts[home] + 4)
                    - (wins[away] + 2) / (counts[away] + 4),
                    "season_win_rate_diff": (current_wins[home_season] + 2)
                    / (current_counts[home_season] + 4)
                    - (current_wins[away_season] + 2)
                    / (current_counts[away_season] + 4),
                    "recent_margin_diff": np.mean(form[home][-8:] or [0])
                    - np.mean(form[away][-8:] or [0]),
                }
            )
        for r in day.dropna(subset=["home_score", "away_score"]).itertuples():
            margin = r.home_score - r.away_score
            for team, signed_margin in ((r.home_team, margin), (r.away_team, -margin)):
                win = (1 + np.sign(signed_margin)) / 2
                wins[team] += win
                counts[team] += 1
                current_wins[r.season, team] += win
                current_counts[r.season, team] += 1
                form[team].append(signed_margin)

    features = schedule.merge(pd.DataFrame(rows), on="game_id", validate="one_to_one")
    features = features.merge(
        elo_ratings(schedule), on="game_id", how="left", validate="one_to_one"
    )
    features["home_field"] = features.location.ne("Neutral").astype(int)
    features["elo_probability"] = 1 / (
        1 + 10 ** (-(features.elo_diff + 48 * features.home_field) / 400)
    )
    features["rest_diff"] = features.home_rest - features.away_rest
    features["home_win"] = features.home_score.gt(features.away_score).astype(int)
    decisive = (
        features.home_score.notna()
        & features.away_score.notna()
        & features.home_score.ne(features.away_score)
    )
    return features.loc[decisive].copy()


def market_probability(home, away):
    def implied(odds):
        odds = odds.where(np.isfinite(odds) & odds.abs().ge(100))
        return pd.Series(
            np.where(odds < 0, -odds / (100 - odds), 100 / (100 + odds)),
            index=odds.index,
        )

    h, a = implied(home), implied(away)
    return h / (h + a)


def reliability(outcome, probability):
    y, p = np.asarray(outcome), np.asarray(probability)
    bins = np.minimum((p * 10).astype(int), 9)
    return [
        {
            "bin": i,
            "games": int(mask.sum()),
            "mean_probability": float(p[mask].mean()),
            "observed_home_win_rate": float(y[mask].mean()),
        }
        for i in range(10)
        if (mask := bins == i).any()
    ]


def metrics(outcome, probability, *, deterministic=False):
    y, p = np.asarray(outcome), np.asarray(probability)
    if (
        len(y) == 0
        or len(y) != len(p)
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError(
            "Evaluation requires aligned outcomes and finite probabilities in [0, 1]"
        )
    pick = p >= 0.5
    classification = {
        "games": len(y),
        "accuracy": float((pick == y).mean()),
        "precision_home": float(precision_score(y, pick, zero_division=0)),
        "recall_home": float(recall_score(y, pick, zero_division=0)),
    }
    if deterministic:
        return classification
    bins = reliability(y, p)
    return {
        **classification,
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "log_loss": float(log_loss(y, np.clip(p, EPSILON, 1 - EPSILON), labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece": sum(
            b["games"] * abs(b["mean_probability"] - b["observed_home_win_rate"])
            for b in bins
        )
        / len(y),
    }


def baselines(games):
    """Hard picks use 0/1 probabilities; report them as deterministic rules."""
    return {
        "always_home": np.ones(len(games)),
        "historical_win_pct": games.win_rate_diff.ge(0).astype(float),
        "elo": games.elo_probability,
        "spread_favorite": games.spread_line.gt(0).astype(float),
        "moneyline_no_vig": market_probability(
            games.home_moneyline, games.away_moneyline
        ),
    }


def common_market_games(games):
    market = market_probability(games.home_moneyline, games.away_moneyline)
    return games.loc[
        market.notna() & np.isfinite(games.spread_line) & games.spread_line.ne(0)
    ]
