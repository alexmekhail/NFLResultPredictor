"""Training and inference for the frozen spread-only shadow candidate."""

from hashlib import sha256
from math import exp, isfinite

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_VERSION = "spread-logistic-v1"
FEATURE = "spread_line"
FIRST_YEAR = 2013
FROZEN_SEASON = 2026


def logistic(c=1.0):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=1000),
    )


def training_games(schedule):
    """Use decisive results and keep all eligible training games for median imputation."""
    scores = schedule[["home_score", "away_score"]]
    games = schedule[scores.notna().all(axis=1) & scores.home_score.ne(scores.away_score)]
    games = games[["game_id", "season", "gameday", FEATURE, "home_score", "away_score"]].copy()
    games[FEATURE] = games[FEATURE].where(np.isfinite(games[FEATURE]))
    games["home_win"] = games.home_score.gt(games.away_score).astype(int)
    return games.sort_values(["season", "gameday", "game_id"])


def fit_spread(games):
    if games.home_win.nunique() != 2 or games[FEATURE].notna().sum() == 0:
        raise ValueError("Spread training needs posted lines and both outcomes")
    return logistic().fit(games[[FEATURE]], games.home_win)


def frozen_parameters(model):
    scaler = model.named_steps["standardscaler"]
    classifier = model.named_steps["logisticregression"]
    return {
        "mean": float(scaler.mean_[0]),
        "scale": float(scaler.scale_[0]),
        "coefficient": float(classifier.coef_[0, 0]),
        "intercept": float(classifier.intercept_[0]),
    }


def probability(artifact, spread_line):
    params = artifact["parameters"]
    mean, scale, coefficient, intercept = (
        params[key] for key in ("mean", "scale", "coefficient", "intercept")
    )
    if not all(map(isfinite, (mean, scale, coefficient, intercept, spread_line))) or scale <= 0:
        raise ValueError("Invalid spread or frozen model parameters")
    logit = coefficient * ((spread_line - mean) / scale) + intercept
    tail = exp(-abs(logit))
    return 1 / (1 + tail) if logit >= 0 else tail / (1 + tail)


def digest(data):
    return sha256(data).hexdigest()
