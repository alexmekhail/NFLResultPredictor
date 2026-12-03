# Allow running directly: `python src/predict.py ...`
if __name__ == "__main__" and __package__ is None:
    import sys, pathlib
    sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
    __package__ = "src"

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import joblib
import pandas as pd
from src.data import get_season_schedule, load_config, save_csv
from src.features import basic_game_features, project_spreads
from src.schedule_validation import locked_weeks, validate_schedule

def main(season: int, week: int, threshold: float | None = None):
    cfg = load_config()
    paths = cfg["paths"]
    prob_thresh = threshold if threshold is not None else float(cfg["output"].get("prob_threshold", 0.5))

    raw = get_season_schedule(season)
    validate_schedule(raw)
    prior_path = Path(paths["raw"]) / f"schedule_{season}.csv"
    now = datetime.now(timezone.utc)
    locked = locked_weeks(raw, now)
    if prior_path.exists():
        locked |= locked_weeks(pd.read_csv(prior_path), now)
    if week in locked:
        raise ValueError(f"Week {week} is at or past kickoff, or its kickoff is unknown")
    # Weeks whose betting lines aren't out yet get a spread projected from the
    # lines posted in earlier weeks, then go through the same model.
    schedule = project_spreads(raw, before_week=week)
    feats = basic_game_features(schedule)

    # Filter to requested week
    upcoming = feats[feats["week" ] == week].copy()
    if upcoming.empty:
        print(f"No games found for season={season}, week={week}.")
        return

    # Predict home win probability
    X = upcoming[["spread_home", "is_home"]].values
    model_path = Path(paths["artifacts"]) / "baseline_logreg.pkl"
    model = joblib.load(model_path)
    proba = model.predict_proba(X)[:, 1]  # P(home wins)

    if not np.isfinite(proba).all() or ((proba < 0) | (proba > 1)).any():
        raise ValueError("Invalid model probabilities")
    if len(upcoming) != int(raw.week.eq(week).sum()):
        raise ValueError(f"Missing prediction features for week {week}")

    # Add preds + winner
    upcoming["home_win_prob"] = proba
    upcoming["generated_at_utc"] = now.isoformat()
    upcoming["model_sha256"] = sha256(model_path.read_bytes()).hexdigest()
    upcoming["pred_home_win"] = (upcoming["home_win_prob"] >= prob_thresh)
    upcoming["predicted_winner"] = upcoming.apply(
        lambda r: r["home_team"] if r["pred_home_win"] else r["away_team"], axis=1
    )
    upcoming["confidence"] = (upcoming["home_win_prob"] - (1 - upcoming["home_win_prob"])).abs()  # distance from 0.5

    # Sort by confidence (strongest picks first)
    upcoming.sort_values("confidence", ascending=False, inplace=True)

    # Save & display
    out_path = f"{paths['processed']}/predictions_{season}_wk{week}.csv"
    cols = ["week", "home_team", "away_team", "spread_home", "spread_source", "home_win_prob", "predicted_winner", "confidence"]
    if week in locked_weeks(raw, datetime.now(timezone.utc)):
        raise ValueError(f"Week {week} crossed kickoff during prediction")
    save_csv(upcoming, out_path)
    save_csv(raw, prior_path)

    # Pretty print
    view = upcoming[cols].copy()
    view["home_win_prob"] = view["home_win_prob"].round(3)
    view["confidence"] = view["confidence"].round(3)
    n_proj = int((upcoming["spread_source"] == "projected").sum())
    if n_proj:
        print(f"Note: {n_proj}/{len(upcoming)} games use a projected spread (no posted line yet).")
    print(f"Threshold = {prob_thresh}. Saved predictions to {out_path}\n")
    print(view.to_string(index=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument("--threshold", type=float, default=None, help="Override config prob threshold (e.g., 0.55)")
    args = parser.parse_args()
    main(args.season, args.week, threshold=args.threshold)
