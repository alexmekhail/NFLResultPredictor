"""Schedule checks shared by evaluation and the weekly publisher."""

from datetime import timedelta

import numpy as np
import pandas as pd

TEAMS = set(
    "ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX JAC KC LA LAC LAR LV MIA MIN NE NO NYG NYJ OAK PHI PIT SD SEA SF STL TB TEN WAS WSH".split()
)
GAME_TYPES = {"REG", "WC", "DIV", "CON", "SB"}
EASTERN = "America/New_York"


def validate_schedule(games):
    required = {
        "game_id",
        "season",
        "week",
        "game_type",
        "gameday",
        "gametime",
        "location",
        "away_team",
        "home_team",
        "away_score",
        "home_score",
    }
    if missing := required.difference(games.columns):
        raise ValueError(f"Missing schedule columns: {sorted(missing)}")
    if games.empty or games.game_id.isna().any() or games.game_id.duplicated().any():
        raise ValueError("Schedule must have unique, nonempty game IDs")
    if (
        not games.home_team.isin(TEAMS).all()
        or not games.away_team.isin(TEAMS).all()
        or games.home_team.eq(games.away_team).any()
    ):
        raise ValueError("Invalid schedule team")
    parts = games.game_id.str.extract(r"^(\d{4})_(\d{2})_([A-Z]+)_([A-Z]+)$")
    days = pd.to_datetime(games.gameday, format="%Y-%m-%d", errors="coerce")
    if (
        days.isna().any()
        or not parts[0].eq(games.season.astype(str)).all()
        or not parts[1].eq(games.week.astype(str).str.zfill(2)).all()
        or not parts[2].eq(games.away_team).all()
        or not parts[3].eq(games.home_team).all()
        or not days.dt.year.sub(games.season).isin([0, 1]).all()
        or not games.game_type.isin(GAME_TYPES).all()
        or not games.location.isin(["Home", "Neutral"]).all()
    ):
        raise ValueError("Invalid game ID, date, season, week, type, or location")
    last_regular = np.where(games.season >= 2021, 18, 17)
    regular = games.game_type.eq("REG")
    if not (
        (regular & games.week.between(1, last_regular))
        | (~regular & games.week.between(last_regular + 1, last_regular + 4))
    ).all():
        raise ValueError("Week outside regular season or playoff range")
    scores = games[["home_score", "away_score"]]
    numeric = scores.apply(pd.to_numeric, errors="coerce")
    if (
        scores.notna().ne(numeric.notna()).any().any()
        or scores.home_score.isna().ne(scores.away_score.isna()).any()
        or (~np.isfinite(numeric.stack())).any()
        or (numeric.stack() < 0).any()
        or (numeric.stack() % 1 != 0).any()
    ):
        raise ValueError("Invalid or partial game score")


def kickoff_times(games):
    return pd.to_datetime(
        games.gameday + " " + games.gametime.fillna("").astype(str),
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    ).dt.tz_localize(EASTERN, ambiguous="NaT", nonexistent="NaT")


def locked_weeks(games, now, publication_buffer=timedelta(0)):
    kickoff = kickoff_times(games)
    locked = (
        kickoff.isna()
        | kickoff.le(now + publication_buffer)
        | games.home_score.notna()
        | games.away_score.notna()
    )
    return set(games.loc[locked, "week"])
