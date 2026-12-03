"""
Weekly refresh: grade finished games and re-predict upcoming weeks.

    python Season26/scripts/weekly_update.py              # current week .. +7
    python Season26/scripts/weekly_update.py --ahead 4

1. Re-downloads data/raw/schedule_<season>.csv, which carries final scores, so
   the API grades every finished game automatically.
2. Re-runs scripts/predict_lab.py for the current NFL week (Tuesday through
   Monday Night Football, US Eastern) and the next `--ahead` weeks, skipping
   any week that has reached its kickoff cutoff — committed picks for a week
   in progress are never rewritten.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse
from tempfile import TemporaryDirectory
import logging
from types import SimpleNamespace
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.data import get_season_schedule, load_config
from src.schedule_validation import locked_weeks, validate_schedule
from scripts.predict_lab import DEFAULT_GROUPS, main as predict

LAST_REG_WEEK = 18
LOGGER = logging.getLogger(__name__)


def today_eastern():
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/New_York")).date()
    except Exception:
        return datetime.now(timezone(timedelta(hours=-5))).date()


def main(args):
    cfg = load_config()
    season = int(cfg["season"])
    if args.ahead < 0:
        raise ValueError("--ahead must be nonnegative")
    paths = {name: pathlib.Path(path) for name, path in cfg["paths"].items()}
    sched = get_season_schedule(season)
    validate_schedule(sched)
    reg = sched[sched.game_type.eq("REG")]
    if set(reg.week) != set(range(1, LAST_REG_WEEK + 1)) or len(reg) != 272:
        raise ValueError("Incomplete regular-season schedule")

    schedule_name = f"schedule_{season}.csv"
    prior_path = paths["raw"] / schedule_name
    now = datetime.now(timezone.utc)
    buffer = timedelta(minutes=10)
    locked = locked_weeks(reg, now, buffer)
    if prior_path.exists():
        prior = pd.read_csv(prior_path)
        old_reg = prior[prior.game_type.eq("REG")]
        old_final = old_reg[old_reg.home_score.notna() & old_reg.away_score.notna()]
        if not set(old_final.game_id).issubset(reg.loc[reg.home_score.notna(), "game_id"]):
            raise ValueError("Refresh is missing previously recorded results")
        locked |= locked_weeks(old_reg, now, buffer)

    ends = reg.groupby("week").gameday.max()
    today = (datetime.strptime(args.today, "%Y-%m-%d").date() if args.today else today_eastern()).isoformat()
    current = next((int(w) for w, d in ends.items() if today <= d), None)
    weeks = [int(w) for w in ends.index if current is not None
             and current <= w <= current + args.ahead and w not in locked]
    if locked:
        print(f"Not regenerating locked week(s) {sorted(locked)}", flush=True)

    with TemporaryDirectory(prefix=".weekly-", dir=paths["raw"].parent) as directory:
        stage = pathlib.Path(directory)
        schedule_path = stage / schedule_name
        sched.to_csv(schedule_path, index=False)
        staged_paths = dict(paths, artifacts=stage / "artifacts", processed=stage / "processed")
        if weeks:
            predict(SimpleNamespace(weeks=weeks, groups=DEFAULT_GROUPS, window=8, win_seasons=3),
                    dict(cfg, paths=staged_paths), current_schedule=sched)
            if set(weeks) & locked_weeks(reg, datetime.now(timezone.utc), buffer):
                raise ValueError("A prediction week crossed the publication cutoff during training")

        # Check every staged replacement before modifying published files.
        replacements = []
        for name in ("artifacts", "processed"):
            source = staged_paths[name]
            if source.exists():
                paths[name].mkdir(parents=True, exist_ok=True)
                for item in sorted(source.iterdir()):
                    target = paths[name] / item.name
                    if name == "processed" and target.is_file():
                        old, new = pd.read_csv(target), pd.read_csv(item)
                        if "generated_at_utc" in old and old.drop(columns="generated_at_utc").equals(
                                new.drop(columns="generated_at_utc")):
                            continue
                    replacements.append((item, target))
        for item, target in replacements:
            item.replace(target)
        schedule_path.replace(prior_path)
    print(f"Schedule refreshed. Today {today} (ET); current week: {current}.", flush=True)
    LOGGER.info("refresh_complete season=%s current_week=%s games=%s updated_weeks=%s",
                season, current, len(sched), weeks)
    if not weeks:
        print("No unstarted weeks to predict.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ahead", type=int, default=7, help="weeks past the current one to predict")
    ap.add_argument("--today", help="override today's date (YYYY-MM-DD), for testing")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main(ap.parse_args())
