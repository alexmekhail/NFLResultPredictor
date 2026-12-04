"""Capture, seal and grade experimental forecasts in an external archive."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
from math import isfinite
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile

SEASON_DIR = Path(__file__).resolve().parents[1]
REPO = SEASON_DIR.parent
sys.path.insert(0, str(SEASON_DIR))

import pandas as pd

from src.challenger import FEATURE, FROZEN_SEASON, MODEL_VERSION, digest, probability
from src.evaluation import metrics, reliability
from src.schedule_validation import kickoff_times, validate_schedule

SCHEMA = 1
BUFFER = timedelta(minutes=10)
MAX_OBSERVATION_LAG = timedelta(hours=6)
CHAMPION_FEATURES = [
    "home_field", "spread_line", "giveaways_diff", "takeaways_diff",
    "qb_epa_diff", "qb_vs_team_diff", "qb_change_diff",
]
CHAMPION_RECIPE = "lab:spread+turnovers+qb_quality+qb_vs_team+qb_change"


def now_utc():
    return datetime.now(timezone.utc).replace(microsecond=0)


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError("Timestamp is missing")
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("Timestamp requires an explicit offset")
    return result.astimezone(timezone.utc)


def encode(payload):
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def external(path):
    resolved = path.resolve()
    if resolved.is_relative_to(REPO):
        raise ValueError("Shadow outputs must be outside the source checkout")
    return resolved


def read_schedule(season_dir):
    path = season_dir / "data" / "raw" / f"schedule_{FROZEN_SEASON}.csv"
    raw = path.read_bytes()
    schedule = pd.read_csv(BytesIO(raw))
    validate_schedule(schedule)
    schedule = schedule[schedule.season.eq(FROZEN_SEASON) & schedule.game_type.eq("REG")].copy()
    if len(schedule) != 272 or set(schedule.week) != set(range(1, 19)):
        raise ValueError("Expected a complete 2026 regular-season schedule")
    schedule["kickoff"] = kickoff_times(schedule).dt.tz_convert("UTC")
    return schedule, digest(raw)


def week_cutoff(week):
    if week.kickoff.isna().any():
        return None
    return week.kickoff.min().to_pydatetime() - BUFFER


def official_week(season_dir, number):
    path = season_dir / "data" / "processed" / f"predictions_{FROZEN_SEASON}_wk{number}.csv"
    if not path.is_file():
        return None, None
    raw = path.read_bytes()
    picks = pd.read_csv(BytesIO(raw))
    if picks.game_id.duplicated().any():
        raise ValueError("Duplicate official game IDs")
    return picks.set_index("game_id"), digest(raw)


def champion_record(pick, observed):
    if pick.get("model") != CHAMPION_RECIPE:
        return None
    version = pick.get("model_sha256")
    if not isinstance(version, str) or not re.fullmatch(r"[0-9a-f]{64}", version):
        return None
    try:
        generated = timestamp(pick.get("generated_at_utc"))
        p = float(pick.home_win_prob)
    except (ValueError, TypeError):
        return None
    if not timedelta(0) <= observed - generated <= MAX_OBSERVATION_LAG or not 0 <= p <= 1:
        return None
    return {
        "generated_at_utc": generated.isoformat(),
        "observed_published_at_utc": observed.isoformat(),
        "model_version": version,
        "features": CHAMPION_FEATURES,
        "training_data_cutoff_utc": "2026-03-01T00:00:00+00:00",
        "home_win_probability": p,
    }


def capture(season_dir, commit, clock=now_utc):
    artifact_bytes = (season_dir / "experiments" / f"{MODEL_VERSION}.json").read_bytes()
    model = json.loads(artifact_bytes)
    if model["model_version"] != MODEL_VERSION or model["features"] != [FEATURE]:
        raise ValueError("Unexpected frozen challenger artifact")
    schedule, schedule_hash = read_schedule(season_dir)
    started_at = clock()
    output = {
        "schema": SCHEMA, "season": FROZEN_SEASON, "model_version": MODEL_VERSION,
        "source_commit": commit, "schedule_sha256": schedule_hash,
        "observed_at_utc": started_at.isoformat(), "records": [], "coverage": {},
    }
    if timestamp(model["training_data_cutoff_utc"]) >= started_at:
        raise ValueError("Training cutoff must precede the run")
    for number, week in schedule.groupby("week"):
        cutoff = week_cutoff(week)
        if cutoff is None or cutoff <= started_at or week.home_score.notna().any():
            continue
        picks, week_hash = official_week(season_dir, number)
        observed = clock()
        if observed >= cutoff:
            break
        coverage = Counter(scheduled_games=len(week))
        for game in week.itertuples():
            if picks is None or game.game_id not in picks.index:
                coverage["missing_official_pick"] += 1
                continue
            pick = picks.loc[game.game_id]
            if (pick.home_team, pick.away_team) != (game.home_team, game.away_team):
                raise ValueError(f"Official pick teams do not match schedule for {game.game_id}")
            if pick.get("spread_source") != "posted" or not isfinite(float(pick.spread_home)):
                coverage["missing_posted_spread"] += 1
                continue
            spread = -float(pick.spread_home)
            p = probability(model, spread)
            generated = clock()
            if generated >= cutoff:
                break
            champion = champion_record(pick, observed)
            if champion is None:
                coverage["missing_comparable_champion_timing"] += 1
            output["records"].append({
                "game_id": game.game_id, "season": FROZEN_SEASON, "week": int(number),
                "kickoff_utc": game.kickoff.isoformat(),
                "cutoff_utc": cutoff.isoformat(),
                "spread_line": spread, "official_csv_sha256": week_hash,
                "snapshot_id": digest(encode([commit, schedule_hash, week_hash])),
                "challenger": {
                    "generated_at_utc": generated.isoformat(),
                    "model_version": MODEL_VERSION, "artifact_sha256": digest(artifact_bytes),
                    "training_data_cutoff_utc": model["training_data_cutoff_utc"],
                    "features": model["features"], "home_win_probability": p,
                },
                "champion": champion,
            })
        output["coverage"] = dict(coverage)
        output["week"] = int(number)
        break
    return output


def seal(payload, artifact):
    """Apply GitHub's server-side artifact timestamp, then discard late rows."""
    run = artifact["workflow_run"]
    if (payload["schema"] != SCHEMA or payload["season"] != FROZEN_SEASON
            or payload["model_version"] != MODEL_VERSION
            or run["head_sha"] != payload["source_commit"] or run["head_branch"] != "main"
            or artifact["expired"] or not isinstance(artifact["id"], int)):
        raise ValueError("Capture artifact provenance does not match main")
    published = timestamp(artifact["created_at"])
    valid = []
    for row in payload["records"]:
        generated = timestamp(row["challenger"]["generated_at_utc"])
        cutoff = timestamp(row["cutoff_utc"])
        kickoff = timestamp(row["kickoff_utc"])
        if cutoff <= kickoff - BUFFER and generated <= published < cutoff:
            valid.append(row)
    return {
        **payload, "records": valid, "artifact_id": artifact["id"],
        "artifact_sha256": artifact["digest"],
        "workflow_run_id": run["id"],
        "published_at_utc": published.isoformat(),
        "late_rows_excluded": len(payload["records"]) - len(valid),
    }


def report(season_dir, runs, as_of):
    schedule, _ = read_schedule(season_dir)
    weeks = {int(number): week for number, week in schedule.groupby("week")}
    cutoffs = {number: week_cutoff(week) for number, week in weeks.items()}
    current_hashes = {number: official_week(season_dir, number)[1] for number in weeks}
    games = schedule.set_index("game_id")
    latest = {}
    counts = Counter()
    relevant = [run for run in runs if run["season"] == FROZEN_SEASON
                and run["model_version"] == MODEL_VERSION]
    for run in sorted(relevant, key=lambda r: (timestamp(r["published_at_utc"]), r["artifact_id"])):
        published = timestamp(run["published_at_utc"])
        if published > as_of:
            raise ValueError("Archive artifact publication is in the future")
        counts["late_upload_rows"] += run["late_rows_excluded"]
        for row in run["records"]:
            game_id = row["game_id"]
            if game_id not in games.index:
                counts["changed_schedule_rows"] += 1
                continue
            game = games.loc[game_id]
            number = int(game.week)
            cutoff = cutoffs[number]
            generated = timestamp(row["challenger"]["generated_at_utc"])
            if (cutoff is None or game.kickoff != timestamp(row["kickoff_utc"])
                    or row["week"] != number or not generated <= published < cutoff
                    or published >= timestamp(row["cutoff_utc"])):
                counts["changed_schedule_rows"] += 1
                continue
            if row["official_csv_sha256"] != current_hashes[number]:
                counts["superseded_rows"] += 1
                continue
            prior = latest.get(game_id)
            if prior and prior[0]["champion"] is not None and row["champion"] is None:
                # An older paired capture still matches this exact frozen official file.
                continue
            latest[game_id] = (row, published.isoformat())

    paired, upcoming = [], []
    matched_by_week = Counter()
    for game_id, (row, published) in sorted(latest.items()):
        game = games.loc[game_id]
        if pd.isna(game.home_score):
            if game.kickoff > as_of:
                upcoming.append({
                    "game_id": game_id, "week": row["week"], "home_team": game.home_team,
                    "away_team": game.away_team, "kickoff_utc": row["kickoff_utc"],
                    "published_at_utc": published,
                    "home_win_probability": row["challenger"]["home_win_probability"],
                })
        elif game.home_score == game.away_score:
            counts["ties"] += 1
        elif row["champion"] is None:
            counts["completed_without_comparable_champion"] += 1
        else:
            paired.append((int(game.home_score > game.away_score), row))
            matched_by_week[str(row["week"])] += 1
    counts["decisive_games_in_schedule"] = int(
        (schedule.home_score.notna() & schedule.home_score.ne(schedule.away_score)).sum()
    )
    counts["matched_games"] = len(paired)
    outcomes = [outcome for outcome, _ in paired]
    scores = {}
    if paired:
        for side in ("champion", "challenger"):
            p = [row[side]["home_win_probability"] for _, row in paired]
            scores[side] = {
                **metrics(outcomes, p), "reliability": reliability(outcomes, p),
                "confidence_counts": [
                    sum(low <= max(value, 1 - value) < high for value in p)
                    for low, high in zip((0.5, 0.6, 0.7, 0.8, 0.9), (0.6, 0.7, 0.8, 0.9, 1.01))
                ],
                "versions": sorted({row[side]["model_version"] for _, row in paired}),
            }
    recent = max(relevant, key=lambda r: timestamp(r["published_at_utc"]), default=None)
    return {
        "schema": SCHEMA, "season": FROZEN_SEASON, "model_version": MODEL_VERSION,
        "as_of_utc": as_of.isoformat(), "coverage": dict(counts),
        "latest_capture_coverage": recent["coverage"] if recent else {},
        "scores": scores, "matched_by_week": dict(matched_by_week),
        "matched_game_ids": [row["game_id"] for _, row in paired],
        "upcoming": upcoming,
    }


def atomic_write(path, contents):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(contents)
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def publish(root, season_dir, captured, artifact, as_of):
    sealed = seal(captured, artifact)
    revisions = root / "revisions"
    if revisions.is_symlink() or any(file.is_symlink() for file in revisions.glob("*.json")):
        raise ValueError("Archive revision paths must be regular files")
    path = revisions / f'{sealed["artifact_id"]}.json'
    batch = encode(sealed)
    runs = [json.loads(file.read_bytes()) for file in sorted(revisions.glob("*.json"))]
    if path.exists():
        if path.read_bytes() != batch:
            raise ValueError("Refusing to replace an existing archive revision")
    else:
        runs.append(sealed)
    summary = report(season_dir, runs, as_of)
    revisions.mkdir(exist_ok=True)
    if not path.exists():
        # Exclusive creation also protects the archive if a local caller races.
        with path.open("xb") as stream:
            stream.write(batch)
    atomic_write(root / "report.json", encode(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("capture")
    collect.add_argument("--output", type=Path, required=True)
    archive = commands.add_parser("publish")
    archive.add_argument("--capture", type=Path, required=True)
    archive.add_argument("--artifact-metadata", type=Path, required=True)
    archive.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "capture":
        path = external(args.output)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        payload = capture(SEASON_DIR, commit)
        with path.open("xb") as stream:
            stream.write(encode(payload))
        print(f'Captured {len(payload["records"])} experimental forecasts.')
    else:
        root = external(args.archive)
        summary = publish(
            root, SEASON_DIR, json.loads(args.capture.read_bytes()),
            json.loads(args.artifact_metadata.read_bytes()), datetime.now(timezone.utc),
        )
        print(f'## Shadow forecasts\n\nMatched games: {summary["coverage"]["matched_games"]}\n')


if __name__ == "__main__":
    main()
