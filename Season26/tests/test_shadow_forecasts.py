from datetime import timedelta
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from scripts import shadow_forecasts as shadow
from src.challenger import FEATURE, probability


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        workspace = Path(self.temp.name)
        self.season = workspace / "official"
        self.archive = workspace / "archive"
        self.archive.mkdir()
        (self.season / "data" / "raw").mkdir(parents=True)
        (self.season / "data" / "processed").mkdir()
        shutil.copytree(shadow.SEASON_DIR / "experiments", self.season / "experiments")
        self.schedule = self.season / "data" / "raw" / "schedule_2026.csv"
        shutil.copy(shadow.SEASON_DIR / "data" / "raw" / self.schedule.name, self.schedule)
        schedule, _ = shadow.read_schedule(self.season)
        self.week = 13
        games = schedule[schedule.week.eq(self.week)]
        self.game = games.iloc[0]
        self.cutoff = shadow.week_cutoff(games)
        self.generated = self.cutoff - timedelta(hours=1)
        self.picks = self.season / "data" / "processed" / "predictions_2026_wk13.csv"
        self.commit = "a" * 40
        fixture = pd.read_csv(self.schedule)
        fixture.loc[fixture.week.eq(self.week), ["home_score", "away_score"]] = None
        fixture.to_csv(self.schedule, index=False)
        self.write_picks()

    def set_outcome(self, home_score, away_score):
        games = pd.read_csv(self.schedule)
        ids = games.game_id.eq(self.game.game_id)
        games.loc[ids, ["home_score", "away_score"]] = [home_score, away_score]
        games.to_csv(self.schedule, index=False)

    def write_picks(self, **fields):
        pick = {
            "game_id": self.game.game_id, "home_team": self.game.home_team,
            "away_team": self.game.away_team, "spread_source": "posted",
            "spread_home": -4.0, "home_win_prob": 0.67, "model": shadow.CHAMPION_RECIPE,
            "generated_at_utc": (self.generated - timedelta(hours=2)).isoformat(),
            "model_sha256": "b" * 64,
        }
        pick.update(fields)
        pd.DataFrame([pick]).to_csv(self.picks, index=False)

    def artifact(self, *, identifier=1, published=None):
        return {
            "id": identifier, "created_at": (published or self.generated).isoformat(),
            "digest": "sha256:" + "c" * 64, "expired": False,
            "workflow_run": {"id": 456, "head_sha": self.commit, "head_branch": "main"},
        }

    def capture(self):
        return shadow.capture(self.season, self.commit, lambda: self.generated)

    def test_sealed_candidate_uses_official_spread_and_preserves_input(self):
        before = {path: path.read_bytes() for path in (self.schedule, self.picks)}
        capture = self.capture()
        row = capture["records"][0]
        model = json.loads((self.season / "experiments" / "spread-logistic-v1.json").read_bytes())
        self.assertEqual(row["challenger"]["features"], [FEATURE])
        self.assertEqual(row["spread_line"], 4)
        self.assertAlmostEqual(row["challenger"]["home_win_probability"], probability(model, 4))
        verdict = shadow.publish(self.archive, self.season, capture, self.artifact(), self.generated)
        self.assertEqual(len(verdict["upcoming"]), 1)
        self.assertEqual(verdict["coverage"]["matched_games"], 0)
        self.assertEqual({path: path.read_bytes() for path in before}, before)

    def test_pair_grades_same_game_and_excludes_superseded_official_file(self):
        capture = self.capture()
        self.set_outcome(24, 17)
        after = self.cutoff + timedelta(days=4)
        summary = shadow.publish(self.archive, self.season, capture, self.artifact(), after)
        self.assertEqual(summary["matched_game_ids"], [self.game.game_id])
        self.assertEqual(summary["scores"]["challenger"]["accuracy"], 1)
        self.assertEqual(summary["scores"]["champion"]["accuracy"], 1)
        self.assertIsNone(summary["scores"]["champion"]["roc_auc"])
        self.write_picks(home_win_prob=0.71)
        summary = shadow.publish(self.archive, self.season, capture, self.artifact(), after)
        self.assertEqual(summary["coverage"]["matched_games"], 0)
        self.assertEqual(summary["coverage"]["superseded_rows"], 1)

    def test_rescheduled_game_does_not_grade_against_a_different_kickoff(self):
        capture = self.capture()
        fixture = pd.read_csv(self.schedule)
        fixture.loc[fixture.game_id.eq(self.game.game_id), "gametime"] = "09:00"
        fixture.to_csv(self.schedule, index=False)
        after = self.cutoff + timedelta(days=4)
        summary = shadow.publish(self.archive, self.season, capture, self.artifact(), after)
        self.assertEqual(summary["coverage"]["changed_schedule_rows"], 1)
        self.assertEqual(summary["coverage"]["matched_games"], 0)

    def test_upload_at_or_after_cutoff_is_never_prospective(self):
        capture = self.capture()
        for published in (self.cutoff, self.game.kickoff.to_pydatetime() + timedelta(seconds=1)):
            with self.subTest(published=published):
                sealed = shadow.seal(capture, self.artifact(published=published))
                self.assertEqual(sealed["late_rows_excluded"], 1)
                self.assertEqual(sealed["records"], [])

    def test_missing_timing_or_projected_spread_cannot_form_a_pair(self):
        self.write_picks(generated_at_utc=None)
        self.assertIsNone(self.capture()["records"][0]["champion"])
        self.write_picks(spread_source="projected")
        captured = self.capture()
        self.assertEqual(captured["coverage"]["missing_posted_spread"], 1)
        self.assertEqual(captured["records"], [])

    def test_duplicate_publication_is_idempotent_and_conflict_cannot_replace_history(self):
        capture = self.capture()
        for artifact_id in (1, 1, 2):
            shadow.publish(self.archive, self.season, capture, self.artifact(identifier=artifact_id), self.generated)
        revisions = self.archive / "revisions"
        self.assertEqual(len(list(revisions.glob("*.json"))), 2)
        original = (revisions / "1.json").read_bytes()
        report = (self.archive / "report.json").read_bytes()
        capture["records"] = []
        with self.assertRaisesRegex(ValueError, "existing archive revision"):
            shadow.publish(self.archive, self.season, capture, self.artifact(), self.generated)
        self.assertEqual((revisions / "1.json").read_bytes(), original)
        self.assertEqual((self.archive / "report.json").read_bytes(), report)

    def test_workflow_provenance_and_source_checkout_write_guard(self):
        capture = self.capture()
        artifact = self.artifact()
        artifact["workflow_run"]["head_branch"] = "experiment"
        with self.assertRaisesRegex(ValueError, "provenance"):
            shadow.seal(capture, artifact)
        with self.assertRaisesRegex(ValueError, "outside"):
            shadow.external(shadow.SEASON_DIR / "data" / "processed")
