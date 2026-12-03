from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "api"))
from _nfl import _kickoff, grade_week, season_summary


class DashboardTests(unittest.TestCase):
    def test_current_season_has_valid_probabilities_and_results(self):
        season = season_summary()
        week = season["current_week"]
        self.assertIn(week, season["weeks"])
        games = grade_week(1)["games"]
        self.assertTrue(games)
        for game in games:
            p = game["home_win_prob"]
            self.assertLessEqual(0, p)
            self.assertLessEqual(p, 1)
            expected = game["home_team"] if p >= 0.5 else game["away_team"]
            self.assertEqual(game["predicted_winner"], expected)
            self.assertIn("generated_at_utc", game)
        self.assertTrue(season["results_through"])

    def test_missing_predictions(self):
        self.assertEqual(grade_week(99)["games"], [])

    def test_kickoff_includes_the_eastern_offset_on_both_sides_of_dst(self):
        self.assertEqual(
            _kickoff({"gameday": "2026-10-29", "gametime": "20:15"}),
            "2026-10-29T20:15-04:00",
        )
        self.assertEqual(
            _kickoff({"gameday": "2026-11-05", "gametime": "20:15"}),
            "2026-11-05T20:15-05:00",
        )
        self.assertEqual(_kickoff({"gameday": "2026-11-05"}), "2026-11-05")
