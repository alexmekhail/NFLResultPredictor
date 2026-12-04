import unittest

import numpy as np
import pandas as pd

from src.evaluation import market_probability, metrics, schedule_features
from src.feature_lab import ROLLING_STATS, pregame_team_features
from src.schedule_validation import locked_weeks, validate_schedule


def schedule():
    return pd.DataFrame(
        {
            "game_id": ["2025_01_DAL_PHI", "2025_02_PHI_KC", "2025_03_PHI_LA"],
            "season": [2025] * 3,
            "week": [1, 2, 3],
            "game_type": ["REG"] * 3,
            "gameday": ["2025-09-04", "2025-09-14", "2025-09-21"],
            "gametime": ["20:20", "16:25", "13:00"],
            "location": ["Home", "Home", "Neutral"],
            "away_team": ["DAL", "PHI", "PHI"],
            "home_team": ["PHI", "KC", "LA"],
            "home_score": [24, 20, 23],
            "away_score": [20, 17, 19],
            "home_rest": [7, 7, 7],
            "away_rest": [7, 10, 7],
        }
    )


class ScheduleTests(unittest.TestCase):
    def test_valid_schedule(self):
        validate_schedule(schedule())

    def test_invalid_inputs(self):
        for bad in (
            schedule().drop(columns="home_score"),
            schedule().iloc[[0, 0]],
            schedule().assign(home_team="ZZZ"),
            schedule().assign(week=24),
            schedule().assign(season=2026),
            schedule().assign(home_score=np.nan),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_schedule(bad)

    def test_kickoff_locks_without_final_score(self):
        games = schedule().assign(home_score=np.nan, away_score=np.nan)
        games.loc[1, "gametime"] = None
        self.assertEqual(locked_weeks(games, pd.Timestamp("2025-09-05T00:19Z")), {2})
        self.assertEqual(locked_weeks(games, pd.Timestamp("2025-09-05T00:20Z")), {1, 2})

    def test_current_and_future_results_do_not_change_pregame_features(self):
        games = schedule()
        reference = schedule_features(games).set_index("game_id")
        games.loc[1:, "home_score"] = 50
        changed = schedule_features(games.iloc[::-1]).set_index("game_id")
        columns = [
            "win_rate_diff",
            "season_win_rate_diff",
            "recent_margin_diff",
            "elo_diff",
        ]
        pd.testing.assert_frame_equal(
            reference.iloc[:2][columns], changed.loc[reference.index[:2], columns]
        )
        self.assertEqual(reference.iloc[1].recent_margin_diff, -4)
        self.assertNotEqual(
            reference.iloc[2].recent_margin_diff,
            changed.loc[reference.index[2]].recent_margin_diff,
        )

    def test_rolling_team_stats_use_previous_games(self):
        data = pd.DataFrame(
            {
                "team": ["PHI"] * 3,
                "game_id": ["a", "b", "c"],
                "season": [2025] * 3,
                "gameday": ["2025-09-01", "2025-09-08", "2025-09-15"],
                "win": [1, 0, 1],
                **{stat: [2, 8, 100] for stat in ROLLING_STATS},
            }
        )
        output = pregame_team_features(data, window=2)
        self.assertTrue(pd.isna(output.iloc[0].roll_off_epa))
        self.assertEqual(output.iloc[2].roll_off_epa, 5)
        self.assertEqual(output.iloc[2].winpct, 0.5)


class MetricTests(unittest.TestCase):
    def test_no_vig_probability(self):
        p = market_probability(
            pd.Series([-150, -110, 0, np.nan]), pd.Series([130, -110, 100, 100])
        )
        self.assertAlmostEqual(p.iloc[0], 0.6 / (0.6 + 100 / 230))
        self.assertEqual(p.iloc[1], 0.5)
        self.assertTrue(p.iloc[2:].isna().all())

    def test_probability_metrics(self):
        report = metrics([0, 1], [0.25, 0.75])
        self.assertEqual(report["accuracy"], 1)
        self.assertEqual(report["brier"], 0.0625)
        self.assertAlmostEqual(report["log_loss"], -np.log(0.75))
        self.assertAlmostEqual(report["ece"], 0.25)
        self.assertIsNone(metrics([1], [0.75])["roc_auc"])
        with self.assertRaises(ValueError):
            metrics([1], [1.1])

    def test_deterministic_metrics_only_measure_classification(self):
        scored = metrics([0, 1], [1, 1], deterministic=True)
        self.assertEqual(scored["accuracy"], 0.5)
        self.assertNotIn("log_loss", scored)
        self.assertNotIn("brier", scored)
