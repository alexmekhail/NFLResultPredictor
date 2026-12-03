import unittest

import pandas as pd

from scripts.monitor import feature_drift, monitor
from test_evaluation import schedule


class MonitorTests(unittest.TestCase):
    def test_reports_stored_picks_by_generation_timing(self):
        games = schedule()
        picks = pd.DataFrame(
            {
                "game_id": games.game_id,
                "home_win_prob": [0.75, 0.4, 0.6],
                "spread_home": [-3, 2, -1],
                "generated_at_utc": ["2025-09-05T00:19Z", "2025-09-14T20:25Z", None],
            }
        )
        report = monitor(games, picks)
        timings = report["stored_predictions"]
        self.assertEqual(timings["timestamp_before_kickoff"]["overall"]["games"], 1)
        self.assertEqual(
            timings["timestamp_at_or_after_kickoff"]["overall"]["games"], 1
        )
        self.assertEqual(timings["timestamp_unknown"]["overall"]["games"], 1)

    def test_standardized_feature_shift(self):
        report = feature_drift(
            {
                "training_features": {
                    "mean": {"spread": 2},
                    "standard_deviation": {"spread": 4},
                },
                "prediction_features_by_week": {
                    "13": {"mean": {"spread": 4}, "missing_rate": {"spread": 0}}
                },
            }
        )
        self.assertEqual(report["13"]["spread"]["mean_shift_in_training_std"], 0.5)
