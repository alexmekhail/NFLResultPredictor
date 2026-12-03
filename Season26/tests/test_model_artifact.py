from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import pandas as pd

from src import predict, train
from test_evaluation import schedule


class LegacyArtifactTests(unittest.TestCase):
    def test_invalid_artifact_preserves_existing_csv(self):
        games = schedule().assign(
            home_score=float("nan"), away_score=float("nan"), spread_line=3
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = dict.fromkeys(["raw", "processed", "artifacts"], directory)
            original = root / "predictions_2025_wk1.csv"
            original.write_text("published")
            (root / "baseline_logreg.pkl").write_bytes(b"")
            with (
                patch.object(predict, "get_season_schedule", return_value=games),
                patch.object(
                    predict, "load_config", return_value={"paths": paths, "output": {}}
                ),
                patch.object(predict, "datetime", wraps=datetime) as clock,
            ):
                clock.now.return_value = datetime(2025, 9, 1, tzinfo=timezone.utc)
                with self.assertRaises(EOFError):
                    predict.main(2025, 1)
            self.assertEqual(original.read_text(), "published")
            self.assertFalse((root / "schedule_2025.csv").exists())

    def test_legacy_training_is_reproducible_and_loadable(self):
        snapshot = (
            Path(__file__).resolve().parents[1] / "data/raw/schedule_train_2025.csv"
        )
        games = pd.read_csv(snapshot)
        with TemporaryDirectory() as directory:
            config = {
                "season": 2026,
                "train_seasons": [2025],
                "paths": dict.fromkeys(["artifacts", "reports"], directory),
                "model": {"test_size": 0.2, "class_weight": "balanced"},
                "output": {"prob_threshold": 0.5},
            }
            artifact = Path(directory) / "baseline_logreg.pkl"
            with (
                patch.object(train, "load_config", return_value=config),
                patch.object(
                    train, "download_training_raw", return_value={"schedule": games}
                ),
            ):
                train.main()
                first = joblib.load(artifact).predict_proba([[-3, 1], [3, 1]])
                train.main()
                second = joblib.load(artifact).predict_proba([[-3, 1], [3, 1]])
            self.assertTrue((first == second).all())
            self.assertTrue(((0 <= first) & (first <= 1)).all())
