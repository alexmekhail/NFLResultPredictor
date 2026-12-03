from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from scripts import weekly_update


class WeeklyUpdateTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.paths = {name: root / name for name in ("raw", "processed", "artifacts")}
        for path in self.paths.values():
            path.mkdir()
        self.args = SimpleNamespace(ahead=1, today="2026-09-01")
        config = {"season": 2026, "paths": self.paths}
        self.enterContext(
            patch.object(weekly_update, "load_config", return_value=config)
        )
        path = Path(__file__).resolve().parents[1] / "data/raw/schedule_2026.csv"
        self.schedule = pd.read_csv(path).assign(
            home_score=float("nan"), away_score=float("nan")
        )
        self.schedule = self.schedule[self.schedule.game_type.eq("REG")]
        clock = self.enterContext(
            patch.object(weekly_update, "datetime", wraps=datetime)
        )
        clock.now.return_value = datetime(2026, 9, 1, tzinfo=timezone.utc)
        self.schedule_path = self.paths["raw"] / "schedule_2026.csv"
        self.schedule.to_csv(self.schedule_path, index=False)
        self.archive = self.paths["processed"] / "predictions_2026_wk1.csv"
        self.archive.write_text("prior")

    def test_failure_preserves_artifacts(self):
        original = self.schedule_path.read_bytes()
        with patch.object(
            weekly_update, "get_season_schedule", return_value=self.schedule
        ):
            with patch.object(
                weekly_update, "predict", side_effect=RuntimeError("download failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "download failed"):
                    weekly_update.main(self.args)
        self.assertEqual(self.schedule_path.read_bytes(), original)
        self.assertEqual(self.archive.read_text(), "prior")

    def test_partial_refresh_preserves_schedule(self):
        original = self.schedule_path.read_bytes()
        with patch.object(
            weekly_update, "get_season_schedule", return_value=self.schedule.iloc[:-1]
        ):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                weekly_update.main(self.args)
        self.assertEqual(self.schedule_path.read_bytes(), original)

    def test_locked_week_preserved_on_repeat(self):
        self.schedule.loc[self.schedule.week.eq(1), "gameday"] = "2026-09-01"
        self.schedule.loc[self.schedule.week.eq(1), "gametime"] = "00:00"
        weekly_update.datetime.now.return_value = datetime(
            2026, 9, 1, 5, tzinfo=timezone.utc
        )

        def predict(args, cfg, current_schedule):
            self.assertEqual(args.weeks, [2])
            dest = cfg["paths"]["processed"]
            dest.mkdir()
            for week in args.weeks:
                (dest / f"predictions_2026_wk{week}.csv").write_text("new")

        with patch.object(
            weekly_update, "get_season_schedule", return_value=self.schedule
        ):
            with patch.object(weekly_update, "predict", side_effect=predict):
                weekly_update.main(self.args)
                first = self.schedule_path.read_bytes()
                weekly_update.main(self.args)
        self.assertEqual(self.archive.read_text(), "prior")
        self.assertEqual(self.schedule_path.read_bytes(), first)
