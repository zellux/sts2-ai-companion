from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coach_series import Series


def frame(session, screen, action, **extra):
    return dict(session=session, token="token", screen=screen, actions=[dict(type=action)], **extra)


class SeriesTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "test.progress.json"

    def test_loss_then_ten_wins_with_repeated_frames(self):
        series = Series(self.path, 10, "digest")
        for i in range(11):
            sid = str(i)
            self.assertTrue(series.accept(frame(sid, "StartRun", "solo"), 1))
            series.accept(frame(sid, "NMapScreen", "travel"), 2)
            self.assertFalse(series.complete)
            result = frame(sid, "GameOver", "return_menu", result_id=sid, won=i > 0,
                           floor=50, act=3)
            series.accept(result, 3)
            series.accept(result, 4)
            self.assertEqual(series.wins, i)
        self.assertTrue(Series(self.path, 10, "digest").complete)
        with self.assertRaises(ValueError):
            Series(self.path, 10, "other")

    def test_mandatory_timeline_between_games(self):
        from coach_series import series_frame
        series = Series(self.path, 10, "digest")
        series.accept(frame("a", "NMapScreen", "travel"), 1)
        series.accept(frame("a", "GameOver", "return_menu", result_id="1", won=True, floor=48, act=3), 2)
        for t in ("timeline_open", "timeline_reveal", "timeline_continue", "timeline_confirm", "timeline_back"):
            manual = frame("b", "StartRun", t, status="manual")
            self.assertEqual(series_frame(manual)["status"], "run")
            self.assertEqual(manual["status"], "manual")
            self.assertEqual(series.accept(series_frame(manual), 3), t == "timeline_open")
        self.assertFalse(series.accept(frame("b", "StartRun", "solo"), 4))
        self.assertEqual(series.wins, 1)
        unrelated = frame("b", "StartRun", "abandon", status="manual")
        self.assertEqual(series_frame(unrelated)["status"], "manual")
        self.assertEqual(series_frame(dict(manual, token=None))["status"], "manual")

    def test_unrelated_game_or_unverified_result(self):
        series = Series(self.path, 10, "digest")
        with self.assertRaises(ValueError):
            series.accept(frame("a", "GameOver", "return_menu", result_id="1", won=True), 1)
        series.accept(frame("a", "NMapScreen", "travel"), 2)
        with self.assertRaises(ValueError):
            series.accept(frame("b", "StartRun", "solo"), 3)
        with self.assertRaises(ValueError):
            series.accept(frame("a", "GameOver", "return_menu", result_id="1", won="false"), 4)
        self.assertEqual(series.wins, 0)
