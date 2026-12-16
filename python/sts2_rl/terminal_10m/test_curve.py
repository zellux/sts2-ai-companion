import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .overnight import SETTINGS, reference_schedule
from .curve import compare, render, summarize
from .env import TrainingSeeds
from .overnight import MAX_PASSES, POOL, SIZE, START, next_size, tier, training_offsets


class CurveTests(unittest.TestCase):
    def test_map_pairing_and_dev_guard(self):
        seeds = ["A", "B"]
        reports = [
            {"config": {"seed": i, "sample": True, "checkpoint_sha256": "sha"},
             "split": "stage6_dev", "truncations": 0, "act3_boss_arrivals": 1,
             "episodes": [{"seed": "A", "phase": "victory" if i == 1 else "game_over"},
                          {"seed": "B", "phase": "game_over"}]}
            for i in (1, 2, 3)
        ]
        p = summarize(reports, seeds, "sha", 4)
        self.assertEqual(p["map_rates"], [1 / 3, 0])
        self.assertEqual((p["games"], p["attempts"], p["wins"]), (1024, 6, 1))
        self.assertEqual(compare(p["map_rates"], p["map_rates"])["high_pp"], 0)
        reports[0]["split"] = "stage6_test"
        with self.assertRaises(ValueError):
            summarize(reports, seeds, "sha", 4)

    def test_live_step_cap_is_reported_and_other_invalid_evaluations_still_fail(self):
        limited = dict(seed="B", phase="card_select", terminated=False, steps=2500, truncation="step_limit")
        report = dict(config=dict(seed=1, sample=True, checkpoint_sha256="sha", max_steps=2500),
                      split="stage6_dev", truncations=1, act3_boss_arrivals=1,
                      episodes=[dict(seed="A", phase="victory"), limited])
        result = summarize([report], ["A", "B"], "sha", 128)
        self.assertEqual((result["wins"], result["attempts"], result["step_limits"]), (1, 2, 1))
        for change in (dict(truncation="unsupported"), dict(steps=1), dict(terminated=True),
                       dict(phase="victory"), dict(truncation=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize([dict(report, episodes=[report["episodes"][0], limited | change])],
                          ["A", "B"], "sha", 128)

    def test_export_with_zero_arrivals(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            points = [dict(round=i, games=i * SIZE, wins=0, attempts=180, arrivals=0,
                           map_rates=[0] * 60, sha256="abc") for i in (0, 1)]
            render(out, "完成", [{"round": 1, "wins": 0}], points)
            self.assertNotIn("__CURVE_DATA__", (out / "index.html").read_text())
            self.assertEqual(json.loads((out / "curve.json").read_text())["dev"][1]["change_pp"], 0)
            self.assertEqual(len((out / "curve.csv").read_text().splitlines()), 3)

    def test_control_schedule_records_actual_batches_and_checks(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            state = dict(manifest=dict(sha256="abc", start=START, settings=SETTINGS),
                         batches=[{}, {"size": 512}], points=[dict(round=2, games=768, wins=2)])
            (out / "state.json").write_text(json.dumps(state))
            for i in (1, 2, 3):
                (out / f"dev-002-{i}.json").write_text(json.dumps({"act1_clears": 40}))
            schedule = reference_schedule(out, "abc")
            self.assertEqual(schedule["sizes"], [256, 512])
            self.assertEqual(schedule["points"][0]["act1"], 120)
            state["manifest"]["entropy_coef"] = 0.0
            state["batches"].append({"size": 512})
            (out / "state.json").write_text(json.dumps(state))
            matched = reference_schedule(out, "abc", match_no_entropy=True)
            self.assertEqual(matched["label"], "B")
            self.assertEqual(matched["sizes"], [256, 512])
            with self.assertRaises(ValueError):
                reference_schedule(out, "abc")
            with self.assertRaises(ValueError):
                reference_schedule(out, "other")

    def test_tiers_and_seed_limit(self):
        points = [{"round": 4, "wins": 7}]
        self.assertEqual([i for i in range(9) if tier(i, i * SIZE, points)], [0, 1, 2, 4, 8])
        self.assertTrue(tier(9, POOL, points))
        self.assertEqual(TrainingSeeds().at(training_offsets(POOL - 1, 1)[0]), "S6TR99999")
        self.assertEqual(sorted(training_offsets(POOL, POOL)), list(range(START, START + POOL)))
        self.assertEqual(training_offsets(POOL, 256), training_offsets(POOL, 512)[:256])
        with self.assertRaises(ValueError):
            training_offsets(POOL - 1, 2)
        with self.assertRaises(ValueError):
            training_offsets(POOL * MAX_PASSES, 1)

    def test_growth_needs_four_comparable_checks(self):
        points = [{"round": i, "wins": n} for i, n in enumerate([7, 4, 5, 6])]
        self.assertEqual(next_size(points[:3]), 256)
        self.assertEqual(next_size(points), 512)
        self.assertTrue(tier(5, 1280, points))
        self.assertEqual(next_size(points + [{"wins": 8, "size": 512}]), 512)
        self.assertEqual(next_size([{"wins": 1, "size": 512}] * 4), 1024)
        self.assertEqual(next_size([{"wins": 1, "size": 1024}] * 4), 1024)
        self.assertEqual(next_size([{"wins": i} for i in (1, 2, 4, 6)]), 256)
