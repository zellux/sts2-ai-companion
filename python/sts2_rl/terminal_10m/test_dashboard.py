import json
import unittest

from .dashboard import compact_live_page, dashboard_data, render_dashboard


class DashboardTest(unittest.TestCase):
    def test_standalone_and_served_match_without_changing_training_records(self):
        rows = [dict(round=i, wins=i, transitions=100, head_weights=[i], unused="extra")
                for i in range(1, 23)]
        chart = dict(config=dict(arm="F5"), training=rows)
        template = "const data = __DATA__;\nif (data.fields) {}"
        original = json.dumps(chart)
        page = render_dashboard(template, chart)
        self.assertEqual(page, compact_live_page(template.replace("__DATA__", original)))
        self.assertEqual(page, compact_live_page(page))
        self.assertEqual(json.dumps(chart), original)
        self.assertNotIn("unused", page)
        packed = dashboard_data(chart)
        f6 = dashboard_data(dict(chart, config=dict(arm="F6")))
        self.assertEqual(f6["training"], packed["training"])
        self.assertEqual(f6["config"]["arm"], "F6")
        self.assertEqual(packed["heads"]["head_weights"], [22])
        decoded = [dict(zip(packed["fields"], r)) for r in packed["training"]]
        self.assertEqual([r["wins"] for r in decoded], list(range(1, 23)))
        self.assertEqual([r["round"] for r in decoded if "transitions" in r],
                         [1, *range(3, 23)])

    def test_empty_and_other_arms(self):
        for arm, rows in (("F5", []), ("F4", [{"mix": []}])):
            chart = dict(config=dict(arm=arm), training=rows)
            self.assertEqual(json.loads(render_dashboard("__DATA__", chart)), chart)

    def test_aux_history_survives_compaction(self):
        rows = [dict(round=83), dict(round=84, aux_loss=.2, aux_samples=4)]
        parts = dict(hp=.2, block=.1, hits=.0, lethal=.1)
        rows.extend(dict(round=i, aux_loss=.1, aux_samples=20, aux_losses=parts) for i in range(85, 120))
        packed = dashboard_data(dict(config=dict(arm="F7"), training=rows))
        decoded = [dict(zip(packed["fields"], r)) for r in packed["training"]]
        self.assertIsNone(decoded[0]["aux_loss"])
        self.assertIsNone(decoded[1]["aux_losses"])
        self.assertEqual(decoded[1]["aux_samples"], 4)
        self.assertEqual(decoded[2]["aux_losses"], parts)
        self.assertNotIn("transitions", decoded[2])
