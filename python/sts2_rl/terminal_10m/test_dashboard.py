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
        self.assertEqual(packed["heads"]["head_weights"], [22])
        decoded = [dict(zip(packed["fields"], r)) for r in packed["training"]]
        self.assertEqual([r["wins"] for r in decoded], list(range(1, 23)))
        self.assertEqual([r["round"] for r in decoded if "transitions" in r],
                         [1, *range(3, 23)])

    def test_f9_preserves_adaptive_and_trace_metrics(self):
        row = dict(next_lr=4e-6, victory_sign_disagreement=0.12, victory_long_std=0.2)
        heads = dashboard_data(dict(config=dict(arm="F9"), training=[row]))["heads"]
        for key, value in row.items():
            self.assertEqual(heads[key], value)

    def test_empty_and_other_arms(self):
        for arm, rows in (("F5", []), ("F4", [{"mix": []}])):
            chart = dict(config=dict(arm=arm), training=rows)
            self.assertEqual(json.loads(render_dashboard("__DATA__", chart)), chart)
