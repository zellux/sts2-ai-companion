"""Run with .venv/bin/python python/test_live_coach.py."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock

from coach_f5 import live_candidates
from coach_decision import Decision
from live_coach import (
    EN, ZH, AutoCombat, StableDecision, describe, describe_decision, demo_frame, panel_labels, load_ui, receive, save_ui, stale_state,
)


class LiveCoachTest(unittest.TestCase):
    def test_manual_language(self):
        self.assertEqual(EN.keys(), ZH.keys())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "coach-language"
            self.assertIs(load_ui(path), EN)
            for ui in (ZH, EN):
                save_ui(ui, path)
                self.assertIs(load_ui(path), ui)
        state = dict(round=1, energy=1, player=dict(hp=32, block=5),
                     hand=[dict(label="Strike")], enemies=[],
                     actions=[dict(type="play", slot=0), dict(type="end")])
        ranking = [(0, .8), (1, .2)]
        for ui, slot, end in [(ZH, "第 1 张", "结束回合"), (EN, "Card 1", "End Turn")]:
            lines = describe(state, ranking, ui)
            self.assertIn(slot, lines[1])
            self.assertIn("Strike", lines[1])
            self.assertIn(end, lines[-1])
            changed = Decision([(0, .2), (1, .8)], 11, 2, 1)
            lines = describe_decision(dict(state, status="play"), changed, ui)
            self.assertIn(slot, lines[1])
            self.assertIn("11", lines[3])
            self.assertIn(end, lines[4])

    def test_panel_keeps_search_order_and_original_target_slots(self):
        for ui in (EN, ZH):
            state, decision = demo_frame(ui is ZH)
            self.assertFalse(state.get("token"))
            labels = panel_labels(state, decision, ui)
            self.assertEqual(labels["incoming"], 12)
            self.assertIn("#1", labels[0])
            self.assertIn(state["hand"][0]["label"], labels[decision.prior])
            self.assertIn("3 " + state["hand"][2]["label"], labels["line"])
            self.assertIn(2, labels)

    def test_run_panel_distinguishes_matching_rooms_and_prior_outside_top_three(self):
        state = dict(status="run", screen="Map", act=1, floor=4, hp=60, gold=40,
                     actions=[dict(type="travel", kind="Monster", label=f"({i}, 5)") for i in range(4)])
        decision = Decision([(2, .2), (1, .1), (0, .1)], 4, 1, 3)
        labels = panel_labels(state, decision, ZH)
        self.assertIn("(2, 5)", labels[2])
        self.assertIn("(3, 5)", labels[3])
        self.assertIn("40", labels["context"][1])

    def test_auto(self):
        auto, sock = AutoCombat(), Mock()
        s = dict(status="play", token="a", battle="one", peer=("127.0.0.1", 41000),
                 actions=[{"type": "end"}], round=1, hand=[])
        now = int(time.time()*1000)
        auto.step(sock, s, 0, now)
        auto.arm(s)
        auto.step(sock, s, 0, now)
        auto.ready_at = 0
        auto.step(sock, s, 0, now-800)
        sock.sendto.assert_not_called()
        auto.step(sock, s, 0, now)
        auto.step(sock, s, 0, now)
        auto.step(sock, dict(s, token="b"), 0, now)
        auto.step(sock, dict(s, token="c", round=2), 0, now)
        sock.sendto.assert_called_once()
        auto.step(sock, dict(s, token="d", round=2, hand=[{}]), 0, now)
        self.assertEqual(sock.sendto.call_count, 2)
        auto.observe(dict(s, status="busy"))
        self.assertEqual(auto.battle, "one")
        for change in (dict(status="idle"), dict(status="manual"), dict(status="offline"), dict(battle="two")):
            auto.arm(s)
            auto.observe(dict(s, **change))
            self.assertIsNone(auto.battle)

    def test_retransmit_only_unconsumed_token_on_fresh_frame(self):
        auto, sock = AutoCombat(), Mock()
        state = dict(status="play", token="t", battle="b", peer=("127.0.0.1", 42000),
                     actions=[{"type": "end"}], round=1, hand=[{}])
        auto.arm(state)
        auto.ready_at = 0
        now = int(time.time()*1000)
        self.assertTrue(auto.step(sock, state, 0, now))
        auto.sent_stamp = now - 1500
        auto.step(sock, state, 0, now-400)
        auto.step(sock, dict(state, token=None), 0, now)
        auto.step(sock, dict(state, token="other"), 0, now)
        auto.step(sock, state, 1, now)
        self.assertEqual(sock.sendto.call_count, 1)
        self.assertIsNone(auto.step(sock, state, 0, now))
        auto.step(sock, state, 0, now)
        self.assertEqual(sock.sendto.call_count, 2)

    def test_stability_before_inference(self):
        gate = StableDecision()
        card = dict(status="play", battle="b", session="run", token="1", hand=["Strike"])
        more = dict(card, token="2", hand=["Strike", "Defend"])
        self.assertEqual(gate.update(card, 100)["status"], "busy")
        self.assertIsNone(gate.update(None, 100))
        self.assertEqual(gate.update(more, 180)["status"], "busy")
        self.assertEqual(gate.update(more, 260), more)
        self.assertEqual(gate.update(more, 900)["status"], "busy")
        self.assertEqual(gate.update({"status": "offline"}, 900)["status"], "offline")
        self.assertEqual(gate.update(more, 980)["status"], "busy")
        rewards = dict(status="run", token="3", session="run", actions=[{"type": "skip"}])
        self.assertNotIn("actions", gate.update(rewards, 1060))
        gold = dict(rewards, token="4", actions=[{"type": "reward"}])
        self.assertNotIn("actions", gate.update(gold, 1140))
        self.assertEqual(gate.update(gold, 1220), gold)

    def test_lethal_hp_cost_preserves_action_indices(self):
        state = dict(session="live", player={"hp": 2},
                     hand=[dict(kind="Hemokinesis"), dict(kind="StrikeIronclad"),
                           dict(kind="Offering", preview={"hp_loss": 6})],
                     actions=[dict(type="play", slot=i) for i in (0, 0, 1, 2)] + [dict(type="end")])
        self.assertEqual(list(live_candidates(state)), [2, 4])
        state["player"]["hp"] = 3
        self.assertEqual(list(live_candidates(state)), [0, 1, 2, 4])

    def test_full_run(self):
        s = dict(status="run", token="a", session="one", battle=None, peer=("127.0.0.1", 41000),
                 actions=[{"type": "reward"}])
        auto, sock = AutoCombat(), Mock()
        auto.arm(s, full=True)
        auto.ready_at = 0
        auto.step(sock, s, 0, int(time.time()*1000))
        sock.sendto.assert_called_once()
        gap = stale_state(s, 800)
        self.assertNotIn("token", gap)
        auto.observe(gap)
        auto.observe(dict(s, status="play", battle="new"))
        self.assertEqual(auto.session, "one")
        for change in (dict(session="two"), dict(status="manual"), dict(status="finished"),
                       stale_state(s, 12000)):
            auto.arm(s, full=True)
            auto.observe(dict(s, **change))
            self.assertIsNone(auto.session)
        auto.arm(s)
        self.assertFalse(auto.matches(s))

    def test_latest_only(self):
        now = int(time.time() * 1000)

        def frame(stamp, status, version="v0.111.1"):
            return json.dumps(dict(time=stamp, snapshot=dict(status=status), version=version)).encode(), ("127.0.0.1", 50000)

        sock = Mock()
        sock.recvfrom.side_effect = [(b"bad", None), frame(now - 1000, "play"), BlockingIOError()]
        self.assertEqual(receive(sock, 0), (None, 0))
        raw, peer = frame(now, "busy")
        sock.recvfrom.side_effect = [(gzip.compress(raw), peer), BlockingIOError()]
        self.assertEqual(receive(sock, 0), ({"status": "busy"}, now))
        sock.recvfrom.side_effect = [frame(now - 5, "play"), frame(now, "busy"),
                                 frame(now - 1, "play"), BlockingIOError()]
        self.assertEqual(receive(sock, 0), ({"status": "busy"}, now))
        sock.recvfrom.side_effect = [frame(now, "play", "unknown"), BlockingIOError()]
        self.assertEqual(receive(sock, 0)[0], {"status": "version"})

if __name__ == "__main__":
    unittest.main()
