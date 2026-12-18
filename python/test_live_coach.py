"""Run with .venv/bin/python python/test_live_coach.py."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock

from live_coach import (
    EN, ZH, ROOT, AutoCombat, Policy, StableDecision, describe, live_candidates, load_ui, receive, save_ui, stale_state,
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
        policy = Policy.__new__(Policy)
        policy.encoder = Mock()
        policy.keys = []
        policy.model = Mock()
        policy.model.run.return_value = (None, [[.7, .3, 0, 0, 0]])
        self.assertEqual(policy.rank(state), [(2, .7), (4, .3)])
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

    def test_rank_and_display(self):
        fixture = ROOT / "contracts/stage2_parity_120.json"
        if not fixture.exists():
            self.skipTest("Generate the local Stage 2 parity set first")
        policy = Policy()
        for case in json.loads(fixture.read_text())["cases"]:
            state = case["raw_state"]
            ranked = policy.rank(state)
            self.assertEqual([i for i, _ in ranked],
                             [a["action_index"] for a in case["expected"]["top3"]])
            if state["status"] != "play":
                continue
            # The live exporter offers only play/end and stores previews on hand cards.
            state["actions"] = [a for a in state["actions"] if a["type"] in ("play", "end")]
            for a in state["actions"]:
                a.pop("preview", None)
            self.assertTrue(describe(state, policy.rank(state))[1])


if __name__ == "__main__":
    unittest.main()
