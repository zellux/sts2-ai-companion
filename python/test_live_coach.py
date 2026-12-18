"""Run with .venv/bin/python python/test_live_coach.py."""
import json
import time
import unittest
from unittest.mock import Mock

from live_coach import ROOT, Policy, describe, receive


class LiveCoachTest(unittest.TestCase):
    def test_latest_only(self):
        now = int(time.time() * 1000)

        def frame(stamp, status, version="v0.111.1"):
            return json.dumps(dict(time=stamp, snapshot=dict(status=status), version=version)).encode()

        sock = Mock()
        sock.recv.side_effect = [b"bad", frame(now - 1000, "play"), BlockingIOError()]
        self.assertEqual(receive(sock, 0), (None, 0))
        sock.recv.side_effect = [frame(now - 5, "play"), frame(now, "busy"),
                                 frame(now - 1, "play"), BlockingIOError()]
        self.assertEqual(receive(sock, 0), ({"status": "busy"}, now))
        sock.recv.side_effect = [frame(now, "play", "unknown"), BlockingIOError()]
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
