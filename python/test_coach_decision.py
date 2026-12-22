from copy import deepcopy
import unittest

from coach_decision import DecisionLayer, extend_line, candidates, legal_actions, run_child
from coach_f5 import F5, checkpoint


class EndFirst:
    def evaluate(self, states):
        return [([float(a["type"] == "end") for a in legal_actions(s)], .1) for s in states]


def position():
    card = dict(kind="StrikeIronclad", cost=1, card_type="Attack", preview=dict(damage=6))
    return dict(status="play", run={"hp": 5}, player=dict(hp=5, powers=[], block=0),
                enemies=[dict(id=1, hp=12, block=0, powers=[], intents=[])],
                hand=[card, card], energy=2, discard_pile=[], discard_count=0,
                actions=[dict(type="play", slot=i, target=1) for i in range(2)] + [dict(type="end")])


class SearchTest(unittest.TestCase):
    def test_two_hit_kill_overrides_end_without_mutation(self):
        live = position()
        before = deepcopy(live)
        d = DecisionLayer(EndFirst()).decide(live)
        self.assertEqual(d.prior, 2)
        self.assertEqual(d.depth, 2)
        self.assertGreaterEqual(d.branches, 2)
        self.assertIn(d.ranking[0][0], (0, 1))
        self.assertEqual(live, before)
        self.assertTrue(d.clears_board)
        self.assertEqual(sorted(d.line), [(0, 1), (1, 1)])

    def test_line_tracks_original_slots_after_removals(self):
        line = ((2, 1), (0, None))
        self.assertEqual(extend_line(line, dict(type="play", slot=1, target=3))[-1], (3, 3))

    def test_already_empty_targets_do_not_grant_a_kill_bonus(self):
        live = position()
        live["enemies"] = []
        live["hand"] = [dict(kind="DefendIronclad", card_type="Skill", cost=1, preview=dict(block=5))]
        live["actions"] = [dict(type="play", slot=0, target=None), dict(type="end")]
        d = DecisionLayer(EndFirst()).decide(live)
        self.assertEqual(d.ranking[0][0], 1)

    def test_no_fake_energy_or_reused_card(self):
        live = position()
        live["energy"] = 1
        d = DecisionLayer(EndFirst()).decide(live)
        self.assertEqual(d.depth, 1)
        self.assertEqual(d.ranking[0][0], 2)

    def test_original_indices(self):
        live = position()
        live["session"] = "one"
        live["hand"][0] = dict(kind="Offering", preview=dict(hp_loss=6))
        live["enemies"][0]["hp"] = 6
        d = DecisionLayer(EndFirst()).decide(live)
        self.assertEqual(d.ranking[0][0], 1)
        self.assertEqual(d.prior, 2)

    def test_duplicates_leave_room_for_another_target(self):
        live = position()
        live["actions"].insert(2, dict(type="play", slot=0, target=2))
        root = dict(phase="combat", combat=live)
        self.assertEqual(candidates(root, [.6, .25, .1, .05], 2), [0, 2])

    def test_deck_change_is_isolated(self):
        card = dict(kind="Bash", upgraded=0, upgradable=True)
        root = dict(deck=[card], gold=10)
        action = dict(type="select_card", card=card)
        upgraded = run_child(root, dict(action, purpose="upgrade"))
        self.assertEqual(upgraded["deck"][0]["upgraded"], 1)
        self.assertEqual(run_child(root, dict(action, purpose="remove"))["deck"], [])
        self.assertEqual(root["deck"][0]["upgraded"], 0)

    def test_f5_live_encoding(self):
        try:
            checkpoint()
        except FileNotFoundError:
            self.skipTest("Local F5 weights required")
        from combat import Combat
        layer = DecisionLayer(F5())
        with Combat() as env:
            state = env.run_reset("F5COACH1")
            for phase in ("ancient", "map", "combat"):
                self.assertEqual(state["phase"], phase)
                options = legal_actions(state)
                context = {k: v for k, v in state.items() if k not in ("actions", "combat", "phase")}
                if phase == "combat":
                    live = dict(state["combat"], run=context, status="play", session="s")
                else:
                    actions = [dict(type="event" if phase == "ancient" else "travel",
                                    kind=a.get("point_type", "NEOW"), features={
                                        k: v for k, v in a.items() if k not in ("type", "index")})
                               for a in options]
                    live = dict(run=context, status="run", screen=phase, act=1, floor=1,
                                actions=actions, session="s")
                adapted, indices = layer.adapter.prepare(live)
                self.assertEqual(indices, list(range(len(options))))
                self.assertEqual(layer.model.evaluate([state]), layer.model.evaluate([adapted]))
                result = layer.decide(live)
                self.assertGreater(result.branches, 0)
                if phase != "combat":
                    state = env.run_step(0)
