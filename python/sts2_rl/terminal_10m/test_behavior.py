import unittest
from .behavior_stats import reduce_game, summarize
from .behavior_branch import menu


def step(p, options, i):
    return [p, 0, 3, 25, 50, 0, options, i]


class BehaviorTests(unittest.TestCase):
    def test_resolved_drafts(self):
        a = [
            dict(type="pick_card", card=dict(id=k), reward_index=i)
            for k, i in [("X", 0), ("X", 0), ("Y", 0), ("Y", 1)]
        ]
        a.extend(
            [
                dict(type="proceed"),
                dict(type="use_potion"),
                dict(type="skip_reward", reward_kind="card", reward_index=0),
            ]
        )
        self.assertEqual(menu(dict(phase="rewards", actions=a), "X"), (0, [2, 6]))
        h, d = reduce_game("game_over", 0, [step("rewards", a, j) for j in [5, 0, 4]])
        self.assertEqual(
            (h["draft:X"], d["draft:X"], d["draft:Y"], h["skip"], d["skip"]),
            (1, 2, 3, 2, 3),
        )

    def test_choices(self):
        nodes = [
            dict(type="choose_node", point_type=x) for x in ["Elite", "Elite", "Rest"]
        ]
        rest = [dict(type="rest_option", kind=x) for x in ["HEAL", "SMITH"]]
        cards = [
            dict(type="select_card", card=dict(id=x), purpose="upgrade")
            for x in ["X", "X", "Y"]
        ]
        log = [
            step("map", nodes[:2], 0),
            step("map", nodes, 2),
            step("rest_site", rest, 0),
            step("card_select", cards, 1),
            ["deck", [(x, "Attack", 0) for x in ["X", "Y", "Y", "BASH"]]],
        ]
        h, d = reduce_game("game_over", 0, log)
        self.assertEqual(
            (
                h["elite1"],
                d["elite1"],
                h["healLow"],
                h["pair:X+Y"],
                h["upgrade:X"],
                d["upgrade:X"],
            ),
            (0, 1, 1, 1, 1, 1),
        )
        self.assertNotIn("pair:BASH+X", h)

    def test_potions(self):
        log = [
            ["combat", 0, 1, "Monster", 1, "play", True],
            ["combat", 0, 1, "Monster", 1, "potion", True],
            ["combat", 0, 2, "Monster", 0, "play", False],
            ["combat", 0, 3, "Monster", 1, "play", True],
        ]
        h, d = reduce_game("game_over", 1, log)
        self.assertEqual(
            (h["useMonster"], d["useMonster"], h["hold"], h["deathStock"]), (1, 2, 1, 1)
        )

    def test_paired_changes(self):
        a = [reduce_game("game_over", int(i < 10), []) for i in range(100)]
        b = [reduce_game("game_over", int(i < 60), []) for i in range(100)]
        res = summarize([a, a, b], ["x", "y", "z"])["results"]
        self.assertEqual(set(res["deathStock"]["sig"]), {"1"})
        self.assertEqual(res["deathStock"]["sig"]["1"][0], 0.5)
