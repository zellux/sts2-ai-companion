import unittest

from coach_run import RunPolicy, describe_run


def screen(*items, name="NRewardsScreen", hp=70):
    return dict(status="run", session="a", screen=name, act=1, floor=1, deck=[], gold=99,
                hp=hp, max_hp=80, actions=[
                    dict(type=t, kind=k, label=k, cost=0) for t, k in items])


class RunChoices(unittest.TestCase):
    def test_collect_gold_then_cards_then_continue(self):
        policy = RunPolicy()
        state = screen(("skip", "skip"), ("reward", "CardReward"), ("reward", "GoldReward"))
        state["actions"][2]["label"] = "15"
        self.assertEqual(policy.choose(state), 2)
        self.assertIn("15 金币", describe_run(state, 2, True)[1])
        state["actions"].pop()
        self.assertEqual(policy.choose(state), 1)
        state["actions"].pop()
        self.assertEqual(policy.choose(state), 0)

    def test_launch_is_restricted_to_singleplayer(self):
        for step in ("solo", "standard", "ironclad", "a0", "embark", "resume"):
            state = screen((step, step), name="StartRun")
            self.assertEqual(RunPolicy().choose(state), 0)
            self.assertTrue(describe_run(state, 0, True)[1])
        with self.assertRaises(ValueError):
            RunPolicy().choose(screen(("abandon", "abandon"), name="StartRun"))

    def test_room_choices(self):
        policy = RunPolicy()
        state = screen(("travel", "Elite"), ("travel", "RestSite"), hp=10)
        self.assertEqual(policy.choose(state), 1)
        state = screen(("camp", "REST"), ("camp", "SMITH"), hp=10)
        self.assertEqual(policy.choose(state), 0)
        state["hp"] = 80
        self.assertEqual(policy.choose(state), 1)
        state = screen(("choose", "StrikeIronclad"), ("confirm", "ok"))
        self.assertEqual(policy.choose(state), 1)

    def test_shop_does_not_reopen(self):
        policy = RunPolicy()
        room = screen(("shop", "open"), ("proceed", "next"), name="NMerchantRoom")
        self.assertEqual(policy.choose(room), 0)
        inventory = screen(("leave_shop", "leave"), ("buy", "NMerchantRelic"), name="NMerchantInventory")
        self.assertEqual(policy.choose(inventory), 1)
        self.assertEqual(policy.choose(room), 1)
        room["floor"] = 15
        self.assertEqual(policy.choose(room), 0)


if __name__ == "__main__":
    unittest.main()
