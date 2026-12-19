import unittest

from coach_decision import DecisionLayer, legal_actions
from coach_f5 import LiveAdapter
from coach_run import describe_run


def screen(*items, name="NRewardsScreen", hp=70):
    return dict(status="run", session="a", screen=name, act=1, floor=1, run={}, gold=99,
                hp=hp, max_hp=80, actions=[
                    dict(type=t, kind=k, label=k, cost=0) for t, k in items])


class RunChoices(unittest.TestCase):
    def test_shop_card_identity(self):
        from sts2_rl.terminal_10m.observation import RunEncoder
        from sts2_rl.terminal_10m.test_env import run_state

        state = screen(("buy", "NMerchantCard"), ("leave_shop", "exit"), name="NMerchantInventory")
        state["run"] = run_state("shop")
        state["actions"][0]["features"] = dict(card=dict(kind="TheBomb", card_type="Skill"))
        adapted, _ = LiveAdapter().prepare(state)
        for f6 in (False, True):
            obs = RunEncoder(f6=f6, inputs_v2=True).encode(adapted)
            self.assertEqual(obs["action"].ids[0][0], 544)

    def test_collect_gold_then_cards_then_continue(self):
        policy = LiveAdapter()
        state = screen(("skip", "skip"), ("reward", "CardReward"), ("reward", "GoldReward"))
        state["actions"][2]["label"] = "15"
        self.assertEqual(policy.prepare(state)[1], [1, 2])
        self.assertIn("15 金币", describe_run(state, 2, True)[1])
        state["actions"].pop()
        self.assertEqual(policy.prepare(state)[1], [1])
        state["actions"].pop()
        self.assertEqual(policy.prepare(state)[1], [0])

    def test_skipped_card_reward_is_not_reopened(self):
        adapter = LiveAdapter()
        rewards = screen(("skip", "exit"), ("reward", "CardReward"), ("reward", "CardReward"))
        rewards["actions"][1]["id"] = "a"
        rewards["actions"][2]["id"] = "b"
        cards = screen(("skip", "skip"), name="NCardRewardSelectionScreen")
        adapter.on_sent(rewards, 1)
        self.assertEqual(adapter.prepare(rewards)[1], [1, 2])
        adapter.on_sent(cards, 0)
        self.assertEqual(adapter.prepare(rewards)[1], [2])
        rewards["actions"].pop()
        self.assertEqual(adapter.prepare(rewards)[1], [0])
        rewards["floor"] += 1
        self.assertEqual(adapter.prepare(rewards)[1], [1])

    def test_launch_is_restricted_to_singleplayer(self):
        for step in ("solo", "standard", "ironclad", "a0", "embark", "resume"):
            state = screen((step, step), name="StartRun")
            self.assertEqual(LiveAdapter().prepare(state)[1], [0])
            self.assertTrue(describe_run(state, 0, True)[1])
        with self.assertRaises(ValueError):
            LiveAdapter().prepare(screen(("abandon", "abandon"), name="StartRun"))

    def test_ancient_narration_is_not_a_choice(self):
        adapter = LiveAdapter()
        s = screen(("dialogue", "first"), ("dialogue", "next"), name="NEventRoom")
        self.assertEqual(adapter.prepare(s), (None, [0]))
        s = screen(("dialogue", "next"), ("event", "a"), ("event", "b"), name="NEventRoom")
        self.assertEqual(adapter.prepare(s)[1], [1, 2])

    def test_room_choices(self):
        policy = LiveAdapter()
        state = screen(("travel", "Elite"), ("travel", "RestSite"), hp=10)
        self.assertEqual(policy.prepare(state)[0]["phase"], "map")
        state = screen(("camp", "REST"), ("camp", "SMITH"), hp=10)
        self.assertEqual(policy.prepare(state)[0]["actions"][0]["kind"], "HEAL")

    def test_optional_picks_follow_model_and_preserve_button_indices(self):
        class Prefer:
            def __init__(self, kind):
                self.kind = kind

            def evaluate(self, states):
                return [([float(a["type"] == self.kind) for a in legal_actions(s)], .1)
                        for s in states]

        for name, pick, done in (("NRewardsScreen", "select_card", "confirm_select"),
                                 ("NPlayerHand", "choose_pick", "choose_done")):
            with self.subTest(screen=name):
                state = screen(("confirm", "ok"), ("choose", "Bash"), name=name)
                state["combat_view"] = {"hand": []}
                state["actions"][1]["features"] = {"card": {"kind": "Bash"}}
                adapted, indices = LiveAdapter().prepare(state)
                self.assertEqual(indices, [1, 0])
                self.assertEqual([a["type"] for a in legal_actions(adapted)], [pick, done])
                self.assertEqual(DecisionLayer(Prefer(pick)).decide(state).ranking[0][0], 1)
                self.assertEqual(DecisionLayer(Prefer(done)).decide(state).ranking[0][0], 0)
                state["actions"].pop()
                self.assertEqual(LiveAdapter().prepare(state), (None, [0]))

    def test_upgrade_preview_never_offers_the_grid_to_f5(self):
        for position in (0, 6, 12):
            choices = [("choose", "StrikeIronclad")] * 12
            choices.insert(position, ("confirm", "ok"))
            state = screen(*choices, name="NDeckUpgradeSelectScreen")
            self.assertEqual(DecisionLayer(object()).decide(state).ranking, [(position, 1.)])
        with self.assertRaises(ValueError):
            LiveAdapter().prepare(screen(("confirm", "a"), ("confirm", "b"),
                                         name="NDeckUpgradeSelectScreen"))

    def test_required_picks_do_not_offer_confirmation(self):
        state = screen(("choose", "Bash"), ("choose", "StrikeIronclad"), name="NDeckUpgradeSelectScreen")
        adapted, indices = LiveAdapter().prepare(state)
        self.assertEqual(indices, [0, 1])
        self.assertEqual([a["type"] for a in adapted["actions"]], ["select_card"] * 2)

    def test_shop_does_not_reopen(self):
        policy = LiveAdapter()
        room = screen(("shop", "open"), ("proceed", "next"), name="NMerchantRoom")
        self.assertEqual(policy.prepare(room)[1][0], 0)
        inventory = screen(("leave_shop", "leave"), ("buy", "NMerchantRelic"), name="NMerchantInventory")
        self.assertEqual(policy.prepare(inventory)[0]["phase"], "shop")
        self.assertEqual(policy.prepare(room)[1][0], 1)
        room["floor"] = 15
        self.assertEqual(policy.prepare(room)[1][0], 0)


if __name__ == "__main__":
    unittest.main()
