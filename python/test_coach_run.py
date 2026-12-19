import unittest

from coach_decision import DecisionLayer, legal_actions
from coach_f5 import LiveAdapter
from coach_run import describe_run


def screen(*items, name="NRewardsScreen", hp=70):
    return dict(status="run", session="a", screen=name, act=1, floor=1, run={}, gold=99,
                hp=hp, max_hp=80, actions=[
                    dict(type=t, kind=k, label=k, cost=0) for t, k in items])


class RunChoices(unittest.TestCase):
    def test_returned_card_reward(self):
        state = screen(("reward", "CardReward"), ("reward", "SpecialCardReward"))
        card = dict(kind="Inflame", upgraded=1)
        state["actions"][1]["features"] = {"card": card}
        obs, indices = LiveAdapter().prepare(state)
        self.assertEqual(indices, [0, 1])
        self.assertEqual(obs["actions"][1], dict(type="claim_reward", reward_kind="special_card",
                                                 card=card, gold=0))

    def test_simulator_option_tags(self):
        from coach_event_tags import event_tag
        self.assertEqual(event_tag("TABLET_OF_TRUTH.pages.INITIAL.options.DECIPHER_1"), "DECIPHER")
        self.assertEqual(event_tag("TABLET_OF_TRUTH.pages.DECIPHER_2.options.DECIPHER"), "DECIPHER")
        self.assertEqual(event_tag("THIS_OR_THAT.pages.INITIAL.options.PLAIN"), "PLAIN")
        self.assertEqual(event_tag("UNKNOWN.pages.INITIAL.options.PLAIN"), "")

    def test_v3_event_packets(self):
        from sts2_rl.terminal_10m.event_inputs import resolve
        cases = [
            ("WhisperingHollow", "WHISPERING_HOLLOW.pages.INITIAL.options.GOLD", {"Gold": 34}, "pay", 34),
            ("DollRoom", "玩偶", {"get_relic": "MrStruggles"}, "get_relic", "MrStruggles"),
            ("FakeMerchant", "FAKE_MERCHANT.pages.INITIAL.options.FAKE_MANGO",
             {"get_relic": "FakeMango", "Price": 51}, "pay", 51),
            ("RelicTrader", "RELIC_TRADER.pages.INITIAL.options.TOP",
             {"give_relic": "Anchor", "get_relic": "Vajra"}, "give_relic", "Anchor"),
            ("TheFutureOfPotions", "THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION",
             {"give_potion": "FoulPotion", "card_type": "Skill"}, "skill", 1),
        ]
        for event, key, offer, field, expected in cases:
            state = screen(("event", key), ("event", key), name="NEventRoom")
            for a in state["actions"]:
                a["features"] = dict(ancient=False, event_id=event, offer=offer)
            obs, _ = LiveAdapter(event_offers=True).prepare(state)
            self.assertEqual(resolve(obs["actions"][0], obs)[field], expected)
            old, _ = LiveAdapter().prepare(state)
            self.assertNotIn("offer", old["actions"][0])

    def test_event_relic_does_not_imply_ancient(self):
        for key, flag, phase, tag in [
            ("HUNGRY_FOR_MUSHROOMS.pages.INITIAL.options.BIG_MUSHROOM", {}, "event", "BIG_MUSHROOM"),
            ("RELIC_TRADER.pages.INITIAL.options.TOP", {"ancient": False}, "event", "TRADE"),
            ("VAKUU.pages.INITIAL.options.WHISPERING_EARRING", {"ancient": True}, "ancient", None),
        ]:
            state = screen(("event", key), ("event", key), name="NEventRoom")
            for a in state["actions"]:
                a["features"] = dict(relic_kind="BigMushroom", **flag)
            obs, _ = LiveAdapter().prepare(state)
            self.assertEqual(obs["phase"], phase)
            self.assertEqual(obs["actions"][0].get("tag"), tag)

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

    def test_shop_inventory_positions_are_separate_from_buttons(self):
        state = screen(("buy", "NMerchantCard"), ("buy", "NMerchantPotion"),
                       ("buy", "NMerchantCardRemoval"), ("leave_shop", "leave"),
                       name="NMerchantInventory")
        state["actions"][0]["features"] = {"index": 3}
        state["actions"][1]["features"] = {"index": 0, "kind": "SkillPotion"}
        model, buttons = LiveAdapter().prepare(state)
        self.assertEqual(buttons, [0, 1, 2, 3])
        self.assertEqual([a.get("index") for a in model["actions"]], [3, 0, None, None])
        self.assertTrue(all("slot" not in a for a in model["actions"]))

    def test_rest_heal_from_game(self):
        from coach_decision import run_child
        state = screen(("camp", "HEAL"), ("camp", "SMITH"), name="NRestSiteRoom")
        state["run"] = dict(hp=10, max_hp=80, gold=20)
        state["actions"][0]["features"] = {"heal_amount": 31}
        model, _ = LiveAdapter().prepare(state)
        heal = model["actions"][0]
        self.assertEqual(heal["heal_amount"], 31)
        self.assertEqual(run_child(model, heal)["hp"], 41)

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
