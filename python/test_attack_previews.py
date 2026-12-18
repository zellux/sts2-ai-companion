"""Regression checks against the release bridge and the F5 combat encoder."""
import unittest

from check_attack_previews import CONTEXTS, lethal_probe, probe
from combat import Combat
from sts2_rl.terminal_10m.observation import RunEncoder


class AttackPreviews(unittest.TestCase):
    def test_damage_trace_is_opt_in_and_local_to_one_action(self):
        with Combat() as env:
            options = dict(deck=["TwinStrike", "StrikeIronclad"], no_relic=True)
            state = env.reset(123, "CEREMONIAL_BEAST_BOSS", trace_damage=True, **options)
            for card, hits in (("TwinStrike", 2), ("StrikeIronclad", 1)):
                index = next(i for i, a in enumerate(state["actions"])
                             if a["type"] == "play" and state["hand"][a["slot"]]["kind"] == card)
                before = state["enemies"][0]
                state = env.step(index)
                events = state["damage_events"]
                self.assertEqual(len(events), hits)
                self.assertTrue(all(e["receiver"] == before["id"] for e in events))
                self.assertEqual(sum(e["hp_lost"] for e in events), before["hp"] - state["enemies"][0]["hp"])
            env.reset(123, "CEREMONIAL_BEAST_BOSS", **options)
            self.assertNotIn("damage_events", env.step(0))

    def test_single_enemy_damage(self):
        encoder = RunEncoder().combat
        with Combat() as env:
            for card in env.list_catalog()["ironclad_cards"]:
                if card["card_type"] != "Attack":
                    continue
                for name in (card["kind"], card["kind"] + "+"):
                    for context in CONTEXTS:
                        with self.subTest(card=name, context=context):
                            result = probe(env, encoder, name, context)
                            self.assertEqual(result["predicted"], result["actual"])

    def test_lethal_both_directions(self):
        encoder = RunEncoder().combat
        with Combat() as env:
            for card, setup, expected in (
                ("TwinStrike+", ["TwinStrike+"] * 2, True),
                ("Spite+", ["StrikeIronclad+"] * 3, False),
            ):
                result = lethal_probe(env, encoder, card, setup)
                self.assertEqual(result["lethal"], expected)
                self.assertEqual(result["won"], expected)

    def test_empty_fiend_fire(self):
        with Combat() as env:
            state = env.reset(1, "SHRINKER_BEETLE_WEAK", deck=["FiendFire"], no_relic=True)
            play = next(a for a in state["actions"] if a["type"] == "play")
            self.assertEqual(play["preview"]["damage"], 0)

    def test_target_specific_hits(self):
        with Combat() as env:
            state = env.reset(1, "SLIMES_WEAK", deck=["Dismantle"], no_relic=True,
                              potions=["VulnerablePotion"])
            state = env.step(next(i for i, a in enumerate(state["actions"])
                                  if a["type"] == "potion" and a["target"] == 1))
            hits = {a["target"]: a["preview"]["repeat"] for a in state["actions"]
                    if a["type"] == "play"}
            self.assertEqual(hits, {1: 2, 2: 1, 3: 1})


if __name__ == "__main__":
    unittest.main()
