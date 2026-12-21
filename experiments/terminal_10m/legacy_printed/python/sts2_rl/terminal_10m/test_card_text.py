"""Distinguish costs, effect counts and conditional totals."""
import unittest

from .card_text import FIELDS, compile_row


def row(kind, text, attack=True, x=False, upgraded=True):
    meta = dict(kind=kind, card_type="Attack" if attack else "Skill", is_x_cost=x)
    return dict(zip(FIELDS, compile_row(meta, text, upgraded), strict=True))


class CardTextTests(unittest.TestCase):
    def test_x_is_scoped(self):
        hit = row("Whirlwind", "Deal damage to ALL enemies X times.", x=True)
        play = row("Cascade", "Play the top X{IfUpgraded:show:+1} cards.", False, True)
        self.assertEqual([hit[k] for k in ("damage", "hits", "energy_x", "play_count_x")], [8, 0, 1, 0])
        self.assertEqual([play[k] for k in ("attack", "energy_x", "play_count_x", "play_count_base")],
                         [0, 0, 1, 1])
        self.assertEqual(hit["cost_x"], play["cost_x"])

    def test_counts(self):
        self.assertEqual(row("TwinStrike", "Deal damage twice.")["hits"], 2)
        with self.assertRaises(ValueError):
            row("TwinStrike", "Deal damage.")
        spite = row("Spite", "Deal damage. If you lost HP this turn, hits {Repeat:diff()} times.")
        self.assertEqual((spite["hits"], spite["hits_if_true"]), (1, 3))
        eye = row("EvilEye", "Gain another {Block:diff()} Block", False)
        self.assertEqual((eye["block"], eye["block_times_if_true"]), (11, 2))
        wave = row("IronWave", "Gain {Block:diff()} Block. Deal damage.")
        self.assertEqual((wave["block"], wave["damage"]), (7, 7))
