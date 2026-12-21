"""Fixed engine IDs. Append new kinds without reordering checkpoint indices."""
import numpy as np
import torch
from torch import nn

MONSTERS = """
AEONGLASS ASSASSIN_RUBY_RAIDER AXE_RUBY_RAIDER AXEBOT BATTLE_FRIEND_V1 BATTLE_FRIEND_V2
BATTLE_FRIEND_V3 BOWLBUG_EGG BOWLBUG_NECTAR BOWLBUG_ROCK BOWLBUG_SILK BRUTE_RUBY_RAIDER
BYGONE_EFFIGY BYRDONIS BYRDPIP CALCIFIED_CULTIST CEREMONIAL_BEAST CHOMPER CORPSE_SLUG
CROSSBOW_RUBY_RAIDER CRUSHER CUBEX_CONSTRUCT DAMP_CULTIST DECIMILLIPEDE_SEGMENT_BACK
DECIMILLIPEDE_SEGMENT_FRONT DECIMILLIPEDE_SEGMENT_MIDDLE DEVOTED_SCULPTOR ENTOMANCER EXOSKELETON
EYE_WITH_TEETH FABRICATOR FAKE_MERCHANT_MONSTER FAT_GREMLIN FLAIL_KNIGHT FLYCONID FOGMOG
FOSSIL_STALKER FROG_KNIGHT FUZZY_WURM_CRAWLER GAS_BOMB GLOBE_HEAD GREMLIN_MERC GUARDBOT HAUNTED_SHIP
HUNTER_KILLER INFESTED_PRISM INKLET KIN_FOLLOWER KIN_PRIEST KNOWLEDGE_DEMON LAGAVULIN_MATRIARCH
LEAF_SLIME_M LEAF_SLIME_S LIVING_FOG LIVING_SHIELD LOUSE_PROGENITOR MAGI_KNIGHT MAWLER MECHA_KNIGHT
MYSTERIOUS_KNIGHT MYTE NIBBIT NOISEBOT OSTY OVICOPTER OWL_MAGISTRATE PAELS_LEGION PARAFRIGHT
PHANTASMAL_GARDENER PHROG_PARASITE PUNCH_CONSTRUCT QUEEN ROCKET SCROLL_OF_BITING SEAPUNK SEWER_CLAM
SHRINKER_BEETLE SKULKING_COLONY SLIMED_BERSERKER SLITHERING_STRANGLER SLUDGE_SPINNER
SLUMBERING_BEETLE SNAPPING_JAXFRUIT SNEAKY_GREMLIN SOUL_FYSH SOUL_NEXUS SPECTRAL_KNIGHT SPINY_TOAD
STABBOT TERROR_EEL TEST_SUBJECT THE_FORGOTTEN THE_INSATIABLE THE_LOST THE_OBSCURA THIEVING_HOPPER
TOADPOLE TORCH_HEAD_AMALGAM TOUGH_EGG TRACKER_RUBY_RAIDER TUNNELER TURRET_OPERATOR TWIG_SLIME_M
TWIG_SLIME_S TWO_TAILED_RAT VANTOM VINE_SHAMBLER WATERFALL_GIANT WRIGGLER ZAPBOT
""".split()
MONSTER_INDEX = {name: i for i, name in enumerate(MONSTERS, 1)}
STRIKES = """
AdaptiveStrike AshenStrike BlightStrike FocusedStrike LeadingStrike MeteorStrike MinionStrike
MomentumStrike PerfectedStrike PommelStrike SculptingStrike SeekerStrike SetupStrike ShiningStrike
SolarStrike StrikeDefect StrikeIronclad StrikeNecrobinder StrikeRegent StrikeSilent TwinStrike
UltimateStrike
""".split()


def visible_ids(state, *, public_only=False):
    combat = state["combat"]
    mapping = state.get("_card_instances", {}).copy()

    def identify(raw):
        return 0 if raw is None else mapping.setdefault(raw, len(mapping) + 1)

    hand = [identify(card.get("id")) for card in combat["hand"]]
    actions = np.zeros(len(combat["actions"]), np.int64)
    for i, action in enumerate(combat["actions"]):
        if action["type"] == "play":
            actions[i] = hand[action["slot"]]
        elif action["type"] == "choose_pick":
            # Newly seen pile candidates must not inherit engine traversal order.
            raw = action.get("card_id", action["card"].get("id"))
            actions[i] = mapping.get(raw, 0) if public_only else identify(raw)
    return mapping, np.asarray(hand, np.int64), actions


class InstanceProjection(nn.Module):
    """One shared code per visible instance. Zero is padding or no card."""
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, 32))
        self.register_buffer("bits", 1 << torch.arange(32), persistent=False)

    def forward(self, ids):
        # Odd multiplication permutes 32-bit labels without collisions or a learned
        # ordering. The shared projection starts at zero for checkpoint parity.
        mixed = ids.unsqueeze(-1) * 2654435761
        code = (mixed.bitwise_and(self.bits) != 0).float()
        return nn.functional.linear(code, self.weight)
