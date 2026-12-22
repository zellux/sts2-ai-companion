# F9 R800 · Neow's Sacrifice on matched openings

2026-12-21 23:51 UTC−08:00. F9 exploration (boost), R100 through R800 every 100 rounds, parent F8 v5 R200. Original live seed and weights unknown. Project 00af00e, Spireborn 4fccb0e. Local inputs were `target/eval36_r*/boost.pt`, with v5 registry preflight and guarded encoding. R800 source digest 7e761e3cdbd07f66a775fe12d0940c55b8dc0a2af6dde2de6cf38d18127221d5.

## Observations

Using [FullRunEnv](../../python/sts2_rl/terminal_10m/env.py) with potion swaps, Ironclad A0 Overgrowth, filter NEOWQ0 through NEOWQ4999 to the 507 offers containing NeowsSacrifice. Score the same states at every milestone on CPU. The last column uses NEOWQ2229 with the first two choices reordered to match the panel, computing softmax in float64 from policy logits. Probabilities below are fractions.

| Round | Sacrifice top / 507 | Mean probability | With Small Capsule and Fishing Rod |
|---|---:|---:|---:|
| 100 | 9 | .01984 | 2.34e-14 |
| 200 | 16 | .02893 | 2.76e-19 |
| 300 | 7 | .01683 | 8.60e-24 |
| 400 | 0 | .00000571 | 7.99e-29 |
| 500 | 0 | .0000301 | 2.20e-33 |
| 600 | 0 | .000310 | 1.38e-37 |
| 700 | 0 | .000494 | 4.03e-42 |
| 800 | 0 | .0000229 | 2.36e-47 |

R800 relative logits for SmallCapsule, FishingRod and NeowsSacrifice were 0, −107.251 and −107.362. Both trailing probabilities underflow in float32. Even R100 rounds to 0.0% in the [panel](../../python/coach_panel.py). All six permutations gave Sacrifice between 2.36e-47 and 2.37e-47 at R800. Rebuilding actions via [macro_action](../../python/coach_f5.py) with those three relic kinds and indices 0–2 changed logits by less than 0.00002 at every milestone. This tests the action conversion with supplied IDs, leaving live extraction and the original client state unverified.

## Forced openings

Take the first 16 matching triples in ascending NEOWQ order regardless of position. Reset for each choice, force by relic kind, then take R800 argmax at each decision. All 64 runs terminated normally. Each result string follows the seed suffixes in order, with W for victory and L for defeat.

1149, 2229, 5712, 6331, 7369, 9005, 10313, 14753, 15798, 17257, 20964, 21636, 23123, 23932, 25345, 25385

| Choice | Act 1 clears | Wins | Results |
|---|---:|---:|---|
| SmallCapsule | 16/16 | 13/16 | WWWLWWLLWWWWWWWW |
| FishingRod | 16/16 | 12/16 | WWLLWWWLWLWWWWWW |
| NeowsSacrifice | 16/16 | 8/16 | LLLWWLWLLLWWWLWW |
| NeowsSacrifice (delayed) | 16/16 | 8/16 | LLLLWLLLWLWWWWWW |

Sacrifice always adds Guilty and grants Ambergris here. Ambergris heals half max HP and grants an extra turn in combat. Eight runs used it on floor 2. In 14 combat uses, pre-use combat HP ranged from 59 to 80 of 80, with 103 missing HP in total across those uses. Only two were at full health. Read combat.player.hp for this check because outer HP can reflect fight entry. One other run drank it in an event at 74/80 and one swapped it in a shop.

The delayed arm suppressed direct use and swaps until combat HP reached half maximum or lower, then forced use when legal. Fifteen drank it in combat and one traded it in an event. Two losses became wins and two wins became losses. A preliminary variant gating on outer HP also won 8/16.

## Interpretation and next checks

The exact menu was already extreme at R100. The broader loss of first-place picks between R300 and R400 is separate. Early use leaves much of the healing unused, though the extra turn can still prevent damage. Delaying alone did not increase wins in this pilot. The sample cannot establish a human ranking or identify the training cause. Expand the paired sample and measure curse removal, avoided damage and training exposure before changing the policy.
