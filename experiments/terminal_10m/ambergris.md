# F9 R800 · Ambergris use and model inputs

2026-12-22 00:17 UTC−08:00. F9 exploration (boost), R800 only, parent F8 v5 R200. Project f33682f, Spireborn 4fccb0e. Local boost.pt SHA-256 dfd0f2da1baf250758e5d211dd52fed2f7b5aedd671cb94fae6242e902a4ae3e. Follow-up to the [matched opening pilot](neow_q1.md).

## Observations

After registry preflight and v5 checkpoint validation, run guarded CPU argmax with potion swaps in [FullRunEnv](../../python/sts2_rl/terminal_10m/env.py), Ironclad A0 Overgrowth. Take the first 128 Neow's Sacrifice offers from NEOWQ1 through NEOWQ1317 inclusive, regardless of alternatives. Force only the opening. In eight batches of 16 pairs, verify identical states up to first combat use. At that decision, mask only Ambergris in the second copy through combat exit, reselecting by argmax. Both copies retain Guilty at acquisition. Stop at combat exit or earlier noncombat disposal. This measures immediate HP, excluding the future value of keeping the potion.

89 drank in combat, 21 drank outside combat (316 HP restored in total, three at full HP), 15 swapped and three traded at The Future of Potions. The two reruns agreed on all paired HP results.

| Combat uses (overlapping subsets) | Pairs | Higher / equal / lower exit HP with use | Mean difference | Median |
|---|---:|---:|---:|---:|
| All | 89 | 84 / 3 / 2 | +12.97 | +9 |
| Floor 2 | 57 | 53 / 2 / 2 | +6.68 | +7 |
| Full HP before drinking | 21 | 21 / 0 / 0 | +5.29 | +5 |

Use combat.player.hp at decision time and outer HP on exit. NEOWQ72 drank at 80/80 on turn one and exited at 80 versus 72. NEOWQ771 and NEOWQ1194 both exited at 72 versus 74 and 73 respectively.

## Input audit

The opening ancient_option encoded relic 223 with all other ID fields zero. The [offer encoder](../../python/sts2_rl/terminal_10m/inputs.py) expands event_option and swaps, leaving the ancient's potion and curse implicit. After acquisition the [belt and actions](../../python/sts2_rl/terminal_10m/observation.py) carry potion ID 50 for Ambergris, including combat and macro use. Swaps encode it in give_potion. The [combat action](../../python/sts2_rl/stage2/encoder.py) provides identity and slot without an explicit half-max heal or extra-turn preview.

On the 89 selected combat decisions, score a duplicate observation with just the Ambergris belt and action IDs replaced by padding after encoding. Mean drink probability falls from 82.33% to 0.115%, lower in all 89. This artificial input tests identity sensitivity only. It cannot establish learned knowledge of either mechanic.

## Interpretation and next checks

At full HP the immediate heal is zero. The gain is consistent with the extra turn preventing damage, including subsequent policy responses. The simulator grants half-max healing and an extra turn only in combat, with healing alone outside combat. Compare a retained potion through run end and isolate the curse separately before attributing opening avoidance to either effect. These are forced evaluations, not historical training counts or live client traces.
