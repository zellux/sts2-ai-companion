# F5 tier 433 pre-Boss identity ablation

The greedy A0 Ironclad policy played all 60 Stage 6 dev seeds in each arm, with Overgrowth fixed. All 180 episodes terminated normally. The simulator kept the real encounter. Before the first Boss combat in each act, the encoder received the real ID, unknown, or a deterministic random different ID from the same act and region. All arms received the real ID from Boss entry onward. This changes ordinary combat decisions as well as preparation choices.

| Input | Act 1 arrivals / clears | Act 2 arrivals / clears | Act 3 arrivals / clears | Wins given Act 3 arrival | Full wins |
|---|---|---|---|---|---|
| Real | 58 / 53 | 51 / 40 | 38 / 9 | 23.7% | 15.0% |
| Hidden | 59 / 54 | 50 / 40 | 37 / 11 | 29.7% | 18.3% |
| Wrong | 58 / 52 | 50 / 39 | 33 / 14 | 42.4% | 23.3% |

Relative to real IDs, hidden IDs gained five wins and lost three on matched seeds. Wrong IDs gained six and lost one (two-sided exact McNemar p = 0.125). The small discordant counts leave the effect on wins uncertain. Conditional win rates compare different sets of survivors.

## Same-state reward probes

On the real trajectories, whenever the policy chose a card, skip or card alternative, we also scored the same actions with hidden and wrong IDs. Each probe in the adjacent JSON stores the zero-based act followed by the hidden and wrong outcomes. Same and changed refer to the immediate card action index. Other means the policy switched to a different type of action, so the eventual card choice is unresolved.

| Input | Same | Changed by act (1 / 2 / 3) | Other |
|---|---|---|---|
| Hidden | 684 | 4 / 0 / 0 | 23 |
| Wrong | 682 | 3 / 1 / 0 | 25 |

Each intervention directly changed four of 711 decisions across four seeds. Neither directly changed a card action in 163 Act 3 probes. These probes measure greedy decisions and cannot detect probability shifts that preserve the top action. This checkpoint shows little direct card adaptation and no demonstrated win benefit from accurate IDs on this split.

## Reproduction

Use the checkpoint matching the SHA-256 in the JSON. The rolling training directory may rotate the original file away.

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.boss_ablation /tmp/tier-433.pt /tmp/f5-433-boss.json
```
