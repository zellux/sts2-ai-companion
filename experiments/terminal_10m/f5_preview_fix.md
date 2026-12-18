# R1757 with corrected bridge previews

The [controlled audit](f5_attack_previews.md) went from 100 discrepancies in 518 cases to zero after bridge commit db6c434. Both lethal probes matched resolution. The adapter reads Spireborn's display variables, history and current hand, and uses multi-creature targeting mode for plays. Mixed enemy modifiers can still yield a generic multi-target preview. Single-enemy tests do not guarantee exact results for every relic, effect or target combination.

The frozen checkpoint won 48 of 128 greedy A0 runs (37.5%) versus 42 (32.8%) in the [original panel](f5_r1757_ascension.json). Nine seeds changed from loss to victory and three from victory to loss. The exact two-sided paired binomial test on the 12 discordant seeds gives p = 0.146. These exploratory results reuse the earlier seeds, including the 32 from the preliminary experiment. They do not establish a win-rate improvement.

Both arms use engineered damage features. This comparison cannot determine whether training a new policy with card identity, upgrade level and public state alone would work better. A fair comparison would train both policies with the same budget and expose turn and combat HP-loss history in both arms.

[Audit and paired results](f5_preview_fix.json) include artifact hashes. To reproduce the new arm with the local R1757 checkpoint and rebuilt bridge, run

```sh
.venv/bin/python python/test_attack_previews.py
SPIRE_COACH_F5="$PWD/terminal-data/tier-1757.pt" .venv/bin/python python/check_f5_ascension.py --workers 8 --seeds 128 --max-ascension 0
```
