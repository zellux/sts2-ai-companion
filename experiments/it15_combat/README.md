# It-15 · Combat search and potion use

## Design

Freeze the It-12 round-one macro package with swaps, It-09 combat, and the existing Monster potion mask. Use S12DEV0 through S12DEV599 in order. This is a paired development screen with no training or new exports. The earlier It-08 screen used different HP penalties for the two search arms. Here both use the same 0.35 coefficient, top three candidates, six determinized worlds, 18 rollout steps, 0.90 confidence gate and no wall-clock cutoff. Only the eligible rooms change. The search evaluates combat survival and HP, with the combat critic at the horizon. It has no explicit value for a potion kept for a later fight.

Run the following commands from the repository root.

```sh
export PYTHONPATH=python PYTHONHASHSEED=0
.venv/bin/python -m sts2_rl.optim.it15_combat
.venv/bin/python -m sts2_rl.optim.it15_report
.venv/bin/python -m sts2_rl.optim.it15_reserve
```

## Interpretation

In [the main report](report.json), clears are cumulative counts after each act. The final entry is the victory count. Rooms report actual encounters, victories, positive net HP loss on wins, potion count at entry and total manual uses. Whole-run contrasts use paired bootstrap intervals over the 600 seeds. Runs may take different paths and bring different resources to a fight.

For every eligible encounter we also play a greedy branch from the exact same saved entry state before restoring it for search. Replays measure local fight effects conditional on reaching those encounters under each search arm. HP saved is conditional on both policies winning. Per-enemy intervals are exploratory, unadjusted for multiple comparisons and sampled at fight level. Individual outcomes cannot be added to predict whole-run gains.

[The reservation probe](reserve.json) intervenes once per eligible pure-policy run. When the policy first voluntarily uses a potion in an Act 3 Elite fight, exclude that slot for the rest of that fight whenever another legal action exists. Use the best remaining logit. Other slots stay available. Release the restriction at fight end. Compare survival, final Boss entry and victory on the same seeds. HP and potion comparisons use only pairs where both branches reach the final Boss. This probes a simple delay, without estimating which potion is valuable against that Boss.
