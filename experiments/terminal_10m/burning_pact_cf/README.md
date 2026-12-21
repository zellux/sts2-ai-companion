# Burning Pact combat counterfactual from F8 R120

Recorded 2026-12-19 23:40 −08:00 on the Mac Studio. The parent and rollout policy is the frozen F8 R120 raw checkpoint (`target/terminal_10m_f8/tier-120.pt`, SHA256 `941c2cdd…3354a89`). No training ran. The model, dashboards and the 4090 were untouched.

**Result.** We collected 636 replayable windows. F8 never chose Burning Pact at the first legal window (0/636). Playing it there immediately lowered combat wins under every fixed exhaust rule, by −0.9 to −1.6 points overall and −4 to −6 points against Bosses. Verified search found 36 improving decisions, 35 of them HP-only. On unseen worlds, search changed wins by +0.01 points and HP by +0.32 when both arms won. No student was trained because the evidence does not justify one.

## Question

F8 never drafts Burning Pact (0/527 offers at R120). Does that reflect an inability to use it in combat? Hold the injected state fixed, change one decision and let frozen F8 finish the fight. Does any choice improve the outcome? This measures local improvement for the given continuation policy. It cannot establish a global optimum, and it ignores the opportunity cost of drafting.

## Design

- **Sources.** Fresh seeds BPCF000000–BPCF000255, Ironclad A0 Overgrowth, separate from V1, S6DEV and all training namespaces. F8 plays greedily on the original deck A. Up to three combat entries per run are sampled at random from the visited map nodes (Monster, Elite, Boss). Splits are assigned by source run using SHA256 of the seed: 70% train, 15% dev, 15% holdout. Every save, variant and world for a run stays in the same split.
- **Injection.** At the map decision that enters the combat, `run_deck_probe` appends one unupgraded Burning Pact. This fires no acquisition hooks. The same map action then lets the engine shuffle normally (deck B). F8 plays greedily until Burning Pact first becomes legal (the window). We use only that first window. Fights that end before the card is playable have no window. We verify that the window snapshot restores exactly.
- **Candidates.** `orig` is F8's own action at the window. Each `bp:<card>` plays Burning Pact immediately and exhausts one hand card. Targets are grouped by kind and upgrade, and the exhaust prompt identifies the target by card. After the candidate move, greedy F8 finishes the fight. Delayed play, meaning a different action first and Burning Pact later in the same turn, is not tested.
- **Worlds.** `runs_step` with `combat_seed` calls `Combat::determinize` at the window before the candidate move. It reshuffles the unseen draw pile and replaces combat and monster RNG. Candidates share world seeds. Screening uses four worlds, verification 16 new worlds and evaluation 16 more new worlds. The three seed sets are disjoint and derived from the window key, never from outcomes. Determinization keeps visible state and intents, but known top-of-deck order is lost.
- **Labels.** The best screening candidate is verified against `orig` only if it beats `orig` on screening (wins, then mean HP, then potions). A label is kept only if, in all 16 verification worlds, either rule A or rule B below holds. Otherwise the decision stays `orig`.
  - Rule A: the candidate wins at least five more worlds than `orig` and loses none.
  - Rule B: the fight is a Monster or Elite fight, both arms win every world, the candidate uses no more potions, it saves at least 3 HP on average and it does at least as well on HP in at least 12 worlds.
- **Evaluation.** The search policy C (labelled decision, else `orig`) is compared with B (`orig`) on the 16 evaluation worlds of every window, including unchanged windows. Intervals resample source runs.

## Results

All figures come from [summary.json](summary.json) and [rules.json](rules.json).

| Item | Value |
|---|---|
| Sources / sampled entries / windows | 256 / 768 / 636 (132 fights ended before the card was playable) |
| Split of windows | train 452, dev 99, holdout 85 |
| Rooms / acts | Monster 422, Elite 98, Boss 116 / Act 1 284, Act 2 209, Act 3 143 |
| Restored, timeouts, illegal moves, input errors | 636/636, 0, 0, 0 (445,591 input checks) |
| F8 plays Burning Pact at the window | 0/636; P(BP) median 0, 99th percentile 0.0115 |
| F8 plays it later on the true-RNG B path | 10/636 |
| Original-deck A vs injected B, true RNG single draw | 615 vs 615 wins, mean HP 59.1 vs 57.6 |
| B win rate on evaluation worlds | 96.1% overall, 82.8% Boss |

### Fixed rules on screening worlds

These rules involve no selection, so the four screening worlds per window give unbiased estimates.

| Rule (play now, exhaust …) | All, win pp [95%] | Boss | Elite | Monster HP when both win |
|---|---|---|---|---|
| F8's own preferred target | −1.57 [−2.36, −0.86] | −6.03 [−8.97, −3.18] | −2.04 | −3.19 |
| Curse or status, else F8's target | −1.42 [−2.18, −0.68] | −5.82 [−8.77, −2.97] | −1.28 | −3.09 |
| Defend, else F8's target | −0.86 [−1.53, −0.23] | −4.31 [−7.30, −1.62] | +0.26 | −2.33 |

F8's preferred exhaust target is frequently a key card, such as Strike (71), Perfected Strike (66), Bash (61), Taunt (38) and Fight Me (37). Its exhaust choice is poor, but declining to play the card at the first window is locally correct on average.

### Search, verification and evaluation

- 224 windows had a screening winner over `orig`. On 16 new worlds these winners gained 62 and lost 59 wins against `orig`. Most screening advantages were noise, which justifies the independent verification step.
- Labels: 36 of 636 windows (5.7%). 35 used the HP rule and one the win rule. Rooms were Monster 25, Elite 10 and Boss 1. Splits were train 26, dev 3 and holdout 7. The most common target was an unupgraded Defend (16), followed by curses or statuses (Clumsy 2, Burn 1).
- On fresh evaluation worlds, labelled windows replicated their verified gains. Mean HP gain was +4.7 (train), +7.5 (dev) and +6.8 (holdout). Win flips were 2 gained and 1 lost.
- Across all windows, C minus B gained 2 wins and lost 1 over 10,176 pairs (+0.01 points, [0.00, +0.03]). HP when both won was +0.32 [+0.20, +0.45] overall and +0.58 [+0.19, +1.03] on the holdout split.

### Student decision

No student was trained. Win labels: 1. HP labels: 26 train, 3 dev, 7 holdout. Even a perfect imitation of C would add about 0.3 HP per injected fight and no measurable win. The labels are real, since they replicate on unseen worlds, but rare and small. Training on them would risk teaching a rule that the fixed-rule results show to be harmful in general.

## Cost

The run took 231 s wall time on 12 spawned CPU workers, with one torch thread each and about 11 cores busy. That covers 2,679 worker-seconds, or 10.5 s per source run. It ran 29,996 complete combat rollouts at about 4.7 candidates per window. The 1.6 MB of compressed window records stay under `target/burning_pact_cf/windows`. The MacBook Pro was not needed.

## Reproduce

Run from the worktree root on the Mac. The runtime and bridge are reused read-only from `target/f9_search_distill`. The parent weight must match the SHA256 above.

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=~/projects/sts2-ai-companion/.venv/bin/python
D=experiments/terminal_10m/burning_pact_cf
$PY -u $D/collect.py --start 0 --n 256 --workers 12 > target/burning_pact_cf/collect-000.log 2>&1
python3 $D/analyze.py   # writes target/burning_pact_cf/summary.json
python3 $D/rules.py     # writes target/burning_pact_cf/rules.json
```

Collection resumes by skipping completed source files. Extend it with a new `--start` block. `BPCF_OUT` redirects outputs.

## Limitations and next checks

- Only the first legal window and only immediate play were tested. A deferred use is untested: Burning Pact played with spare energy just before F8 ends its turn, or after attacks. Given the fixed-rule losses, deferred use is the most plausible remaining positive case.
- The continuation policy never trained with Burning Pact. A policy that co-adapts, for example with Feel No Pain or Dark Embrace, could value the card differently. These results do not measure drafting value or exhaust synergies.
- Determinization loses known top-deck order. Each window uses one Burning Pact copy at its first draw.
- Boss windows are few (116), and the HP rule excludes Bosses by design.
