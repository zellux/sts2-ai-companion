# Multi-step combat and route search

## Question

Can an unlikely action become useful only if we also change a later decision? We compare three continuations of the same visible state, in this order.

1. **Greedy** takes the frozen model's highest-probability move at every step.
2. **First only** takes the plan's first action and then returns to greedy play.
3. **Plan** takes that same first action and applies a short rule to later observations before handing control back to the model.

The first two controls coincide when the plan keeps the greedy opening. A win over both controls is evidence for the continuation as a whole. The experiment does not identify the individual contribution of every card. All runs are simulated Ironclad A0 starts in Overgrowth on Mac Studio. The model is frozen F6 R87 loaded with the existing v1 to v2 weight migration. No F7 process or optimizer is involved.

## Results · 2026-12-19

The 289 starts produced 1,647 eligible search tasks. The main run used 229 seeds and the map supplement another 60. Of 1,741 attempted roots, 28 did not yield a completed comparison with a changed continuation and 66 more failed the two-fork eligibility check. There were no run truncations or input contract errors in 6,454,223 collection checks. Replication added 99,206 checks and prefix plus path replay added 29,372. These counts include repeated states.

| Panel | Train roots | Dev | Test | Training passes at 4 + 8 | Passes after 24 more | Different opening index |
|---|---:|---:|---:|---:|---:|---:|
| Turn | 842 | 110 | 108 | 65 | 52 | 25 |
| Fight | 261 | 33 | 34 | 5 | 2 | 0 |
| Map | 204 | 32 | 23 | 6 | 1 | 0 |
| Total | 1,307 | 175 | 165 | 76 | 55 | 25 |

The bundle contains 55 distinct candidate roots and 1,252 training controls. In 30 of the 55 candidates the opening index already matched the greedy model. Supervising only the opening would discard the decision that changed. In 22 candidates the opening had less than 1% policy probability.

### A low-probability action with delayed payoff

In QMS1TRAIN8, step 150, floor 19, the policy preferred Thunderclap. The selected Strike targeting enemy 3 had probability 8.14 × 10⁻⁹. The plan then followed the highest-ranked action at the next non-forced decision and the runner-up at the following one. On the first verification path this played Thunderclap and then Defend instead of Primal Force. Each arm won all 24 extra trials and retained the same total potion count.

| Continuation | Mean surviving HP |
|---|---:|
| Greedy | 73.500 |
| Change opening only | 71.500 |
| Change opening and continuation | 78.625 |

The first-only rollout would reject this opening. The plan recovered 7.125 HP relative to that rollout. This example was selected after screening.

### Held-out results before filtering on success

Each entry counts wins in the eight verification worlds per eligible test root. For map roots the outcome is an act clear. Worlds share a start and some roots share a run. Comparisons are descriptive.

| Panel | Roots | Greedy | First only | Plan |
|---|---:|---:|---:|---:|
| Turn | 108 | 838/864 | 841/864 | 837/864 |
| Fight | 34 | 239/272 | 240/272 | 244/272 |
| Map | 23 | 162/184 | 160/184 | 157/184 |

Automatically adopting the changed plan looks risky. Turn plans gained 4.97 mean surviving HP versus greedy but ended with 0.53 fewer potions and one fewer win. Fight plans gained five wins and ended with 0.43 fewer potions on average. Map plans lost five act clears. The search explicitly picks a changed continuation even when no plan looks attractive. These are comparisons of proposals, not a deployed policy with a rejection rule. The small map panel cannot establish a benefit.

The only replicated route in the training export (QMS1TRAIN2022, step 288) kept the original first node. In the first verification world it chose an Unknown node and then a Monster node instead of two rest sites. In 24 additional worlds it cleared the act 20 times versus 17 with either control but retained only 3 potions in total versus 11. The two replicated next-round plans also kept the original opening. Neither panel supports a broad recommendation to train on every proposed change.

## Search space

Search enumerates every legal opening index and a finite set of continuation rules. A rank is an index in the current policy ordering, starting at zero. Every decision uses the current observation, so the same plan can react differently to different draws. This is a bounded search over plans. Optimal sequences outside the proposal set can be missed.

| Panel | Roots | Where the plan can change subsequent moves | Outcome |
|---|---|---|---|
| Turn | At least two energy and two legal plays | Up to seven non-forced decisions in the same turn | Combat win, surviving HP and remaining potions |
| Fight | First two rounds of elites and bosses | Up to seven non-forced decisions in the following round | Same combat outcomes |
| Map | Act floor 3–12, preferentially 5–10 | The next two non-forced map decisions | Clear this act or win the run in the final act |

Combat rules try the runner-up at decision one, two or both, the third-ranked first continuation, or repeated preference for setup, block or damage previews. Map rules try the runner-up at one or both following choices. The route count requires an opening node choice at a genuine fork and at least one verified later change to a node at a fork on a higher floor. Potion-only changes on the same map screen are excluded. Shops, drafts and events use greedy continuation. Map outcomes include the resulting battles, with no nested combat search.

Sample one eligible combat state per floor per panel with reservoir sampling, then sample up to five turn, two fight and one map root per run while those panels need coverage. Supplementary seeds starting at 2000 sample up to two map roots. Each seed belongs to one split based on its index modulo ten (0 test, 1 development, 2–9 training). Exact v2 input fingerprints are checked across splits for roots and planned intermediate states, with priority test, development, training. Root deduplication is per panel because turn and next-round interventions can share a start. Counts are tasks, not independent observations.

## Screening and verification

- Randomize hidden draws and RNG for combat. For maps, reseed the hidden future on a map fork before applying the opening. All arms share each world. Search on four worlds, then replay the selected plan against both controls on eight fresh worlds. Choose by total wins, surviving HP (zero on death), potions left, then continuation changes. Require a departure from greedy after the opening in both batches. Unsupported or overlong branches and searches without such a change do not count.
- For combat require more wins or equal wins with at least two extra mean HP, and at least as many remaining potions in aggregate. For routes require more act clears. Apply the screen against both controls in both batches. Remaining HP and potions at an act boundary can include healing and resource trade-offs. A gain in act clears does not guarantee a better final win rate.
- On training roots passing both screens, repeat the fixed plan on 24 new paired worlds. Require the same improvements, reject a one-win margin, and require at least two more favorable than unfavorable pairs against each control. Combat pair ordering uses win then HP. Route pair ordering uses act clear only. This heuristic reduces sensitivity to one lucky outcome, without providing a statistical guarantee.
- Rebuild the real prefix and replay all eight recorded candidate paths for every initially confirmed root, including held-out splits. Check intermediate observations and terminal results against the bridge. A failed input guard, mismatch or partial export prevents release. The three controls' scores, action indices and states for planned choices remain available locally.

## Reading the bundle

The local directory is `target/multi_v1/ready`. Its manifest carries hashes. The compressed JSONL files are `train` (replicated plans), `controls` (other eligible training roots), `dev` and `test` (all eligible held-out roots). Keep the full shards and snapshots out of Git. The [aggregate report](multi_search.json) combines training candidates and controls for the unfiltered comparison. Its selected training results condition on success in the extra worlds and cannot estimate a deployment gain.

Each row stores the root state, probabilities, opening index, continuation rule, discovery and verification outcomes. In each verification path, integers are replay actions and objects include a planned state, the chosen index and the greedy index. Read compressed records with `search_index.read_rows` and call `search_index.restore_ids` on each nested state object to restore integer card-instance keys. Only visible states belong in the encoder. The saved outcomes, rule, random seeds and subsequent actions are labels or audit metadata.

A retained plan is a candidate for future distillation. Recompare against the current student before training. Do not assign the same positive label to every intermediate action, assume a changed opening when the plan kept it, or treat act clears as full-run wins.

## Reproduction

Use the repository virtual environment and the frozen weights identified by the report. The collection can run concurrently with supplementary routes and verification on separate processors. For a sequential run use the following commands. The final few seeds depend on worker finish order at the quota boundary.

```sh
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
out=target/multi_v1
weights=target/v3weights/tier-087.pt
run_module() { .venv/bin/python -m "sts2_rl.terminal_10m.$@"; }
run_module multi_collect "$weights" "$out" --workers 12
run_module multi_routes "$weights" "$out" --workers 3 --additional 90
run_module multi_recheck "$weights" "$out"
run_module multi_publish "$out"
run_module multi_report "$out"
```
