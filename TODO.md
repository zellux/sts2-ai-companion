# Project TODO

## Agreed training order (2026-12-21)

- [ ] **Continue F9 exploration until a plateau or R1000.** Evaluate every 100 rounds on 1,000 paired fresh starts, fixed sets and Benchmark V1. Review the trend before switching. R1000 is a cap, not an automatic trigger.
- [ ] **Test global γ = 1 first.** Change only the per-decision discount from 0.996 across all five heads. Keep GAE λ at 0.95. Compare raw wins, decisions per win and cards per turn against continued training from the same parent. F8 v5 R200 won fewer games than R100 but took 6.12 fewer decisions on their 1,687 shared wins. This motivates the test but does not establish causality.
- [ ] **After the γ = 1 run plateaus, test Adaptive Card Pool Dropout.** The prepared prototype samples 3, 6 or 10 popular cards from the previous 50 rounds' top 20 per run. Compare normal runs, reward restrictions and reward plus shop restrictions. Existing decks, hands and Neow offers stay intact. Evaluate unrestricted play. The prototype also removes the F9 exploration bias, so match that change in the control to isolate dropout.

Local research notes under `~/.orca/bots/rl-research-bot/memory/` include `f9-explore/r1000/README.md`, `discount42/README.md` and `f10/README.md`. The earlier R500 handoff plan was superseded. The ideas below are independent candidates.

## Questions to investigate

- [ ] **Q1 · Does Spire Coach undervalue Neow's Sacrifice?** The live panel showed Small Capsule 100.0%, Fishing Rod 0.0%, and Neow's Sacrifice 0.0% at Act 1, floor 1 with 80 HP and 99 gold (3 states, depth 1). These are displayed policy preferences. The player expected Neow's Sacrifice to be a strong pick. The seed and checkpoint are unknown.
  - [Matched replay and forced choices](experiments/terminal_10m/neow_q1.md) reproduced the display and isolated the R300–R400 change. The original live inputs and the training cause remain unknown.
  - Check the three option IDs, offer details and indices through the [live adapter](python/coach_f5.py) against simulator inputs. Inspect logits and unrounded probabilities to see why the display is so extreme.
  - In the F9 exploration evaluations below, the policy stopped picking it after R300 at the sampled milestones. Replay identical menus across checkpoints, especially R300–R400. Separate the sacrifice cost, competing offers and option order. The live checkpoint is unknown.

  | F9 exploration round | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | Neow's Sacrifice picks / offers | 7/404 | 18/425 | 9/385 | 0/424 | 0/111 | 0/102 | 0/108 | 0/95 |

  Local evidence from `target/eval36_r*/complete.json`, key `relics.boost["relic/ancient/NeowsSacrifice"]`. Seed sets vary. In the R800 comparison the frozen F8 v5 R200 parent also picked it 0/95 times. These counts cover different menus and do not establish the relic's value.

  Fixed-seed check on 2,000 QB1FULL starts in each local `target/eval36_r*/{control,boost}/QB1FULL*.json` set. Both F8 v5 R200 and F9 exploration R800 assigned at least 99.9% to the top opening choice in 1,836 starts each. F9 picked Neow's Sacrifice 3, 6, 2, 0, 0, 0, 0 and 0 times out of the same 184 offers at R100 through R800. Both models chose Small Capsule over Fishing Rod and Neow's Sacrifice on QB1FULL000462 and X36R800S000568. Use these menus for I1. Neither seed identifies the live run.

### Reproducible failures and input checks

- [ ] **Q2 · Why did card selection loop?** Replay F8 v5 R200 on `X37HIST003414`, Act 2 floor 23. It spent 2,346 steps selecting and deselecting cards. Compare the prompt, selected flags, legal actions and logits across one cycle. Add a regression for the cause. Local evidence in `target/discount42/report.md`.
- [ ] **Q3 · Does the main training code include the F9 recovery fix?** The R502 restart report describes a runtime fix for nonfinite KL after a legal probability underflowed. Compare that patch with [the KL probe](python/sts2_rl/terminal_10m/learning.py). Test extreme finite logits, masked actions and checkpoint resume before the next launch.
- [ ] **Q4 · Does the model use visible event prices?** Vary only a visible cost while keeping both options affordable. Compare logits for disclosed and blind rewards, then check live and simulator feature parity. [Offer study](docs/training-notes/2026-12-19-f7-event-offers.md) · [v5 corrections](docs/training-notes/2026-12-20-f8-v5.md)
- [ ] **Q5 · What can a player actually see?** Verify status-card counts in enemy intents and dead segment revival cues in the client. Compare with [v5 observations](docs/training-notes/2026-12-20-f8-v5.md) before adding any feature.

### Policy behavior

- [ ] **Q6 · Are potion exchanges worth the cost?** Split free swaps from purchases. Track gold spent, discarded potions, replacements used before the next boss and wins against a keep-current branch. [Candidate audit](docs/training-notes/2026-12-20-f8-v5-candidates.md)
- [ ] **Q7 · Which colorless cards remain unexplored?** F8 v5 R60 chose only 15 of 53 offered cards in 2,048 evaluation runs. Repeat on F9 by shop, event and reward source. Count passive gains separately. Training summaries cannot reconstruct historical picks. Local evidence in `target/colorless32/report.md`.
- [ ] **Q8 · Did exploration change preferences or just exposure?** Compare forced and natural picks, actual play and raw logit margins on fixed offers. Use human rankings to select disagreements for testing. Local evidence in `target/embedding38/report.md` and `target/tier40/report.md`. [Mechanics benchmark](experiments/terminal_10m/mechanics_v3/README.md)
- [ ] **Q9 · Does the coach skip too often at the first card reward?** At Act 1 floor 2 (72 HP, 113 gold), the coach showed Skip 99.9%, Expect a Fight 0.1% and Tremble 0.0% across four states at depth 1. Vicious was the leftmost card in the game. Its score was outside the displayed top three. The live checkpoint is unknown.

  | Card | F8 v5 R200 picks / offers | F9 exploration R800 picks / offers |
  | --- | --- | --- |
  | Vicious | 11/519 | 0/514 |
  | Expect a Fight | 0/508 | 0/489 |
  | Tremble | 1/1,513 | 0/1,453 |

  The 1,000 paired runs in `target/eval36_r800/complete.json` count offers across all floors. A different card may have been chosen. Measure first-reward skips separately. Check all four logits and candidate IDs, then replay this menu on matched opening states, forcing each pick and Skip. Compare HP lost in the next fight, Act 1 clears and full-run wins.

## Ideas to try


- [x] **I1 · Q1 · Compare the three opening picks on matched seeds.** Force each pick from the same opening state, then use the same policy for the rest of each run. Compare Act 1 clear rates and full-run win rates, recording the cost of Neow's Sacrifice for each start.
  - [R800 pilot](experiments/terminal_10m/neow_q1.md) covered 16 matched seeds, three forced choices and a delayed-use control.
- [ ] **I2 · Isolate the exploration bonus.** F9 exploration R800 won 645/1,000 versus 591/1,000 for frozen F8 v5 R200. Compare against an equally trained continuation without the bonus from the same parent. Match seed offsets and update budgets, then evaluate without bonuses on fresh paired seeds. Local baseline in `target/eval36_r800/complete.json`.
- [ ] **I3 · Separate boss preparation from execution.** Swap F8 v5 R200 and F9 exploration R800 policies at boss entry in both directions. Report arrival, entry HP, deck, potions and conditional wins by boss. Compare with [prior routing tests](experiments/terminal_10m/boss_switch/README.md).
- [ ] **I4 · Test delayed Burning Pact plays.** Compare immediate use, use after attacks with spare energy and no play. Preserve known draws. Test small hands containing a status or curse on fresh cases and report how often the rule applies. [Original study](experiments/terminal_10m/burning_pact_cf/README.md) · Local follow-up in `target/burning_pact_selective/README.md`.
- [x] **I5 · Repeat the A0–A10 transfer test with F9 exploration.** Completed at R500. Boss and elite search improved wins at 10 of 11 levels, with six significant after Holm correction. Local report in the research notes at `asc-f9/report.md`.
- [ ] **I6 · Check the search teacher before more distillation.** Measure search versus greedy play on the same parent and held-out fights. Count both recovered wins and lost wins, then test the student over full runs. The v5 R200 combat student lost 24 net wins in 2,048 pairs in `target/f9_combat_cf/run.log`. [Earlier distillation design](experiments/terminal_10m/f9_search_distill/README.md)
- [ ] **I7 · Revisit dual GAE only with a matched control.** The separate dual-GAE F9 R200 trial lost to F8 R120 in 5,000 paired runs (2,700 vs 2,813 wins). Before another long run, compare gradients on identical samples with fixed learning rate and update budget. [Trial design](docs/training-notes/2026-12-19-f8-r120-dual-gae.md)

- [ ] **I8 · Separate drafting from execution.** Replay identical fights with the original deck, one neglected power, then an exhaust package such as Feel No Pain and Dark Embrace. Compare with forcing the same picks at actual rewards to measure opportunity cost. See `discussion-20261220/STS2-F9.html` and `power30/report.md`.
- [ ] **I9 · Test preparation for Test Subject.** Choose cases using only information visible before phase two ends. Compare early power setup, conserving defense and the original policy through the end of the fight. Count wins gained and lost. See `ts29/README.md`.
- [ ] **I10 · Reduce search cost.** Compare smaller search budgets for bosses and elites against the same greedy parent. Track paired wins and latency before distilling. See `f8-r520/neon-review.md` and `asc-f9/report.md`.
- [ ] **I11 · Revisit milestone weights separately.** Test a larger victory-head weight while holding discount, GAE and exploration fixed. Check whether earlier survival regresses. See `f8-r520/neon-review.md`.
- [ ] **I12 · Give out-of-combat decisions their own long-range credit.** Link consecutive map, reward, shop, rest and event decisions into one sequence and compute GAE over it, treating each whole fight as a single transition. Combat decisions keep the current per-action trace.
  - Why: in 144 sampled F9 exploration R800 games (3,590 decisions with a card on offer), the median distance to the end of the act was 69 actions. The current trace weight (γ 0.996, λ 0.95) falls to about 2.2% over that distance. Setting γ = 1 raises it only to 2.9%, so the global γ test does not cover this. These are local probe numbers without a shareable report.
  - Difference from I7: dual GAE lengthened the victory trace for every action, including combat. This changes only out-of-combat decisions.
  - Implementation: sum rewards and compound the discount across each skipped fight in [the GAE builder](python/sts2_rl/terminal_10m/learning.py). Preserve terminal masks and step-limit bootstrap. Card choices inside combat stay on the combat trace. Compare advantage scales for the two groups before standardizing them together.
  - Test: start after the γ = 1 result is settled. Fork two arms from the same parent with matched seeds and update budgets, changing only this trace. Compare paired greedy wins, final boss arrival, conditional boss wins and out-of-combat value error.

Local evidence paths refer to ignored files on the analysis machine. When closing an item, add the result and a link to a shareable report or commit.
