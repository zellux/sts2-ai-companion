# F5 and human Ironclad advice

## R1107 sampled preferences

Ironclad A0 Overgrowth, no search, 228 wins in 1,024 independent evaluation games. These are fresh trajectories from a frozen checkpoint. The historical round summaries lack offers. Use Torch seed 1107, BF16 sampling, five workers with 22 engines each, eight batches of 128 seeds named PICKS1107X0 through PICKS1107X1023. All games terminated. The R700 greedy study below uses a different protocol.

See [all counts](f5_r1107_choices.csv). Card counts use resolved reward groups including skips and groups abandoned on proceed, deduplicating IDs per group. Ignore intervening potion and reward actions. There were 14,254 picks from 18,324 groups. Upgrade counts use explicit upgrade selections among legal card types, deduplicating copies. The 4,250 choices include events. End counts use all final card copies, including upgrades obtained by other means. Neow and later Ancient rates use offered options. Shop opportunities count each affordable relic once per run and floor. Held counts use final inventories across all outcomes. Ranked lists require 30 opportunities and omit Burning Blood.

Player skill is unknown. The [Fight Me! page](https://slaythespire.net/cards/fight-me-ironclad/) lists 6,545 runs, without a skill cutoff, unique player count or ascension breakdown. [MetaBot methodology](https://metabot.gg/en/data-methodology) describes anonymized completed runs from optional desktop app users. Its [Neow page](https://metabot.gg/en/slay-the-spire-2/ancient/neow) reports 32,816 choices and a 15.0% overall win rate across characters. Neither source establishes an expert or representative A0 baseline. Do not compare that aggregate win rate with F5's A0 result. SlayTheSpire.net reports Ironclad picks when offered. Its upgrade denominator is unclear, so the final upgraded share is only a descriptive comparison. MetaBot pools characters for Neow. Neither comparison estimates a causal win benefit. The model strongly favors immediate Strength and Strike cards while almost never drafting several scaling and exhaust options. Test these divergences with paired continuations before changing training.


### Card

| Item | F5 | Rate | Players |
|---|---:|---:|---:|
| Fight Me | 476/487 | 97.7% | [21.9%](https://slaythespire.net/cards/fight-me-ironclad/) |
| Offering | 290/308 | 94.2% | [48.8%](https://slaythespire.net/cards/offering-ironclad/) |
| Conflagration | 282/311 | 90.7% | [35.6%](https://slaythespire.net/cards/conflagration-ironclad/) |
| Perfected Strike | 1220/1379 | 88.5% | [27.4%](https://slaythespire.net/cards/perfected-strike-ironclad/) |
| Unrelenting | 418/507 | 82.4% | [24.2%](https://slaythespire.net/cards/unrelenting-ironclad/) |
| Uppercut | 426/530 | 80.4% | [26.9%](https://slaythespire.net/cards/uppercut-ironclad/) |
| Inflame | 425/545 | 78.0% | [29.9%](https://slaythespire.net/cards/inflame-ironclad/) |
| Stomp | 375/502 | 74.7% | [25.1%](https://slaythespire.net/cards/stomp-ironclad/) |
| Primal Force | 232/313 | 74.1% | [18.9%](https://slaythespire.net/cards/primal-force-ironclad/) |
| Dominate | 222/303 | 73.3% | [43.0%](https://slaythespire.net/cards/dominate-ironclad/) |
| Demon Form | 0/337 | 0.0% | [46.8%](https://slaythespire.net/cards/demon-form-ironclad/) |
| Burning Pact | 0/477 | 0.0% | [20.3%](https://slaythespire.net/cards/burning-pact-ironclad/) |
| Shrug It Off | 57/1362 | 4.2% | [29.4%](https://slaythespire.net/cards/shrug-it-off-ironclad/) |

### Up

| Item | F5 | Rate | Players |
|---|---:|---:|---:|
| Relax | 32/40 | 80.0% | — |
| Break | 73/99 | 73.7% | — |
| Inflame | 311/505 | 61.6% | — |
| Primal Force | 139/231 | 60.2% | — |
| Dominate | 108/189 | 57.1% | — |
| Thunderclap | 259/454 | 57.0% | — |
| Stampede | 169/307 | 55.0% | — |
| Fight Me | 318/588 | 54.1% | — |
| Unrelenting | 220/519 | 42.4% | — |

### End

| Item | F5 | Rate | Players |
|---|---:|---:|---:|
| Inflame | 452/669 | 67.6% | [39.9%](https://slaythespire.net/cards/inflame-ironclad/) |
| Thunderclap | 443/563 | 78.7% | [27.4%](https://slaythespire.net/cards/thunderclap-ironclad/) |
| Fight Me | 423/684 | 61.8% | [53.0%](https://slaythespire.net/cards/fight-me-ironclad/) |
| Stampede | 271/427 | 63.5% | [63.2%](https://slaythespire.net/cards/stampede-ironclad/) |
| Perfected Strike | 728/1654 | 44.0% | [48.3%](https://slaythespire.net/cards/perfected-strike-ironclad/) |
| Offering | 84/325 | 25.8% | [41.3%](https://slaythespire.net/cards/offering-ironclad/) |

### Neow

| Item | F5 | Rate | Players |
|---|---:|---:|---:|
| Stone Humidifier | 66/66 | 100.0% | [26.8%](https://metabot.gg/en/slay-the-spire-2/ancient/neow) |
| Large Capsule | 104/111 | 93.7% | [43.9%](https://metabot.gg/en/slay-the-spire-2/ancient/neow) |
| Cursed Pearl | 94/105 | 89.5% | [43.9%](https://metabot.gg/en/slay-the-spire-2/ancient/neow) |
| Nutritious Oyster | 61/70 | 87.1% | [20.5%](https://metabot.gg/en/slay-the-spire-2/ancient/neow) |
| Hefty Tablet | 0/117 | 0.0% | [63.2%](https://metabot.gg/en/slay-the-spire-2/ancient/neow) |
| Dowsing Rod | 0/80 | 0.0% | [51.0%](https://metabot.gg/en/slay-the-spire-2/ancient/neow) |

### Ancient

| Item | F5 | Rate | Players |
|---|---:|---:|---:|
| Archaic Tooth | 142/142 | 100.0% | — |
| Nutritious Soup | 104/104 | 100.0% | — |
| Looming Fruit | 74/74 | 100.0% | — |
| Crossbow | 70/70 | 100.0% | — |
| Snecko Eye | 38/38 | 100.0% | — |
| Paels Flesh | 96/101 | 95.0% | — |
| Whispering Earring | 64/72 | 88.9% | — |

### Shop

| Item | F5 | Rate | Players |
|---|---:|---:|---:|
| Brimstone | 84/84 | 100.0% | — |
| Bag Of Marbles | 73/75 | 97.3% | — |
| Ornamental Fan | 36/38 | 94.7% | — |
| Strike Dummy | 98/106 | 92.5% | — |
| Self Forming Clay | 29/32 | 90.6% | — |
| Pen Nib | 37/41 | 90.2% | — |
| Gorget | 90/101 | 89.1% | — |
| Anchor | 75/85 | 88.2% | — |
| Vajra | 85/100 | 85.0% | — |
| Happy Flower | 78/93 | 83.9% | — |

### Held

| Item | F5 | Rate | Players |
|---|---:|---:|---:|
| Gorget | 226/1024 | 22.1% | — |
| Strike Dummy | 222/1024 | 21.7% | — |
| Happy Flower | 218/1024 | 21.3% | — |
| Vajra | 216/1024 | 21.1% | — |
| Anchor | 213/1024 | 20.8% | — |
| Bag Of Preparation | 210/1024 | 20.5% | — |
| Bronze Scales | 205/1024 | 20.0% | — |
| Lantern | 192/1024 | 18.8% | — |

### Player essays and conditional drafting

The [600-hour Ironclad discussion](https://www.reddit.com/r/slaythespire/comments/1xiajo8/ironclad_tier_list_as_a_600_hour_ironclad_one/) is a personal assessment. The author's reported 80% A10 win rate is unverified. The author favors exhaust and reliable draw, accepts an S rating for Burning Pact and explains why Pommel Strike can outperform Pillage. F5 took Pommel Strike 794/1,375 versus Pillage 67/521. It actively upgraded Pommel Strike in 164/1,335 opportunities. [dilidili50's A10 guide](https://www.gamersky.com/handbook/202603/2104455.shtml) likewise prioritizes removing cards during combat for short cycles. R1107 took Burning Pact 0/477, Second Wind 0/492, Stoke 2/317 and Fiend Fire 3/303. Together these observations warrant testing an entire exhaust package.

[An A10 solo player's account](https://www.reddit.com/r/slaythespire/comments/1ulodtm/fight_me_an_underrated_card/) values immediate scaling from Fight Me! with multi-hit support. Other respondents cite multi-hit enemies and Act 2 elites as reasons for caution. [Yo-san's early-access guide](https://note.com/benukichi/n/nc9e60001accd) reports four wins and two losses climbing A7 through A10, values Offering and warns about Demon Form's setup turn. [A10 run reviews](https://www.reddit.com/r/slaythespire/comments/1tyad8e/any_sts2_a10_ironclad_tips/) suggest energy support for Demon Form and multi-hit attacks for Brimstone. F5 bought Brimstone in 84/84 affordable visits. Test whether the deck supports the purchase.

The following rates reuse the 1,024 sampled games. Count successive Ancient selections to identify acts. Count earlier reward picks of that ID in the same run, excluding shops and events. This history does not establish current deck ownership. Later acts and repeat offers select different survivors and contexts.

| Reward | Act 1 | Act 2 | Act 3 | No prior pick | One prior pick | At least two prior picks |
|---|---:|---:|---:|---:|---:|---:|
| Fight Me! | 209/214 | 162/164 | 105/109 | 383/390 | 75/78 | 18/19 |
| Perfected Strike | 514/541 | 418/489 | 288/349 | 693/762 | 349/390 | 178/227 |
| Unrelenting | 184/189 | 148/185 | 86/133 | 347/409 | 65/88 | 6/10 |
| Offering | 148/156 | 118/123 | 24/29 | 258/271 | 30/35 | 2/2 |
| Burning Pact | 0/186 | 0/170 | 0/121 | 0/477 | — | — |
| Demon Form | 0/168 | 0/136 | 0/33 | 0/337 | — | — |

These experiences span patches and difficulties. Compare matched A0 continuations for an exhaust enabler alone, a payoff alone and both together. Check early losses as well as completion. A weak continuation under the existing policy could reflect poor combat execution after drafting.

## R700 greedy audit

This is an audit of round 700 on Ironclad A0, Overgrowth, simulator version sts2-0.111.0. We used player guides to propose tests. Some guides target A10 and older patches. The tests measure how this policy behaves and what happens after one changed decision. They do not rank players or establish universal strategies.

## Buying removal and choosing a target

[DrZ](https://www.gamersky.com/handbook/202603/2103102.shtml) favors removing Defend. [Kaede Otsuki](https://note.com/kaede_ootsuki/n/nc5c0cb45b3b5?hl=en) explains why early damage matters specifically in Overgrowth and suggests deferring removal or cutting Defend. [Akasa](https://note.com/akasa_poke/n/n2a07fcc694f8?hl=en) generally cuts Strike, valuing Defend as potential exhaust fuel. [Chaoxi](https://www.gamersky.com/handbook/202603/2105544.shtml) prioritizes useful purchases before cuts.

F5 bought zero removals across 1,850 distinct affordable shop floors (700, 664 and 486 by act). Only five non-shop remove selections were observed, including four Strikes. To separate demand for removal from target preference, we replayed the first affordable Act 1 shop in the first 256 seeds and required both unupgraded starters to be available. The same 226 states entered each arm.

| First action at shop | Wins | Victory | Reached Act 2 |
|---|---:|---:|---:|
| Unrestricted shopping | 66 | 29.20% | 206 |
| Buy removal and let policy choose target | 50 | 22.12% | 192 |
| Buy removal and cut Strike | 46 | 20.35% | 210 |
| Buy removal and cut Defend | 59 | 26.11% | 215 |

With all removal targets available, the model chose Strike 38 times and Defend zero times. Its other 188 choices included Perfected Strike (24), Stampede (19) and Inflame (16). The best-scored unupgraded Strike outranked the best-scored unupgraded Defend in all 226 states. The inherited Cycle5 encoder has separate flags for Strike/curse removal and for removing Defend with Strikes remaining or few Defends. Zeroing just those two features changed five top card identities and left the 226 pairwise rankings intact. Other cues include card IDs and deck order. The ablation cannot rule out training-time influences.

Defend over Strike gave 34 additional wins and lost 21 on other seeds, +5.75 percentage points (95% paired interval −0.44 to +12.39). Normal shopping over forced Defend gave +3.10 (−3.54 to +9.74), over forced Strike +8.85 (+2.66 to +15.04) and over policy-selected paid removal +7.08 (+0.89 to +13.27). The latter comparisons include the price and displaced purchases. A paid shop intervention cannot decide what to do with free removal. The model's behavior on a rarely visited selection screen warrants separate investigation.

## Routes, rewards and deck construction

[DrZ's A10 route](https://www.gamersky.com/handbook/202603/2103102.shtml) favors rest and unknown nodes late and aims for a small cycling deck. [mmmhpw](https://www.gamersky.com/handbook/202603/2102036.shtml) suggests considering one early elite, being cautious with the next one and securing area damage. These recommendations vary with difficulty and deck strength.

| Observed choice or opportunity | Act 1 | Act 2 | Act 3 |
|---|---:|---:|---:|
| Rest or unknown when also offered a monster | 1128/1201 | 739/766 | 554/586 |
| Elite with a different node type available | 162/516 | 46/439 | 4/317 |
| Leave with card reward unclaimed | 804/3751 | 1046/3065 | 724/1937 |
| Take a tracked area attack if offered | 318/943 | 158/731 | 96/504 |
| Take Primal Force if offered | 62/65 | 40/55 | 1/10 |
| Take Armaments if offered | 0/300 | 0/231 | 0/167 |
| Take Whirlwind if offered | 0/93 | 2/91 | 0/57 |
| Take Offering if offered | 83/83 | 47/47 | 11/13 |
| Take Rupture if offered | 0/105 | 0/76 | 0/76 |

Counts use the action that picked or left the reward, including Proceed. Claiming gold or using a potion first does not count as declining a card. Different competitors, upgrades and surviving decks vary by act. At the first Boss, 155/501 runs had selected no elite nodes, 228 one and 118 at least two. Exactly 250/501 carried a tracked area attack. The list covers Breakthrough, Conflagration, Howl from Beyond, Pact's End, Stomp, Thunderclap and Whirlwind. It excludes other sources of area damage. At the final Boss the median deck held 28 cards. Only 1/346 decks had at most 20. This measures permanent size, not effective cycling after exhaust.

## Direct tests of draft and upgrade advice

[The Ironclad card review](https://gl.ali213.net/html/2026-3/1758113.html) values Armaments and expects Primal Force to fall off after the first act. The latter is consistent with the observed trend, though Act 3 has only ten offers. We stress-tested taking the first Act 1 Armaments instead of F5's choice. This is stronger than the guide's qualitative endorsement. [Akasa's first-fire recommendation](https://note.com/akasa_poke/n/n2a07fcc694f8?hl=en) prioritizes Bash without Uppercut. We retained only first campfires where F5 chose to smith, Bash was available and Uppercut absent. Neither test changes future decisions by rule.

| Intervention | Eligible runs | Already chosen | Unrestricted wins | Forced wins | Change in pp and 95% interval |
|---|---:|---:|---:|---:|---:|
| First Act 1 Armaments | 217 | 0 | 57 | 43 | −6.45 [−12.44, −0.46] |
| First campfire Bash | 315 | 14 | 85 | 72 | −4.13 [−8.89, +0.95] |

Armaments gained 15 wins and lost 29. Bash gained 26 and lost 39 (one forced timeout). Early survival was similar, with 195 versus 191 reaching Act 2 for Armaments and 293 versus 292 for Bash. The deck and subsequent behavior may be poorly suited to these cards. This does not test conditional drafting by a player who plans to upgrade Armaments, or a different combat policy. The data give no reason to enforce either suggestion on every eligible run.

## Preparing for the visible Boss

[Otsuki's Overgrowth advice](https://note.com/kaede_ootsuki/n/nc5c0cb45b3b5?hl=en) and the [Vantom mechanics guide](https://slaythespire.wiki.gg/wiki/Slay_the_Spire_2%3AVantom) favor multiple hits to strip Slippery. At 835 real first-act decisions offering Twin Strike, Sword Boomerang, Conflagration, Thrash or Fight Me, we kept the hand of rewards, deck, map and other actions fixed. Changing only the upcoming Boss ID yielded 449 immediate multi-hit picks for Vantom (53.8%), 421 for Ceremonial Beast (50.4%) and 409 for the Kin (49.0%). In 43 states the multi-hit decision changed across IDs. Other actions may only delay a pick. The result supports modest situational preference. No win gain follows from this probe alone.

## From engine state to observation

We checked the active Rust simulation against the bridge, the Stage 2 combat encoder and the final F5 tensor. Counts below are decision snapshots, often many per fight. A visible input alone does not establish the policy's use of it.

| Mechanic | Evidence and interpretation |
|---|---|
| Vantom and the Insatiable | Slippery stacks from 1 through 8 and Sandpit values from 1 through 10 were exposed. The encoder retained their magnitudes. |
| Aeonglass | The [six-card Wither cycle](https://slaythespire.wiki.gg/wiki/Slay_the_Spire_2%3AAeonglass) uses a separate cards_left counter. All 3,772 observations with WitheringPresence reported 6, even though 1,693 included Wither in hand. F5PLAYER19 shows the first six plays and Wither entering the hand with the same displayed value. The bridge exports the power amount, omitting the countdown. |
| Queen | The player had ChainsOfBinding in 2,933 snapshots. The power has its own index, but none of the hands included an explicit Bound marker. The engine tracks an affliction per card. Only one of the Bound group can be played per turn. Hand order and the legal action list may supply indirect clues. |
| Ceremonial Beast | The Plow threshold was 150 in 1,137 observations. Scaling by 10 and clipping to 5 compresses every value at or above 50 to the same input. A fixed threshold can still be learned from the Boss and HP. |
| Unrecognized powers | Ten side/name combinations were absent from the power vocabulary. Their values share a fallback channel, including 633 Improvement and 24 OneTwoPunch player observations. Counts refer only to Boss combat. |
| Block skills | The macro encoder tests gains_block for a block-skill feature. The bridge's run_card_json omits this key in all 9,805 offered skill entries counted here. Combat has a separate representation. Card identity still supplies information. |

The missing countdown and per-card binding markers are representation gaps. We have no measured win loss attributable to either gap. Aeonglass was actually beaten 62/113 times, Queen 36/107 and Test Subject 42/126. Comparing those rates does not isolate the missing inputs. Prioritize reproducing the gaps on fixed snapshots, then test any future encoding change with compatible weights and matched episodes.

## Scope and reproduction

The [aggregate file](f5_player.json) includes input counts, reward denominators, checkpoint digest and paired outcomes. The policy played F5PLAYER0 through F5PLAYER511 greedily without search. It won 140/512 games. One 2,500-step timeout counts as a non-win. Branches replay the original action prefix and verify the action menu. Only the specified choice changes before returning control to F5. Future random draws and routes can diverge. Intervals are 10,000 paired seed bootstrap resamples with NumPy default_rng(42), exploratory and unadjusted for multiple comparisons. Nothing here estimates the potential of a policy retrained for a different strategy.

Run from the repository root with the retained tier-700 checkpoint and the same simulator. Local traces stay under target/f5_player.

```sh
export PYTHONPATH=python
for task in collect branches alternatives report
do
    .venv/bin/python -m sts2_rl.terminal_10m.player_audit "$task"
done
```

## P0 implementation and catch-up test plan

The opt-in P0 input path exposes the visible Aeonglass countdown, per-card Bound status in the hand and play candidates, base block metadata on macro card candidates, a separate Plow threshold and ten power channels missed by the old vocabulary on this panel. Other unknown powers can still collide. The bridge reads existing engine data and leaves the game rules unchanged. The old power amounts and fallback channels remain intact. A distinct base_gains_block field avoids silently activating the inherited 7E heuristic on legacy checkpoints.

The migration adds 15 numeric feature columns across four input projections (4,800 weights at width 320). It inserts zero columns before the embedding weights and similarly expands both AdamW moments. All existing weights, optimizer steps, sampling cursor, RNG states and historical metrics carry over. This keeps the old behavior at initialization up to numerical precision. New channels can receive gradients immediately. It does not guarantee effective use or specify a catch-up time.

### Verification before any training comparison

- Replayed F5PLAYER19, F5PLAYER107 and F5PLAYER104 with their original action prefixes. The first showed all countdown values 1 through 6. The second had 24 decisions with Bound hand cards. The third supplied a Plow state.
- Tested a temporary round 727 migration in full precision on those three combat snapshots plus a real reward. Top actions matched on all four. Maximum absolute policy probability difference was 3.58e-7 and maximum value-logit difference 9.54e-7. A diagnostic backward pass gave nonzero gradients on countdown, hand binding, Plow and base block inputs. A disposable AdamW step succeeded. No production weights were updated.
- Verified trainer resume at round 729 without further training in a separate temporary directory. Four BF16 parallel rollouts completed without truncation. All 60 terminal training tests passed. Release build and Stage 1 replay checks passed.

### Using the migration later

After the source run reaches the chosen stopping point, use a new destination directory. Keep the original as the control.

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.migrate_p0 target/terminal_10m_f5 target/f5_p0
```

Resume train_curriculum with the source settings, the new output directory, a larger total round count and --p0. Use --p0 with terminal_10m.evaluate for migrated checkpoints. Legacy inference scripts must opt into RunEncoder(p0=True) before loading the expanded weights. No automatic switch or continuation is scheduled.

At matched training budgets compare the unchanged and expanded policies on the same maps. Also rescore identical states with only the new inputs masked. Track policy changes near a Wither trigger and before committing to one Bound card. Measure combat outcomes from matched Boss entries alongside the whole-run win rate. A change in logits demonstrates sensitivity. A consistent gain in paired outcomes provides stronger evidence of useful adaptation.

## Finding blind spots without a strategy guide

This is a proposed audit. The R1107 counts establish low observed use. They do not establish missed wins. The active F5 configuration uses sampling with entropy coefficient 0 and target KL 0.01. The KL guard limits update drift and does not ensure coverage of rare actions.

[AlphaZero](https://arxiv.org/abs/1712.01815) learns a policy from tree search visits and a value from outcomes. [Gumbel AlphaZero](https://openreview.net/pdf?id=bERaNdoegnO) explores distinct candidates under limited budgets. [Adversarial Policies Beat Superhuman Go AIs](https://proceedings.mlr.press/v202/wang23g.html) illustrates how optimizing for failures can expose a gap hidden by overall playing strength. [Go-Explore](https://arxiv.org/abs/2004.12919) motivates returning to archived states for further exploration. The following adaptation targets a stochastic single-player game.

1. Split discovery and confirmation by run seed. Archive a random sample of reward decisions alongside low-probability actions, checkpoint disagreements and states with large value errors. Record action IDs, masks, logits and legal simulator choices. Compare observations for distinct choices and verify save/load replay before attributing discrepancies to learning.
2. At small reward menus branch on every legal draft and skip. Couple future randomness where possible, repeat continuations and evaluate terminal outcomes under the frozen policy. The main quantity is the held-out win difference between a preselected alternative and the original policy. Report intervals clustered by run. Keep simulator hidden state out of policy inputs. Selecting the best noisy branch and scoring it on the same trials biases estimates upward.
3. Single-choice tests can miss combinations. Archive diverse reachable decks using card and relic counts without labels for archetypes. Explore short sequences of legal choices from these checkpoints. Compare the baseline and an independent stronger continuation policy on both original and alternative paths. Neither an artificially edited deck nor a stronger policy's raw win rate establishes a drafting improvement.
4. Validate discovered patterns on unseen seeds with a decision rule using visible information only. Check full-run performance including early losses. Prefer fixing interface errors first. Consider targeted exploration or distillation only after reproducible gains. Keep a random audit sample separate from failure-mined examples.

### Proposed draft-only exploration pilot

Keep the current trainer unchanged until a controlled comparison. Sampling can leave a near-zero probability action effectively unexplored. Policy entropy measures dispersion across current choices. Expected information gain concerns how much observing a result would change beliefs. Recent picks provide a cheap coverage proxy, with no guarantee of useful information. See [count-based exploration](https://arxiv.org/abs/1606.01868), [VIME](https://arxiv.org/abs/1605.09674) and [PPO](https://arxiv.org/abs/1707.06347).

Begin with a shadow log of ordinary reward drafts, including skips, by card ID and act. Count each resolved offer once. Record legal availability, base probability and picks. Exclude shops, combat and unrelated reward actions. Distinguish scarce opportunities from repeated rejection. Bootstrap counts on new trajectories because the ordinary training summaries lack menus. Use recent data to flag undercoverage, with a longer memory of completed trials to avoid endlessly rediscovering rejected choices.

One candidate intervention is a small mixture at the draft decision conditional on resolving that reward. Preserve total probability on the menu and all unrelated actions. Include skip in the baseline and split a duplicate ID's exploratory mass across its legal copies. Use a normalized inverse square root of prior trial counts among eligible IDs, falling back to baseline when none qualify. Freeze the mixture weights and eligibility per rollout and carry them into all updates. The sampled action log probability, recomputed PPO policy, entropy diagnostics and KL probes must use the same transformation. Verify ratios near one before the first update. A fixed exploration component can generate trials with very little direct policy gradient for initially suppressed actions. Measure unassisted probability change before claiming learning.

Use the same starting checkpoint and training budget for baseline and pilot. Evaluate both by sampling without the bonus on fresh paired seeds. Track coverage, skipped rewards, early deaths, act clears and victories. If coverage rises without durable learning, test paired branches before expanding exploration. A one-card intervention cannot establish the value of a whole combination.
