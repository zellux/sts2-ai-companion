# F5 directed reward preference scan

The [mobile explorer](../../target/f5_atlas/synergies.html) and [complete CSV](../../target/f5_atlas/synergies.csv) are generated locally. The scan covers 80 Ironclad reward cards and 122 relics. Adding A and offering B is a different intervention from adding B and offering A. The 16,080 directions exclude duplicates, self-pairs, relic rewards, and higher-order combinations.

## Results

Of 880 primary signals, 838 passed both sensitivity checks. The first two rows are the default view. Entries count directions, not independent discoveries.

| Added item and filter | Higher pick probability | Lower pick probability |
|---|---:|---:|
| Card, survives comparison with same-type cards | 4 | 27 |
| Relic, survives comparison with other non-egg relics | 141 | 252 |
| Other stable card effects | 0 | 31 |
| Other stable non-egg relic effects | 70 | 183 |
| Egg upgrades and competition | 59 | 71 |

The policy responds much more often to relics under these thresholds. The screen favors cards near choice boundaries. An almost never picked card has little room for a large negative change. These counts do not estimate how many mechanics the model understands.

### Examples in percentage points

| Added item | Reward | Round 678 | Fresh 678 |
|---|---|---:|---:|
| Strike Dummy | Twin Strike | +4.59 | +6.34 |
| Strike Dummy | Pommel Strike | +4.18 | +4.33 |
| Strike Dummy | Ashen Strike | −3.31 | −2.96 |
| Strike Dummy | Setup Strike | −3.17 | −2.22 |
| Strike Dummy | Headbutt | −8.20 | −7.17 |
| Charon's Ashes | Cinder | +6.36 | +4.30 |
| Charon's Ashes | Stoke | −6.30 | −6.53 |
| Art of War | Bully | −4.25 | −8.59 |
| Ripple Basin | Fiend Fire | −4.07 | −4.33 |
| Fight Me | Inferno | −7.99 | −6.42 |

With Strike Dummy, Headbutt dropped from 14.84% to 6.64% across 243 eligible offers. It lost 27 greedy selections and gained zero. The paired interval for the change was [−10.15, −6.25]. Subtracting the mean effect of other non-egg relics left −5.00 points. Excluding every offer containing any of the five Strike cards still gave −9.48 points over 210 offers, −8.47 at round 640 and −9.54 on fresh seeds. Same-offer Strike competition alone cannot explain this. A change in the value of existing basic Strikes or a learned association could also affect demand for Headbutt.

The explorer separately labels selected interactions from card and relic text. Among stable non-egg shifts, 13 annotated beneficial interactions align with higher preference, 8 conditional tradeoffs align with lower preference, and 21 go against the annotated direction. These illustrative rules are incomplete and were reviewed after the scan. For example, playing an attack forfeits Art of War's next-turn bonus, while both Cinder and Stoke can activate Charon's Ashes despite their opposite signs. A preference decrease alone cannot establish a mechanical conflict. Cinder to Evil Eye moved only −0.11 points, Inflame to Twin Strike +0.73, and Offering to Rupture near zero. Weak reward responses leave combat use unresolved.

## Design and limits

- Primary and round 640 checks used the same round 580 Act 1 states from F5COND0 through F5COND255, with different shuffled offers. Round 678 also played F5SWEEP0 through F5SWEEP255 greedily for the fresh check. Each panel retained 254 states, one three-card reward per seed from floor five onward, excluding owned eggs. Only the fresh panel tests new seeds.
- Compare the same three candidates and skip action before and after adding one item to the encoded state. Exclude owned sources, owned targets and offers containing the added item. Standardize to base cards. Egg relics upgrade all matching candidates. Fresh offers place the focal card first against the first two other original reward identities. These are synthetic interventions. No other pickup hooks, subsequent combat, search or win simulations are included.
- Each change is the mean paired softmax probability difference in percentage points. Greedy net change counts gains minus losses divided by eligible offers. Require at least 80 eligible states per panel. Primary absolute change must reach 3 points with at least 2 points of net greedy change in the same direction. Apply a two-sided paired t test per direction and Benjamini–Hochberg adjustment across 16,080 directions with q at most 0.05. Displayed 95% intervals are marginal. Shared offers create dependence, and thresholds are exploratory.
- Both checks require at least 1 point in the same direction and a strictly concordant net greedy change. For the narrower view subtract the other eligible interventions' mean change within each seed and target. Compare attacks, skills, powers and non-egg relics separately. Require a same-direction residual of at least 2 points in the primary panel and 1 point in each check. This descriptive contrast does not match cost, rarity or strength, and has no separate significance test.

## Reproduction

Use the local atlas catalog, assets and reward cache from representation_probe, atlas_refs and preference_pair. Keep the round 678 checkpoint in target/f5_atlas/tier-678.pt and rounds 580 and 640 in target/terminal_10m_f5. The companion f5_scan.json records weight hashes, counts and selected estimates. The generated CSV includes every pair with old and fresh columns. Log odds are relative to skipping.

```bash
export PYTHONPATH=python
.venv/bin/python -m sts2_rl.terminal_10m.preference_scan
.venv/bin/python -m sts2_rl.terminal_10m.preference_scan --fresh --rounds 678
.venv/bin/python -m sts2_rl.terminal_10m.preference_scan_report
```

## Rupture as a potential blind spot

At round 678, adding Offering moved Rupture from 0.03984% to 0.03585% across 244 eligible offers with no greedy switches. In reverse, Offering started at 92.197% and rose by 0.227 percentage points with one net switch. Offering exhausts after a single six-HP loss event. An active base Rupture grants one Strength from that event. Recurring loss sources provide a stronger diagnostic. Adding Crimson Mantle or Inferno also failed to raise Rupture's mean probability in either round 678 panel.

Filtering the valid mask to the Rupture target and summing the greedy indicator across all added items gave zero selections in 49,813 primary comparisons and one in 49,787 fresh comparisons. The only selection was with Frozen Egg on F5SWEEP228, which upgrades Rupture. These comparisons reuse 254 states per panel and are not independent games. The strong baseline aversion suggests testing decks with multiple recurring HP-loss sources and testing combat order separately. The scan cannot establish whether the policy underestimates Rupture's run value or fails to exploit it in combat.
