# Project TODO

## Questions to investigate

- [ ] **Q1 · Does Spire Coach undervalue Neow's Sacrifice?** The live panel showed Small Capsule 100.0%, Fishing Rod 0.0%, and Neow's Sacrifice 0.0% at Act 1, floor 1 with 80 HP and 99 gold (3 states, depth 1). These are displayed policy preferences. The player expected Neow's Sacrifice to be a strong pick. The seed and checkpoint are unknown.
  - Check the three option IDs, offer details and indices through the [live adapter](python/coach_f5.py) against simulator inputs. Inspect logits and unrounded probabilities to see why the display is so extreme.

## Ideas to try

- [ ] **Q1 · Compare the three opening picks on matched seeds.** Force each pick from the same opening state, then use the same policy for the rest of each run. Compare Act 1 clear rates and full-run win rates, recording the cost of Neow's Sacrifice for each start.
