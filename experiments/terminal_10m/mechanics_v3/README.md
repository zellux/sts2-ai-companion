# Mechanics benchmark v3

[Interactive notebook in the development blog](../../../docs/research.html#story-logits) · [Tables](benchmark.md) · [Summary](benchmark.json)

The four SHA-256 digests match the [lineage run](../mechanics_lineage/README.md). F6 restarted its round clock from F5 R1800. These frozen CPU observations describe behavior on matched states. They do not measure win rate or identify an internal representation.

## Reproduce

Build the offline bridge with the tactical feature. The ordinary build is sufficient for v1 and v2. Use immutable checkpoint copies and a fresh output directory.

```sh
cargo build --release --locked --features tactical
export PYTHONPATH=python OMP_NUM_THREADS=1
STS_TACTICAL=1 .venv/bin/python -m unittest sts2_rl.terminal_10m.test_mechanics_benchmark sts2_rl.terminal_10m.test_mechanics_logits sts2_rl.terminal_10m.test_tactical
w=target/v3weights
.venv/bin/python -m sts2_rl.terminal_10m.mechanics_benchmark --version 3 --out target/v3 \
  F5-100=$w/tier-100.pt F5-900=$w/tier-900.pt F5-1800=$w/tier-1800.pt F6-87=$w/tier-087.pt
```

The first 572 pairs retain v2 batching. The eight additions cover both hand orders for four comparisons. Tactical C09/C10 require killing a 68 HP enemy before a lethal attack. The solver checks both unique winning lines and the no-relic maximum of 52 damage. Only the first choice is scored here. The separate tactical report grades complete routes. Pen Nib comparisons use 8 versus 9, display only, preview only and no relic versus 8. Only the mixed display/preview states are counterfactual edits. Display includes active status. F5 cannot see this channel.

## Read the data

- Local decisions.jsonl.gz contains every legal action, original head output before normalization, probability and state. Join by checkpoint label, zero-based pair_id and side to pairs.json (rows indexed by id) and by label to the checkpoint digest in benchmark.json. The large traces stay under target. The compact orders.js extract powers the blog.
- For switch and flip tests, m is the best target logit minus the best competing play logit. Multiple legal targets of the same card share a role. S = (mB − mA)/2, B = (mB + mA)/2 and M = min(−mA, mB). Strict pairwise wins require M > 0. Strict global wins also beat every outside action. Legacy greedy metrics retain first-index tie breaking. Compute margins per pair before averaging. The p10, median and p90 use inclusive interpolation.
- Other mass sums probabilities outside the two roles, here ending the turn. Check the best outside action, target rank, entropy and legal logit range before interpreting changes in scale. The display and preview effects subtract the baseline m from each isolated condition. Interaction subtracts both effects from the combined shift. The midpoint B can differ from the no-relic preference.
- Akabeko here compares Old Coin and Akabeko on one Nibbit in both hand orders. The earlier five-enemy sweep has a different denominator. The new order test likewise has two permutations of one position. Neither is an independent sample of encounters.
