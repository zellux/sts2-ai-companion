# Mechanics Benchmark v1

[Interactive report](index.html) · [Four F5 snapshots](benchmark.md) · [Machine-readable results](benchmark.json) · [Runner](../../../python/sts2_rl/terminal_10m/mechanics_benchmark.py)

The offline report embeds the historical [paired probes](../skill_history.json) from F through R1757 and the [cross-stage evaluation](../mechanics_lineage/README.md) separately. The historical panels replay R1220 and R980 trajectories. F3 is a side branch. The original four late F5 baselines remain in this directory.

## Run

From the repository root, pass ordered, unique labels and stable checkpoint copies.

```sh
cargo build --release --locked
export PYTHONPATH=python OMP_NUM_THREADS=1
.venv/bin/python -m sts2_rl.terminal_10m.mechanics_benchmark \
  F4=target/terminal_10m_mixed/tier-131.pt \
  F5=target/terminal_10m_f5/tier-1757.pt \
  F6=target/terminal_10m_f6/tier-100.pt \
  --out target/mechanics-comparison
.venv/bin/python -m unittest sts2_rl.terminal_10m.test_mechanics_benchmark
```

Use any subset of available checkpoints. The runner loads version 1 terminal RunTransformer weights strictly on CPU. It infers the value head count and F6 identity and relic display inputs from tensor keys. Earlier compatible F policies keep their original inputs. No warm start, training, search, sampling, reward changes or optimizer updates occur. Other architectures, including separate ONNX macro and combat policies, require their own adapters.

Each invocation writes benchmark.json and benchmark.md. Each stage records its checkpoint SHA-256, head count, display support and available training metadata. Compare the same panel version and bridge revision. Increment VERSION and regenerate baselines when changing stimuli or scoring. Keep the original [Kusarigama curves](../f6.md#kusarigama-policy-probes) for per-HP and intermediate-counter detail.

## Reading the 284 pairs

Each pair contributes two policy distributions. JSON probabilities are fractions. Greedy uses the first maximum among legal actions. The panel has overlapping controls and repeated variants of a few positions. Its counts are descriptive, with no independent-game confidence intervals or overall score.

- **Combat and relic flips.** At 5 HP against 8 or 9 incoming, Defend survives and ending the turn loses. In A only Defend survives. In B Strike wins. The tests change enemy HP from 7 to 6, replace Old Coin with Strike Dummy at 7–9 HP (preview 6 to 9), or change Kusarigama from zero to two attacks at 7–12 HP (preview stays 6). Accuracy averages both decisions. Greedy flip requires both. Correct mass averages the probabilities of the two correct actions.
- **Counter controls.** The original Kusarigama generator holds history fixed while varying counter and activation together. Pre-F6 models receive identical inputs in those pairs, so zero flip rate is expected. Compare Strike probability at 1–6 and 13–20 HP and the 30 HP safe sweep to detect indiscriminate aggression. Combo measures starting either Strike at count zero versus one. Multi measures aiming at the higher-HP enemy at count zero versus two. Neither establishes completion.
- **Card sequences.** The bridge plays each two-card deck in both orders against Nibbit with seeds 1 and 3 to reverse hand order. The runner checks damage and uses the setup-first successor, preserving instance IDs. Only the observations receive edited enemy HP. Bash then Strike deals 17 vs 14, Inflame then Twin Strike 14 vs 10, and Defend then Body Slam 5 vs 0. Sweep every HP where only the ordered sequence kills. Greedy completion requires both plays. Completion probability averages the product of setup and conditional follow-up probability within each pair.
- **Draft and shop.** Each draft keeps two offers and skip fixed, swaps offer order and covers three floor/HP contexts. The shop compares three Uppercuts with three Angers at three prices against Vajra and proceed. Positive delta means higher target probability in B. Delta log odds measures the change in target minus rival logits, reducing sensitivity to skip and saturation. Changes can reflect other card effects or rival preferences. These are directional diagnostics without optimal-pick labels.

| Target | Rival | A | B |
|---|---|---|---|
| Twin Strike | Headbutt | Feel No Pain | Inflame |
| Body Slam | Headbutt | Burning Pact | Shrug It Off |
| Feel No Pain | Inflame | Shrug It Off | Burning Pact |
| Rupture | Inflame | Battle Trance | Bloodletting |
| Twin Strike | Headbutt | Old Coin | Strike Dummy |
| Kusarigama | Vajra | Uppercut ×3 | Anger ×3 |

## Baseline interpretation

All four F5 snapshots completed Bash and Body Slam sequences greedily and missed every Inflame sequence. All passed the Strike Dummy flips, where the preview exposes the damage. At R1757 the ordinary lethal flip fell to two of four pairs. The draft response to Inflame moved from +0.74 to −0.08 log odds between R960 and R1757 while Twin Strike remained nearly certain. These small synthetic tests cannot establish general mechanics understanding or a change in run win rate.

## Offline card previews

Run `python3 experiments/terminal_10m/mechanics_v1/refresh_refs.py` after changing the shared reference library. The report loads the local overlay and STSRefs from the repository when available. Its embedded fallback uses only the public CSS and bilingual text library. Copying the HTML alone preserves interactive effects without exporting private artwork.
