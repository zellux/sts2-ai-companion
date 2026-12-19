# F7 visible event offers (input v3)

The official run starts from F6 round 210 at offset 107520 on the F6HUD stream. Its parent SHA-256 is `48ddaae16a7431a8aea138aea641716d36bf2fdb54d308a8e4f37836a370e75e`. Training code is pinned at `6d2ef21` with Spireborn `66ceb94`. The original 16 v2 rounds and the two-round v3 pilot are separate archives. The dashboard counts only the restarted run.

## Observation contract

The [bridge](../../src/main.rs) supplies each legal option with displayed numbers and visible item identities. The [shared resolver](../../python/sts2_rl/terminal_10m/event_inputs.py) binds the relevant fields to that option, including fixed costs, current prices, health changes and shown quantities. It handles 57 ordinary event IDs. The compiled catalog also contains Neow, which uses ancient actions, and two test events. The map's Unknown point remains valid.

- The action vector keeps all 323 v2 numeric columns, adds 24 scaled quantities and indicators, then retains the three original embedding blocks and appends six 64-dimensional roles. The roles distinguish incoming and outgoing relics, cards and potions. They reuse the existing embedding tables. Strike and instance IDs remain last.
- A trader row binds both relics. A featured relic has an ID. A blind purchase has a price and a count, with no ID until revealed. Repeated baths use the current damage. An option to take all gold reads the current balance. The potion exchange includes the displayed reward type. Offers describe advertised effects before modifiers and caps. A zero in an inapplicable channel is intentional.
- The policy has no access to hidden reward draws, the covered sphere board or the future event tree. It still learns unlisted effects from option identities and subsequent outcomes. The schema does not simulate all downstream relic effects. The minigame controls and all localized UI paths have not been exercised in a live playthrough.
- Input v1 and v2 remain legacy layouts. The unchanged F6 self-target migration is applied before training. New projection columns and their AdamW moments start at zero. Existing embedding weights and moments move together. The optimizer step, RNG, rolling history and seed cursor come from F6. The resulting model has 10,927,430 parameters. A v2 F7 run cannot resume into v3.

## Checks and launch

F7 checks the compiled registries, option inventory and checkpoint metadata before collection. Workers reject invalid event keys, missing required quantities and unknown item identities on unchosen candidates as well. Inspect the local input-errors directory after a failure. Live v3 inference logs the first defect and continues with the legacy channels for that decision. Use the matching rebuilt SpireCoach plugin and the v3-aware audit client. No raw traces or checkpoints belong in Git.

The migration check used ten fixed development seeds on the F6 trajectory before the stricter dynamic-key validation. Across 4,193 decisions and 795 event candidates in 34 event types, maximum absolute differences were 0.00000731 for probabilities and 0.00000430 for the five value logits. The final validation recognizes all three raw doll titles, including the punctuation in Mr. Struggles. Unit tests cover optimizer moments, a subsequent update after resume, and missing unselected offers.

The official initial checkpoint won 29/60 fixed development runs. Round 1 won 30/60 with no truncations. Round 1 checked 200,476 training decisions with zero input errors. The one-win difference is descriptive and cannot establish an improvement.

Run from a checkout with the matching F6 state history and a fresh output directory. The official trainer uses the following arguments.

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.train_curriculum \
  --f7 --first-offset 107520 --initial target/terminal_10m_f6/tier-210.pt \
  --out target/terminal_10m_f7 --device cuda --bf16 --size 512 --batch-size 128 \
  --critic-warmup-rounds 0 --rollout-procs 4 --engines-per-proc 8 --keep-every 20 --rounds 790
```
