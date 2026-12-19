# Offline combat corpus v1

This is a data collection run. No optimizer, active training directory or remote host is involved. The teacher is frozen F6 R87 (SHA-256 9ebb7b06b0259941f591272fd7ff258c1037d64d12b55b136c5d637a08bcb6d9) with the historical v1 weights migrated in memory to the v2 input layout. The collector checks compiled registries and guards every model decision. Per-run logs report checked decisions, errors and omitted timeouts. A contract violation raises and leaves a local reproducer.

## Sampling and interpretation

- Play 1,200 greedy Ironclad A0 runs starting in Overgrowth. Reserve 120 test and 120 development runs by seed before sampling. The other 960 supply training candidates. Keep one uniformly sampled non-forced decision per combat floor, up to ten per run with elite and boss fights prioritized. This sampling changes the natural encounter mix.
- Compare **every legal first action** on 16 common hidden worlds per root. Randomize the hidden draw order and RNG. Continue greedily until combat ends. Drop an entire root if the continuation exceeds the step cap. Preserve the original run context and update combat observations, potion inventory, visible card identities and relic displays per branch.
- Each action has 16 triples of victory, surviving HP (zero on loss) and remaining potion count. Select the candidate by total wins, then surviving HP, then potion count on worlds 0–7, preferring greedy on ties. Require a win-count improvement or equal wins with at least two additional mean HP, with no lower total potion count, **separately** on worlds 0–7 and 8–15. This is a screening heuristic. Eight confirmation worlds cannot certify optimal play. Potion quality and future floors are outside the objective.
- Training exports only confirmed changes. Development and test exports include all unique completed roots, including ties. Exact v2 observation collisions are removed in test, development, training priority order. For evaluation select actions without reading outcomes and compare paired results on worlds 8–15. Use development for tuning. Reserve test for final comparisons. A new continuation policy requires fresh rollouts for end-to-end claims.
- The tactical puzzles are excluded. These targets compare first actions under a fixed continuation and do not solve entire lines optimally.

## Reproduce or resume

Run from the repository root at ede9d56. Keep the weights immutable. Shards are atomically renamed after completion. Resume with the same configuration and no concurrent writer. Run the publisher once after all shards exist.

```sh
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=target/search_corpus_v1
.venv/bin/python -m sts2_rl.terminal_10m.search_corpus target/v3weights/tier-087.pt "$out" --runs 1200 --workers 10 &&
.venv/bin/python -m sts2_rl.terminal_10m.search_index "$out" --runs 1200
```

Use only the ready directory for downstream work. Its manifest records split counts and hashes. Read compressed rows using `search_index.read_rows(path)` to restore integer card instance keys. Encode only `row["state"]` with the v2 encoder. The training target is the zero-based `candidate` index in the original legal action list. Never feed the seed, action scores, labels or rollout outcomes into the encoder. Keep shards, snapshots and packaged data outside Git.
