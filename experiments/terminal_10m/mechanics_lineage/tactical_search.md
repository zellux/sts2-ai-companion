# What does single-turn search buy on Ironclad Bench?

On F6-87, evaluating up to 16 complete lines solves 19 of 26 roots, up from 7 with greedy play. Immediate kills account for eight of the twelve extra solves. At 64 lines the policy finds 23 solutions, but two long lethal lines still escape it at 256. These are hand-built puzzles with correlated variants. The percentages describe this panel only.

## Paired results

Each cell counts complete solutions. The four SHA-256 digests and the sets of greedy passes match [the frozen baseline](tactical.json). See [per-root routes and costs](tactical_search.json). The 26 roots exclude the impossible C08 and six suffixes of C05. A pair passes only when both variants pass.

| Complete line cap | F5-100 | F5-900 | F5-1800 | F6-87 | F6 pairs / 8 | F6 forwards / root | F6 ms / root |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 (greedy) | 9 | 7 | 7 | 7 | 0 | 3.6 | 6.3 |
| 2 | 15 | 12 | 11 | 12 | 5 | 5.7 | 9.8 |
| 4 | 18 | 14 | 14 | 14 | 5 | 9.2 | 15.9 |
| 8 | 19 | 15 | 16 | 16 | 5 | 13.6 | 23.3 |
| 16 | 20 | 19 | 19 | 19 | 5 | 19.1 | 32.6 |
| 32 | 21 | 22 | 21 | 21 | 6 | 28.4 | 48.4 |
| 64 | 22 | 24 | 23 | 23 | 7 | 38.7 | 65.8 |
| 128 | 22 | 24 | 24 | 24 | 7 | 52.7 | 89.4 |
| 256 | 23 | 24 | 24 | 24 | 7 | 78.8 | 133.3 |
| 1024 | 26 | 26 | 26 | 26 | 8 | 120.5 | 202.9 |

| F6 objective | Greedy | 16 | 64 |
|---|---:|---:|---:|
| Kill now | 2/15 | 10/15 | 13/15 |
| Survive | 3/7 | 5/7 | 6/7 |
| Max damage | 1/2 | 2/2 | 2/2 |
| Clear through retaliation | 1/2 | 2/2 | 2/2 |

C24 changes from Strike on A to Strike on B on the second line. Flame Barrier can then finish A through three hits. C05 takes 628 lines and 737 forwards to find Rupture → Bloodletting → Headbutt retrieving Bloodletting → Pommel Strike → Bloodletting → Inflame → Twin Strike. Its 1.25 seconds illustrate how much the mean hides.

## Method and limits

The offline bridge materializes the entire deterministic turn tree before timing. Search expands prefixes by cumulative log probability gap to the best local action. The first completed line follows greedy choices. Every stop is ranked lexicographically by immediate victory, clear after enemy hits, survival and lower remaining enemy HP. Player death during play ranks last. Search keeps the earlier line on ties and stops on immediate victory. No task label or accepted path enters expansion or ranking. Tests also cover exhaustive traversal with uniform priorities and labels removed.

Times are cumulative single-thread CPU measurements from one warmed sweep, including encoding and queue work. They exclude tree generation and loading. This compares policy alone with policy plus simulator and a fixed tactical evaluator. It does not isolate the benefit of learned move ordering. Full coverage at 1024 is a solver check on tiny trees with fixed draws. Live play has hidden draws and longer horizons. A useful next test would compare 16 and 64 against greedy on paired natural combat starts with hidden draw order resampled, tracking survival, HP and end-to-end cost.

## Reproduce

Use the frozen weights from the lineage comparison. The recorded run used a separate tactical-enabled bridge binary. The following build enables the same feature on the default bridge.

```sh
cargo build --release --locked --features tactical
export PYTHONPATH=python OMP_NUM_THREADS=1
STS_TACTICAL=1 .venv/bin/python -m unittest sts2_rl.terminal_10m.test_tactical
w=target/v3weights
.venv/bin/python -m sts2_rl.terminal_10m.tactical_search --out target/search.json \
  F6-87=$w/tier-087.pt F5-1800=$w/tier-1800.pt F5-900=$w/tier-900.pt F5-100=$w/tier-100.pt
```
