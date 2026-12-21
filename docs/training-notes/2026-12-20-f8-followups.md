# F8 follow-up evidence, 2026-12-20

Chapter 7 combines reports from two development branches. The revisions below identify the original files even when a report has not yet landed in the blog branch. From a checkout with the corresponding Git objects, use `git show REVISION:PATH`.

| Question | Revision | Source path |
| --- | --- | --- |
| Failure distribution and dual GAE design | 767b829 | `docs/training-notes/2026-12-19-f8-r120-dual-gae.md` |
| Trial configuration, no paired outcome in this report | ed6877e | `experiments/it17_dual_gae/README.md` |
| Final boss routing and search cost | 33d67b7 | `experiments/terminal_10m/boss_switch/README.md` |
| Distillation setup and development outcomes | ea02c56 | `experiments/terminal_10m/f9_search_distill/README.md` |
| Collection, sampling pools and per-group mean loss weights | af3b99b | `experiments/terminal_10m/f9_search_distill/collect.py` and `train.py` in the same directory |
| Search student versus frozen parent | 2740baa | `experiments/terminal_10m/f9_search_distill/benchmark_v1/comparison.json` |
| Fixed-state decision changes and preliminary EMA comparison | ab13941 | `docs/training-notes/2026-12-19-f8-r112-ppo.md` |
| Exponential moving average versus frozen parent | 9a85723 | `experiments/terminal_10m/f8_ema/benchmark_v1/comparison.json` |
| Burning Pact injection, first playable window and independent continuations | 505fe56 | `experiments/terminal_10m/burning_pact_cf/README.md` |
| Visible combat features and migration | 35add38 | `experiments/terminal_10m/f8_visible_v4.md` |
| Observation defects and migration scope | ad1855c | `docs/training-notes/2026-12-20-f8-v5.md` |
| Potion replacement and candidate omissions | 6042cb5 | `docs/training-notes/2026-12-20-f8-v5-candidates.md` |
| F7 and F8 sample usage and timing | bdfecd8 | `docs/training-notes/2026-12-19-f8-r050-timing.md` |
| Frozen R40 rollout batch counts | 1441388 | `docs/training-notes/2026-12-19-f8-r056-rollout.md` |
| First three sampled rounds after the switch | 504f537 | `docs/training-notes/2026-12-19-f8-r065-trend.md` |
| Collection and wall-clock timing | d0de2cd | `docs/training-notes/2026-12-19-f8-r064-rollout-switch.md` |

The fresh R52 routing trial includes every start. The two comparisons against R120 exclude two timed-out seeds. The earlier six-way V1 comparison used a different intersection of completed seeds. Keep these denominators separate. The two F9 names refer to distinct experiments. Search distillation results do not measure the effect of the second GAE trace.
