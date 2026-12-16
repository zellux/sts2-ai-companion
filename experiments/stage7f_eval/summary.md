# Iteration 6: Loop-Proof Campfire Shaping + Hooked Max-Energy Bridge

## 1. Training

> Naming: the Optimization track work is tracked as sub-areas It-01, It-02, …, It-06. Some code identifiers and raw JSON arm labels (`Cycle5MacroEncoder`, `"Cycle 6 (It-06) Full …"`) still use the older internal "Cycle" numbering: Cycle 5 = It-05, Cycle 6 = It-06.


- **Macro init**: warm-start from It-05 macro, seed 0 (`from_7e`), 16 envs, lr `1.1e-4`, model size unchanged (macro 200K, combat 360K params; no scaling).
- **Shaping fix**: zero shaping for opening cancellable submenus (`SMITH`, `remove_card`); `cancel_select` / `deselect_card` = `-0.08`; shaping fires only on irreversible post-step deltas (upgrade count, Strike/Curse removal, HEAL, +1 Energy relic). Low-HP HEAL nudge `+0.04` (`hp < 45%`), `-0.05` when `hp >= 85%`.
- **Best checkpoint came early**: the first run (on the 4090 PC) reached its best dev score at step `38,400` (60 dev seeds: A1 `93.3%`, A2 `36.7%`, V `3.3%`, 0 timeouts). A 160K-step resume (lr `1.1e-4`, ent `0.025`) never beat it; its last checkpoint regressed to A1 `90.0%`, A2 `28.3%`, V `1.7%`, 1 timeout. The exported package uses the step-38.4K weights.
- A clean `from_7d` Net2Wider seed-1 run was stopped at 38.4K steps (dev A1 `88.3%`, A2 `30.0%`), behind seed 0.

## 2. Full Run Benchmark (`contracts/stage6_3act_seeds.json`, N = 100 Blind 3-Act Seeds)

| Policy | Act 1 Clear | Act 2 Clear | **3-Act Victory** | Avg Floor | Avg Deck | Avg Relics | Deaths (A1/A2/A3) | Search P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| It-05 Full (Pure · 0 Search) | 72% | **27%** | **0%** (0/100) | 29.92 | 22.2 | 7.8 | 28/45/27 | 0.0 ms |
| It-06 Full (It-05 Combat v4 + It-06 Macro · Pure) | 88% | **35%** | **1%** (1/100) | 34.17 | 23.6 | 8.9 | 12/53/34 | 0.0 ms |
| Iteration 4 Combat v3 + It-06 Macro (Pure) | 92% | **39%** | **2%** (2/100) | 34.98 | 24.1 | 9.0 | 8/53/37 | 0.0 ms |
| It-06 Full + It-02 Elite+Boss Search | 92% | **44%** | **5%** (5/100) | 35.92 | 23.9 | 9.3 | 8/48/39 | 64.5 ms |
| It-06 Full + It-02 Act-Adaptive Search | 92% | **49%** | **3%** (3/100) | 37.54 | 24.8 | 9.7 | 8/43/46 | 67.2 ms |
| It-03 Combat v2 + It-06 Macro + It-02 Adaptive | 94% | **45%** | **3%** (3/100) | 37.52 | 24.8 | 9.6 | 6/49/42 | 65.6 ms |
| It-04 Combat v3 + It-06 Macro + It-02 Adaptive | 95% | **47%** | **3%** (3/100) | 37.94 | 24.9 | 9.8 | 5/48/44 | 65.1 ms |

Pure (0-search) arms are deterministic. Search arms use a 40 ms wall-clock budget and vary by about ±1–3 runs between repeats (an earlier identical run gave Elite+Boss `A2=41%, V=1%` and Act-Adaptive `A2=50%, V=3%`). Evaluated on an Apple M4 Max (14 workers, about 3.5 min total).

## 3. Forensic Verification (`diagnose.py` · It-06 Pure)

- **Campfire loop gone**: Smith share `98.5%` (19,225/19,509, It-05) -> **`39.3%`** (242/616). Zero timeouts (It-05: 13/100).
- **Top Smithed**: `[('Anger', 43), ('StrikeIronclad', 29), ('PommelStrike', 27), ('TwinStrike', 25), ('IronWave', 17), ('Thunderclap', 16)]`. Smithing Strike 29 times is wasteful (it is also the most-removed card).
- **Deck**: shop removals `180`, pick rate `50.3%`, top removed `[('StrikeIronclad', 181), ('DefendIronclad', 3), ('Clumsy', 2)]`.
- **Act 3 Entry (n=35)**: `deck=23.0, upg=5.2, strikes=2.83, defends=3.83, max_energy={5: 2, 4: 15, 3: 18}`. The hooked `s.max_energy()` bridge fix now exposes 4/5-energy runs (It-05 reported `{3: 27}` only).
- **Boss Readiness**: A2 boss deaths `33` (boss HP left `29.0%`), A3 boss deaths `21` (HP left `47.0%`, `5.4` turns).
- **Blindspots**: unknown relics `0/0`, unknown powers `6`, unknown cards `23`.

## 4. Paired 95% Bootstrap CIs (vs It-05 Full Pure)

| Comparison | Mean | 95% CI |
| --- | ---: | ---: |
| Act 1: It-06 Pure | **+16.0%** | **[+8.0%, +25.0%]** |
| Act 2: It-06 Pure | +8.0% | [-3.0%, +19.0%] |
| Act 2: It-06 + Act-Adaptive Search | **+22.0%** | **[+11.0%, +33.0%]** |
| Victory: It-06 Pure | +1.0% | [0.0%, +3.0%] |
| Victory: It-06 + Act-Adaptive Search | +3.0% | [0.0%, +7.0%] |

**Victory seeds**: Pure `S6TST26`; It-04 Combat + It-06 Macro Pure `S6TST26, S6TST76`; Elite+Boss `S6TST5, S6TST46, S6TST52, S6TST54, S6TST76`; Act-Adaptive `S6TST5, S6TST76, S6TST90`; It-03+Adaptive `S6TST26, S6TST52, S6TST92`; It-04+Adaptive `S6TST14, S6TST54, S6TST76`.

## 5. ONNX Package & Next Bottleneck

- **It-06 Macro** (`experiments/stage7f_macro_package/model.onnx`): `1.06 MB`, `sha256=5ed50f263838`, `80/80` Top-1 `100.0%`, max prob diff `1.1e-6`, CPU P50/P95 **`0.172 / 0.214 ms`**.
- **Takeaways**: It-06 fixes Act 1 (the loop was the main cause of the drop). Act 2 is now the main bottleneck: 53/99 pure losses are in Act 2, 33 of them at the A2 boss. Victories are still within noise (CI includes 0).
- **Next**: (1) stop smithing Strikes, which are also the top removal; (2) A2 boss readiness (deck quality and potions entering the Hive boss); (3) the extra 160K steps did not help. Try multi-seed early stopping and a larger dev set before training longer.
