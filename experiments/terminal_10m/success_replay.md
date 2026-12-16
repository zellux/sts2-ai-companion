# Arm E · Self-Generated Success Replay

## Decision and checkpoints

D paused at the end of round 45 after 11,520 full training games. The last scheduled evaluation at round 44 won 3/180 fixed and 11/540 expanded. The resumable checkpoint is `target/terminal_10m_branches/tier-045.pt` (SHA-256 `2b0f7a8bd3b8a5552c8add8af2d7b1915bbe1a95cf637a80711980673c5cde0d`). Its state includes the optimizer, CPU and CUDA random states and next training offset 23,776. All 45 archive hashes matched `state.json`. D's local STOP marker protects this pause.

For the original decision, match the seed of each D branch start to its source full game. In rounds 1–41, 1,270 of 1,312 groups lost all four draws, 34 had both outcomes and eight won all four. Mixed outcomes occurred in 5/16 groups from winning full games and 29/1,296 from losing games. The 16 winning sources are too few for a reliable effect estimate. The comparison motivates testing a different sampling distribution. It adds no new reward.

E restarts from D's original PPO1 checkpoint (SHA-256 `9123aa7d95bec7dedf44f6cc463ca3fefb6e6ba898bd7c2fe78eeb22b41c6274`). D's model, archives and win labels never enter E. The teachers were used only during warm-up.

## Iteration

1. Collect 256 full games on consecutive training offsets starting at 12,256. Keep a random non-forced decision after the first action per eligible game for ordinary sampling.
2. Verify each new full Victory by replaying its complete actions in the simulator. Save the training offset, source round, action sequence and fingerprints of non-forced post-action states. Only E's own full training victories enter this pool. A continuation cannot seed another branch.
3. Draw 16 ordinary starts before consulting win labels. Sample up to 16 distinct remaining winning paths uniformly from the cumulative pool, including this round. For each path, choose a non-forced decision uniformly. Fill any unused slots from distinct ordinary starts and report them as fallback. A path can reappear in later rounds.
4. Verify the prefix fingerprint before each of four policy draws per start. Old actions only reconstruct the state. The 2,500-step cap includes those actions. The model sees visible tokens and legal actions. Only new full games and newly sampled suffixes enter PPO. Terminal Victory earns 1, all other rewards are zero and gamma is 1. A live step limit uses the current value estimate. Unsupported truncations are excluded.
5. Retain D's optimizer, learning rate, minibatches, zero entropy bonus and policy KL early stop at 0.01. Compare source-specific counts of all-loss, mixed and all-win groups. A truncated group without both outcomes is incomplete. Track replay and suffix steps separately. Full-win verification adds simulator work outside PPO. The primary outcome is Victory from fresh starts on the same development panel as D. Keep the blind split sealed.

## Reproduce

```bash
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_branches --initial target/terminal_10m_teacher_challenge/ppo1/checkpoint.pt --out target/terminal_10m_success_replay --success-replay --rounds 2
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_branches --initial target/terminal_10m_teacher_challenge/ppo1/checkpoint.pt --out target/terminal_10m_success_replay --success-replay --rounds 10
```

The second invocation resumes the two-round pilot. The [local E dashboard](../../target/terminal_10m_success_replay/index.html) shows ordinary, success and fallback rows separately. In `target/terminal_10m_success_replay/`, `entries-NNN.json` holds the winning paths, `runs-NNN.json` links each start to its source, and `state.json` tracks checkpoint and archive hashes. Each group's four suffixes appear at indices j, j+32, j+64 and j+96. Use `curve.json` for per-round source counters and `dev-NNN-K.json` for full-game evaluations. Checkpoints, archives, monitoring logs and dashboards stay local.

## CUDA pilot through round 10

The model resumed from round 2 with its verified archive and checkpoint. D and E produced identical first-round full-game summaries. At round 5, mixed groups numbered 22/37 for self-won paths, 1/80 for ordinary starts and 0/43 for fallback. The archive held 12 victories. From round 6 through round 10, all 16 success slots were filled per round.

| Source through round 10 | Groups | All lost | Mixed | All won | Suffix wins | Replay steps | Suffix decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 160 | 158 | 2 | 0 | 4/640 | 111,344 | 114,162 |
| Self-won | 117 | 29 | 63 | 25 | 213/468 | 125,760 | 102,340 |
| Fallback | 43 | 43 | 0 | 0 | 0/172 | 29,944 | 31,640 |

All 39 wins in 2,560 fresh training games were archived. Verification cost 20,027 additional simulator steps. Full and suffix collection yielded 1,165,514 new decisions in 645.5 seconds (1,806/s), with no training truncations. Peak allocated CUDA memory was 2,911 MiB. PPO executed 16,950 of 18,216 optimizer steps. Two rounds stopped early. Training time excluding dev evaluation was 1,017.8 seconds. Recomputing group outcomes from episode records matched all source counters.

The self-won mixed rate was 53.8% versus 1.25% for ordinary starts. Selected paths can recur, and the winning-path distribution favors states from successful runs. These group counts do not represent independent full-game draws. Expanded dev wins were 13/540 at baseline, 15/540 at round 4 and 9/540 at round 8. The round 10 fixed panel won 4/180 against 7/180 at baseline. There is no clear gain in full-game performance yet. The run resumed with `--rounds 32` and stopped at round 12 on user request.

## Final evaluation and handoff to F

E paused after round 12 with 3,072 full starts and 46 self-generated wins. The last round completed before STOP took effect. The subsequent evaluation of the saved weights completed all nine draws per map without truncations. The fixed panel won 7/180 at both baseline and round 12. Expanded wins went from 13/540 to 16/540. The difference was +0.56 percentage points with a paired 95% map bootstrap interval of −1.11 to +2.04 points (10,000 resamples, NumPy seed 42). The rebound provides little evidence of sustained improvement. Training group outcomes changed considerably.

| Source through round 12 | Groups | All lost | Mixed | All won | Replay steps | Suffix decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 192 | 187 | 5 | 0 | 134,864 | 140,020 |
| Self-won | 149 | 37 | 79 | 33 | 159,940 | 131,209 |
| Fallback | 43 | 43 | 0 | 0 | 29,944 | 31,640 |

The local `target/terminal_10m_success_replay/tier-012.pt` checkpoint matches the evaluated SHA-256 `c3306d016ff8d9435a4578bf0cd5a3ec844e400021b1621354e5c6bf3c1800a8`. Model, optimizer, RNG state, next offset 15,328 and archive hashes were checked. Keep `state.json`, the 12 archives and STOP together. [Arm F](floor_curriculum.md) starts independently from random weights.
