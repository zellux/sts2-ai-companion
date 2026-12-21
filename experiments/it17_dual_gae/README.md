# Iteration 17 · F9 victory GAE trial

See the [F8 evidence and hypothesis](../../docs/training-notes/2026-12-19-f8-r120-dual-gae.md). The example forks retained F8 C R120, which continues F7 v3 R363. F9 R1–50 would use the training seeds of F8 C R121–170. A different retained F8 checkpoint needs its own next seed offset and output directory. Keep the parent checkpoint and its adjacent state.json for initialization.

Run from the repository root when ready for the comparison.

```sh
PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum \
  --f9 --initial target/terminal_10m_f8/tier-120.pt --first-offset 354816 \
  --out target/terminal_10m_f9 --size 512 --batch-size 256 --epochs 1 \
  --critic-warmup-rounds 0 --device cuda --bf16 --rollout-procs 8 \
  --engines-per-proc 16 --keep-every 10 --rounds 50
```

The same command resumes through R50. The trainer restores AdamW and RNG state, carries the pending adaptive LR window and uses the last ten milestone rows. Strict v3 registry and rollout checks stay enabled. Only the victory advantage changes. The two raw trace standard deviations and the fraction of opposite signs after separate standardization appear in curve.json as `victory_short_std`, `victory_long_std` and `victory_sign_disagreement`. Zero products count as agreement. The mixture is standardized once more before weighting active heads.

Compare matched training windows and paired greedy outcomes on held-out seeds. Report arrival and conditional final boss wins together with overall wins, sample usage and KL stops. Sign disagreement measures how often the traces disagree, independent of whether either trace improves the policy.
