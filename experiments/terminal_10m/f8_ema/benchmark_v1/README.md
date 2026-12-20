# F8 R120 monitor EMA on Benchmark V1

The primary criterion was set before scoring. EMA must exceed raw R120 by
at least 1.5 percentage points in A and the paired 95% lower bound must
exceed zero. R52 is a historical reference. Each contrast uses its own
intersection of completed seeds. No comparison uses the 60-run dev set.

## Checkpoint identity

On GAMING-PC-4090 the F8 monitor in python/sts2_rl/optim/it16_monitor.py
starts with raw R100. It visits every tenth round. Floating tensors use
torch.lerp(previous, raw, 0.2) and any non-floating tensors use raw.
The effective R100/R110/R120 coefficients are 0.64/0.16/0.20 up to rounding.
The probe.log stdout ends at R110. The R120 per-round JSON and run ppo.json
both exist. The verification script checks all three history files against
the original tensors and both structured records. See [file hashes](provenance.json).
Only the existing history-120.pt ema dictionary is loaded for inference.
The actions field is a monitor bank output and is ignored.

## Reproduction

Use the main Mac checkout at 33d67b7 and the same
[staged V1 environment](../../f9_search_distill/benchmark_v1/README.md).
Keep the original target/f9_v1 scores and generated run.py and aggregate.py
in this worktree. The historical R52 records are in the main checkout under
target/compare363/additional. Each model digest must match its own cache,
and all runtime bridge and protocol hashes must match. The new evaluator
also verifies the corpus manifest and tactical binary. The R52 full-game
cache lacks the natural encounter name. Its per-boss breakdown is available
only for fixed D entries. Combat, macro and critic roots are joined by
fingerprint. The V1 paired bootstrap uses 5,000 draws, clustering D–F by
source seed and C by puzzle.

Set F8_HOST to the authorized WSL host. From the Mac evaluation worktree
use a new target directory alongside target/f9_v1 and target/terminal_10m_f8.

```sh
set -e
D=experiments/terminal_10m/f8_ema/benchmark_v1
mkdir target/ema_v1_replay
cp "$D"/{*.py,launch.sh} target/ema_v1_replay/
cd target/ema_v1_replay
ssh "$F8_HOST" 'cd ~/projects/sts2-terminal-10m && .venv/bin/python -' < verify_history.py > provenance.json
scp "$F8_HOST:projects/sts2-terminal-10m/target/f8_eval/ppo/history-120.pt" .
P="$HOME/projects/sts2-ai-companion/.venv/bin/python"
"$P" prepare_ema.py
bash launch.sh A 11 & a=$!
bash launch.sh DEF 3 & d=$!
bash launch.sh BC 1 & b=$!
wait "$a"
wait "$d"
wait "$b"
"$P" compare.py
"$P" verify_scores.py
```

The original run directory is target/ema_v1. The scores directory holds raw
records. Only the [aggregates](comparison.json) and [Chinese brief](brief.zh.txt)
are distributed alongside the scripts and provenance. Fixed E and F continuations
belong to F6 R87. Their outcomes are off-policy diagnostics. B intentionally
reuses historical controls. V1 has been used across multiple model comparisons,
so treat pointwise intervals as descriptive.
